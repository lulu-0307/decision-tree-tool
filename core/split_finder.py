from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Optional

import numpy as np
import pandas as pd

from .data_manager import DataManager


def _gini_for_labels(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = labels.mean()
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def _gini_index(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    left = labels[scores <= threshold]
    right = labels[scores > threshold]
    n = len(labels)
    if n == 0:
        return 0.0
    return (len(left) / n) * _gini_for_labels(left) + (len(right) / n) * _gini_for_labels(right)


@dataclass
class SplitResult:
    feature: str
    feature_cn: str
    best_threshold_ks: float
    ks_value: float
    best_threshold_gini: float
    gini_value: float


class SplitFinder:
    def __init__(
        self,
        data_manager: DataManager,
        n_quantiles: int = 20,
        max_samples: int = 60000,
        random_state: Optional[int] = None,
    ):
        """
        :param n_quantiles: 生成备选阈值的分位点数量。
        :param max_samples: 每次计算 KS / Gini 时参与计算的最大样本数（超过则下采样），
                            以便在 15w~20w 行、上百字段时保持响应速度。
        """
        self.data_manager = data_manager
        self.n_quantiles = n_quantiles
        self.max_samples = max_samples
        self._rng = np.random.default_rng(random_state)

    def _candidate_thresholds(self, series: pd.Series) -> np.ndarray:
        quantiles = np.linspace(0.02, 0.98, self.n_quantiles)
        vals = series.quantile(quantiles).dropna().unique()
        return np.asarray(vals, dtype=float)

    def evaluate_features(
        self, feature_list: Sequence[str], sample_mask: np.ndarray
    ) -> List[SplitResult]:
        """
        评估每个特征在给定样本掩码下的分割效果。

        对于每个特征：
        1. 计算KS值：越大表示分割效果越好（选择最大KS对应的阈值）
        2. 计算加权Gini指数：越小表示子节点越纯（选择最小Gini对应的阈值）

        返回按KS值降序排序的结果列表。
        """
        dm = self.data_manager
        # 只在训练集上评估切分
        base_mask = dm.train_mask & sample_mask
        if not base_mask.any():
            return []

        # 大样本时做下采样以加速
        idx_all = np.where(base_mask)[0]
        if len(idx_all) > self.max_samples:
            idx_sampled = self._rng.choice(idx_all, size=self.max_samples, replace=False)
        else:
            idx_sampled = idx_all

        # 直接从底层 DataFrame 取，避免多次构造布尔 mask
        y = dm.df.iloc[idx_sampled][dm.target_column].to_numpy()

        results: List[SplitResult] = []
        for feature in feature_list:
            if feature not in dm.df.columns:
                continue

            x = dm.df.iloc[idx_sampled][feature].to_numpy(dtype=float)
            if len(np.unique(x)) <= 1:
                continue

            thresholds = self._candidate_thresholds(pd.Series(x))
            if thresholds.size == 0:
                continue

            # 预先按特征值排序，一次性得到所有阈值对应的 KS / Gini（O(n + q log n)）
            order = np.argsort(x)
            x_sorted = x[order]
            y_sorted = y[order]

            pos_total = y_sorted.sum()
            neg_total = len(y_sorted) - pos_total
            if pos_total == 0 or neg_total == 0:
                continue

            cum_pos = np.cumsum(y_sorted)
            cum_neg = np.cumsum(1 - y_sorted)

            best_ks = -1.0
            best_ks_thr = thresholds[0]
            best_gini = float('inf')  # 初始化为无穷大，寻找最小Gini
            best_gini_thr = thresholds[0]

            for thr in thresholds:
                # 找到 <= thr 的最后一个位置
                idx = np.searchsorted(x_sorted, thr, side="right") - 1
                if idx < 0 or idx >= len(x_sorted):
                    continue

                pos_left = cum_pos[idx]
                neg_left = cum_neg[idx]
                pos_right = pos_total - pos_left
                neg_right = neg_total - neg_left

                # KS：左右两侧的 TPR/FPR 差值
                tpr_left = pos_left / pos_total
                fpr_left = neg_left / neg_total
                ks = abs(tpr_left - fpr_left)
                if ks > best_ks:
                    best_ks = float(ks)
                    best_ks_thr = float(thr)

                # Gini：左右子集加权 Gini 指数
                n_left = pos_left + neg_left
                n_right = pos_right + neg_right
                n_total = n_left + n_right
                if n_left == 0 or n_right == 0:
                    continue

                p_left = pos_left / n_left
                gini_left = 1.0 - p_left * p_left - (1.0 - p_left) * (1.0 - p_left)
                p_right = pos_right / n_right
                gini_right = 1.0 - p_right * p_right - (1.0 - p_right) * (1.0 - p_right)

                gini = (n_left / n_total) * gini_left + (n_right / n_total) * gini_right
                # 寻找最小Gini（更纯的分割）
                if gini < best_gini:
                    best_gini = float(gini)
                    best_gini_thr = float(thr)

            feature_cn = dm.dict_map.get(feature, feature)
            results.append(
                SplitResult(
                    feature=feature,
                    feature_cn=feature_cn,
                    best_threshold_ks=best_ks_thr,
                    ks_value=best_ks,
                    best_threshold_gini=best_gini_thr,
                    gini_value=best_gini,
                )
            )

        results.sort(key=lambda r: r.ks_value, reverse=True)
        return results

    def calculate_metrics_for_threshold(
        self, feature: str, threshold: float, sample_mask: np.ndarray
    ) -> Dict[str, float]:
        """
        计算给定特征和阈值的KS和Gini指标。

        Returns:
            Dict包含: ks_value, gini_value
        """
        dm = self.data_manager
        # 只在训练集上评估切分
        base_mask = dm.train_mask & sample_mask
        if not base_mask.any():
            return {"ks_value": 0.0, "gini_value": 0.0}

        # 大样本时做下采样以加速（与evaluate_features保持一致）
        idx_all = np.where(base_mask)[0]
        if len(idx_all) > self.max_samples:
            idx_sampled = self._rng.choice(idx_all, size=self.max_samples, replace=False)
        else:
            idx_sampled = idx_all

        # 获取数据
        y = dm.df.iloc[idx_sampled][dm.target_column].to_numpy()
        if feature not in dm.df.columns:
            return {"ks_value": 0.0, "gini_value": 0.0}

        x = dm.df.iloc[idx_sampled][feature].to_numpy(dtype=float)
        if len(np.unique(x)) <= 1:
            return {"ks_value": 0.0, "gini_value": 0.0}

        # 预先按特征值排序，一次性计算KS/Gini
        order = np.argsort(x)
        x_sorted = x[order]
        y_sorted = y[order]

        pos_total = y_sorted.sum()
        neg_total = len(y_sorted) - pos_total
        if pos_total == 0 or neg_total == 0:
            return {"ks_value": 0.0, "gini_value": 0.0}

        cum_pos = np.cumsum(y_sorted)
        cum_neg = np.cumsum(1 - y_sorted)

        # 找到分割位置
        idx = np.searchsorted(x_sorted, threshold, side="right") - 1
        if idx < 0 or idx >= len(x_sorted):
            return {"ks_value": 0.0, "gini_value": 0.0}

        pos_left = cum_pos[idx]
        neg_left = cum_neg[idx]
        pos_right = pos_total - pos_left
        neg_right = neg_total - neg_left

        # 计算KS
        tpr_left = pos_left / pos_total
        fpr_left = neg_left / neg_total
        ks = float(abs(tpr_left - fpr_left))

        # 计算Gini
        n_left = pos_left + neg_left
        n_right = pos_right + neg_right
        n_total = n_left + n_right

        if n_left == 0 or n_right == 0:
            gini = 0.0
        else:
            p_left = pos_left / n_left
            gini_left = 1.0 - p_left * p_left - (1.0 - p_left) * (1.0 - p_left)
            p_right = pos_right / n_right
            gini_right = 1.0 - p_right * p_right - (1.0 - p_right) * (1.0 - p_right)
            gini = float((n_left / n_total) * gini_left + (n_right / n_total) * gini_right)

        return {"ks_value": ks, "gini_value": gini}

    def calculate_multiway_metrics(
        self, feature: str, thresholds: List[float], sample_mask: np.ndarray
    ) -> Dict[str, float]:
        """
        计算多箱分割的指标。

        Returns:
            Dict包含: multiway_gini, bad_rate_range, avg_bad_rate
        """
        dm = self.data_manager
        # 只在训练集上评估切分
        base_mask = dm.train_mask & sample_mask
        if not base_mask.any():
            return {"multiway_gini": 0.0, "bad_rate_range": 0.0, "avg_bad_rate": 0.0}

        # 排序阈值
        sorted_thresholds = sorted(thresholds)

        # 下采样
        idx_all = np.where(base_mask)[0]
        if len(idx_all) > self.max_samples:
            idx_sampled = self._rng.choice(idx_all, size=min(self.max_samples, len(idx_all)), replace=False)
        else:
            idx_sampled = idx_all

        # 获取数据
        y = dm.df.iloc[idx_sampled][dm.target_column].to_numpy()
        if feature not in dm.df.columns:
            return {"multiway_gini": 0.0, "bad_rate_range": 0.0, "avg_bad_rate": 0.0}

        x = dm.df.iloc[idx_sampled][feature].to_numpy(dtype=float)
        if len(np.unique(x)) <= 1:
            return {"multiway_gini": 0.0, "bad_rate_range": 0.0, "avg_bad_rate": 0.0}

        # 计算每个箱的统计
        bin_bad_rates = []
        bin_samples = []

        n_bins = len(sorted_thresholds) + 1

        for i in range(n_bins):
            if i == 0:
                # 第一个箱：(-∞, thresholds[0]]
                bin_mask = x <= sorted_thresholds[0]
            elif i == len(sorted_thresholds):
                # 最后一个箱：(thresholds[-1], +∞)
                bin_mask = x > sorted_thresholds[-1]
            else:
                # 中间箱：(thresholds[i-1], thresholds[i]]
                bin_mask = (x > sorted_thresholds[i-1]) & (x <= sorted_thresholds[i])

            bin_y = y[bin_mask]
            if len(bin_y) == 0:
                bad_rate = 0.0
            else:
                # y=1为好样本，坏样本率 = 1 - 好样本率
                bad_rate = 1.0 - bin_y.mean()

            bin_bad_rates.append(bad_rate)
            bin_samples.append(len(bin_y))

        total_samples = sum(bin_samples)
        if total_samples == 0:
            return {"multiway_gini": 0.0, "bad_rate_range": 0.0, "avg_bad_rate": 0.0}

        # 计算多箱Gini：加权平均各箱的Gini指数
        multiway_gini = 0.0
        weighted_bad_rate_sum = 0.0

        for bad_rate, samples in zip(bin_bad_rates, bin_samples):
            weight = samples / total_samples
            # 单个箱的Gini指数
            bin_gini = 2 * bad_rate * (1 - bad_rate)  # 简化公式：2*p*(1-p)
            multiway_gini += weight * bin_gini
            weighted_bad_rate_sum += weight * bad_rate

        # 坏样本率极差
        bad_rate_range = max(bin_bad_rates) - min(bin_bad_rates) if bin_bad_rates else 0.0

        return {
            "multiway_gini": float(multiway_gini),
            "bad_rate_range": float(bad_rate_range),
            "avg_bad_rate": float(weighted_bad_rate_sum)
        }


from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, _tree

from .data_manager import DataManager
from .tree import TreeNode


class MissingValueStrategy(Enum):
    """缺失值处理策略枚举"""
    DROP_ROWS = "drop_rows"       # 删除包含缺失值的行
    MEDIAN_FILL = "median_fill"   # 用中位数填充（默认）
    MEAN_FILL = "mean_fill"       # 用均值填充
    CONSTANT_FILL = "constant_fill"  # 用常数填充（-999）


@dataclass
class PreprocessingReport:
    """预处理报告"""
    original_rows: int
    final_rows: int
    missing_counts: Dict[str, int]
    strategy: MissingValueStrategy
    filled_features: List[str]
    dropped_rows: int


@dataclass
class SklearnTreeParams:
    """sklearn决策树参数"""
    criterion: str = "gini"  # "gini" 或 "entropy"
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: Optional[int] = None
    random_state: Optional[int] = None
    missing_value_strategy: MissingValueStrategy = MissingValueStrategy.MEDIAN_FILL


class SklearnTreeAdapter:
    """sklearn决策树适配器，包含空值预处理和树转换功能"""

    @staticmethod
    def preprocess_missing_values(
        data_manager: DataManager,
        strategy: MissingValueStrategy = MissingValueStrategy.MEDIAN_FILL,
        constant_value: float = -999.0
    ) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, PreprocessingReport]:
        """预处理缺失值，返回处理后的特征矩阵和目标向量

        Args:
            data_manager: 数据管理器
            strategy: 缺失值处理策略
            constant_value: 当使用CONSTANT_FILL策略时的填充值

        Returns:
            tuple: (特征DataFrame, 目标Series, 保留样本的原始索引, 预处理报告)
            保留样本的原始索引：在原始训练样本中的位置索引（相对于X_raw）
        """
        if data_manager.df is None:
            raise ValueError("数据未加载")

        # 获取训练集数据
        train_mask = data_manager.train_mask
        feature_cols = data_manager.feature_list()

        X_raw = data_manager.df.loc[train_mask, feature_cols].copy()
        y_raw = data_manager.df.loc[train_mask, data_manager.target_column].copy()

        original_rows = len(X_raw)

        # 统计缺失值
        missing_counts = X_raw.isna().sum().to_dict()
        missing_features = [col for col, count in missing_counts.items() if count > 0]

        report = PreprocessingReport(
            original_rows=original_rows,
            final_rows=original_rows,
            missing_counts=missing_counts,
            strategy=strategy,
            filled_features=[],
            dropped_rows=0
        )

        if not missing_features:
            # 没有缺失值，直接返回
            kept_indices = np.arange(len(X_raw))
            return X_raw, y_raw, kept_indices, report

        # 根据策略处理缺失值
        if strategy == MissingValueStrategy.DROP_ROWS:
            # 删除包含缺失值的行
            valid_mask = ~X_raw.isna().any(axis=1)
            X_clean = X_raw[valid_mask].copy()
            y_clean = y_raw[valid_mask].copy()
            kept_indices = np.where(valid_mask)[0]
            report.dropped_rows = original_rows - len(X_clean)
            report.final_rows = len(X_clean)

        elif strategy == MissingValueStrategy.MEDIAN_FILL:
            # 用中位数填充
            X_clean = X_raw.copy()
            for col in missing_features:
                median_val = X_clean[col].median()
                X_clean[col] = X_clean[col].fillna(median_val)
                report.filled_features.append(col)

            y_clean = y_raw.copy()
            kept_indices = np.arange(len(X_raw))

        elif strategy == MissingValueStrategy.MEAN_FILL:
            # 用均值填充
            X_clean = X_raw.copy()
            for col in missing_features:
                mean_val = X_clean[col].mean()
                X_clean[col] = X_clean[col].fillna(mean_val)
                report.filled_features.append(col)

            y_clean = y_raw.copy()
            kept_indices = np.arange(len(X_raw))

        elif strategy == MissingValueStrategy.CONSTANT_FILL:
            # 用常数填充
            X_clean = X_raw.copy()
            for col in missing_features:
                X_clean[col] = X_clean[col].fillna(constant_value)
                report.filled_features.append(col)

            y_clean = y_raw.copy()
            kept_indices = np.arange(len(X_raw))

        else:
            raise ValueError(f"未知的缺失值处理策略: {strategy}")

        return X_clean, y_clean, kept_indices, report

    @staticmethod
    def train_decision_tree(
        data_manager: DataManager,
        params: SklearnTreeParams
    ) -> Tuple[DecisionTreeClassifier, pd.DataFrame, pd.Series, np.ndarray, PreprocessingReport]:
        """训练sklearn决策树

        Args:
            data_manager: 数据管理器
            params: 决策树参数

        Returns:
            tuple: (训练好的决策树, 预处理后的特征数据, 预处理后的目标数据, 保留样本索引, 预处理报告)
            保留样本索引：在原始训练样本中的位置索引（相对于X_raw）
        """
        # 预处理缺失值
        X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.preprocess_missing_values(
            data_manager=data_manager,
            strategy=params.missing_value_strategy
        )

        # 检查数据有效性
        if len(X_clean) == 0:
            raise ValueError("预处理后没有可用的训练样本")

        if y_clean.nunique() < 2:
            raise ValueError("目标变量只有一个类别，无法训练决策树")

        # 训练决策树
        tree = DecisionTreeClassifier(
            criterion=params.criterion,
            max_depth=params.max_depth,
            min_samples_split=params.min_samples_split,
            min_samples_leaf=params.min_samples_leaf,
            max_features=params.max_features,
            random_state=params.random_state
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree.fit(X_clean, y_clean)

        return tree, X_clean, y_clean, kept_indices, report

    @staticmethod
    def convert_to_custom_tree(
        sklearn_tree: DecisionTreeClassifier,
        feature_names: List[str],
        sample_indices: np.ndarray,
        total_samples: int,
        node_sample_masks: Optional[Dict[int, np.ndarray]] = None
    ) -> TreeNode:
        """将sklearn决策树转换为自定义TreeNode结构

        Args:
            sklearn_tree: 训练好的sklearn决策树
            feature_names: 特征名称列表
            sample_indices: 原始数据中的样本索引（在完整数据集中的位置）
            total_samples: 完整数据集的样本总数
            node_sample_masks: 可选的节点样本掩码字典（基于训练样本的掩码）

        Returns:
            TreeNode: 转换后的自定义树根节点
        """
        tree = sklearn_tree.tree_

        def convert_node(
            node_id: int,
            depth: int,
            parent_id: Optional[int] = None,
            condition: str = ""
        ) -> TreeNode:
            """递归转换节点"""
            # 获取sklearn树节点信息
            left_child = tree.children_left[node_id]
            right_child = tree.children_right[node_id]
            feature_idx = tree.feature[node_id]
            threshold = tree.threshold[node_id]
            n_samples = tree.n_node_samples[node_id]

            # 创建样本掩码（长度与完整数据集一致）
            node_mask = np.zeros(total_samples, dtype=bool)

            # 如果提供了基于训练样本的掩码，将其映射到完整数据集
            if node_sample_masks is not None and node_id in node_sample_masks:
                # node_sample_masks[node_id] 是基于训练样本的布尔掩码
                train_sample_mask = node_sample_masks[node_id]
                # 将训练样本掩码映射到完整数据集中的对应位置
                # train_sample_mask 长度与 sample_indices 相同
                if len(train_sample_mask) != len(sample_indices):
                    raise ValueError(
                        f"掩码长度不一致: train_sample_mask长度={len(train_sample_mask)}, "
                        f"sample_indices长度={len(sample_indices)}"
                    )
                # 向量化操作：将train_sample_mask为True的位置映射到完整数据集
                node_mask[sample_indices[train_sample_mask]] = True

            # 调试：检查掩码长度
            if len(node_mask) != total_samples:
                raise ValueError(
                    f"节点掩码长度错误: 期望 {total_samples}, 实际 {len(node_mask)}. "
                    f"node_id={node_id}, sample_indices长度={len(sample_indices)}"
                )

            # 创建TreeNode
            if feature_idx != _tree.TREE_UNDEFINED:
                # 内部节点
                split_feature = feature_names[feature_idx]
                node = TreeNode(
                    node_id=int(node_id),
                    depth=depth,
                    sample_mask=node_mask,
                    condition=condition,
                    parent_id=int(parent_id) if parent_id is not None else None,
                    split_feature=split_feature,
                    split_threshold=threshold,
                    good_ratio=0.0,  # 稍后计算
                    bad_ratio=0.0
                )

                # 递归转换子节点
                left_condition = f"{split_feature} ≤ {threshold:.6g}"
                right_condition = f"{split_feature} > {threshold:.6g}"

                node.left_child = convert_node(
                    left_child, depth + 1, int(node_id), left_condition
                )
                node.right_child = convert_node(
                    right_child, depth + 1, int(node_id), right_condition
                )
            else:
                # 叶子节点
                # 计算好/坏样本比率（从sklearn树的值中提取）
                value = tree.value[node_id]
                total = value.sum()
                if total > 0:
                    # sklearn树的值是各类别的样本数，这里假设类别0是坏样本，类别1是好样本
                    good_ratio = value[0, 1] / total if value.shape[1] > 1 else 0.0
                    bad_ratio = value[0, 0] / total if value.shape[1] > 0 else 0.0
                else:
                    good_ratio = bad_ratio = 0.0

                node = TreeNode(
                    node_id=int(node_id),
                    depth=depth,
                    sample_mask=node_mask,
                    condition=condition,
                    parent_id=int(parent_id) if parent_id is not None else None,
                    split_feature=None,
                    split_threshold=None,
                    good_ratio=good_ratio,
                    bad_ratio=bad_ratio
                )

            return node

        # 从根节点开始转换
        root = convert_node(0, 0)
        return root

    @staticmethod
    def compute_node_sample_masks(
        sklearn_tree: DecisionTreeClassifier,
        X: pd.DataFrame
    ) -> Dict[int, np.ndarray]:
        """计算每个树节点的样本掩码

        Args:
            sklearn_tree: 训练好的sklearn决策树
            X: 特征数据（用于确定样本分配）

        Returns:
            Dict[int, np.ndarray]: 节点ID到样本掩码的映射
        """
        n_samples = len(X)
        node_masks = {}

        # 使用sklearn的决策路径计算样本分配
        decision_paths = sklearn_tree.decision_path(X)

        # decision_paths是稀疏矩阵 (n_samples, n_nodes)，默认是CSR格式
        # 转换为CSC格式以便高效按列访问
        if hasattr(decision_paths, 'tocsc'):
            decision_paths_csc = decision_paths.tocsc()
        else:
            decision_paths_csc = decision_paths

        n_nodes = decision_paths_csc.shape[1]

        # 对于每个节点，获取所有经过该节点的样本
        for node_id in range(n_nodes):
            # 获取该节点的列切片（CSC格式中indptr是列指针）
            col_start = decision_paths_csc.indptr[node_id]
            col_end = decision_paths_csc.indptr[node_id + 1]

            if col_start < col_end:
                # 有样本经过该节点
                sample_indices = decision_paths_csc.indices[col_start:col_end]
                mask = np.zeros(n_samples, dtype=bool)
                mask[sample_indices] = True
                node_masks[node_id] = mask

        return node_masks
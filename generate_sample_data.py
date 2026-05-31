from __future__ import annotations

import os

import numpy as np
import pandas as pd


def generate_sample_data(
    n_samples: int = 150_000, random_state: int = 42
) -> None:
    """
    生成一份类信贷风控场景的数据集：
    - 目标 y：1 为好样本（未违约），0 为坏样本（违约）
    - 全为数值型特征，覆盖额度、负债、逾期、查询、行为等典型变量
    - flagtrte：1 为训练样本，0 为 oot 样本
    """
    rng = np.random.default_rng(random_state)

    # 基础人群特征
    age = rng.integers(18, 65, size=n_samples)  # 年龄
    income = rng.lognormal(mean=10, sigma=0.5, size=n_samples)  # 年收入
    work_years = rng.integers(0, 30, size=n_samples)  # 工作年限

    # 授信与负债
    credit_limit = rng.lognormal(mean=11, sigma=0.6, size=n_samples)  # 授信额度
    current_balance = credit_limit * rng.uniform(0, 1.2, size=n_samples)  # 当前余额
    utilization = np.clip(current_balance / credit_limit, 0, 3.0)  # 额度使用率
    loan_amount = rng.lognormal(mean=11, sigma=0.7, size=n_samples)  # 贷款金额
    dti = rng.uniform(0, 1.5, size=n_samples)  # 收入负债比

    # 逾期行为
    max_dpd_12m = rng.choice(
        [0, 1, 7, 15, 30, 60, 90],
        size=n_samples,
        p=[0.4, 0.2, 0.15, 0.1, 0.08, 0.05, 0.02],
    )
    n_mob_late_pay = rng.poisson(lam=0.4, size=n_samples)  # 近几期逾期期数
    n_bad_loans_hist = rng.poisson(lam=0.1, size=n_samples)  # 历史不良贷款个数

    # 查询与申请行为
    n_inq_7d = rng.poisson(lam=0.3, size=n_samples)  # 7天内查询次数
    n_inq_30d = rng.poisson(lam=1.0, size=n_samples)  # 30天内查询次数
    n_inq_90d = rng.poisson(lam=2.0, size=n_samples)  # 90天内查询次数

    # 信用卡使用行为
    n_cards = rng.integers(0, 10, size=n_samples)  # 持卡数量
    avg_pay_ratio_6m = np.clip(
        rng.normal(loc=0.9, scale=0.15, size=n_samples), 0, 2.0
    )  # 近6个月平均还款率
    cash_advance_freq = rng.exponential(scale=0.3, size=n_samples)  # 取现频率

    # 账户历史
    months_on_book = rng.integers(1, 240, size=n_samples)  # 开户月数
    n_loans_active = rng.integers(0, 8, size=n_samples)  # 在贷笔数

    # 行为衍生变量（基础衍生）
    ratio_balance_income = current_balance / (income + 1e-6)
    ratio_loan_income = loan_amount / (income + 1e-6)
    ratio_cards_limit = n_cards * (credit_limit / (n_cards + 1))

    # 构造“违约风险得分”：线性 + 非线性组合
    raw_score = (
        0.03 * (age - 40)
        + 0.8 * utilization
        + 1.2 * dti
        + 1.5 * (max_dpd_12m > 30).astype(float)
        + 0.6 * n_mob_late_pay
        + 1.0 * n_bad_loans_hist
        + 0.4 * n_inq_30d
        + 0.6 * np.maximum(0, 1.0 - avg_pay_ratio_6m)
        + 0.7 * cash_advance_freq
        + 0.5 * ratio_balance_income
        + 0.7 * ratio_loan_income
    )

    # 通过逻辑函数转成违约概率，控制整体坏账率在 10%~20% 左右
    logits = -2.0 + raw_score  # 调整截距控制总体坏样本比例
    pd_bad = 1 / (1 + np.exp(-logits))
    y_bad = rng.binomial(1, pd_bad)
    # y 定义为“好样本”：1=好，0=坏
    y = 1 - y_bad

    # flagtrte：1 为训练集，0 为 oot（按时间切片的感觉，简单随机近似）
    flagtrte = rng.choice([1, 0], size=n_samples, p=[0.7, 0.3])

    base_data = {
        "y": y,
        "age": age,
        "income": income,
        "work_years": work_years,
        "credit_limit": credit_limit,
        "current_balance": current_balance,
        "utilization": utilization,
        "loan_amount": loan_amount,
        "dti": dti,
        "max_dpd_12m": max_dpd_12m,
        "n_mob_late_pay": n_mob_late_pay,
        "n_bad_loans_hist": n_bad_loans_hist,
        "n_inq_7d": n_inq_7d,
        "n_inq_30d": n_inq_30d,
        "n_inq_90d": n_inq_90d,
        "n_cards": n_cards,
        "avg_pay_ratio_6m": avg_pay_ratio_6m,
        "cash_advance_freq": cash_advance_freq,
        "months_on_book": months_on_book,
        "n_loans_active": n_loans_active,
        "ratio_balance_income": ratio_balance_income,
        "ratio_loan_income": ratio_loan_income,
        "ratio_cards_limit": ratio_cards_limit,
        "flagtrte": flagtrte,
    }

    # 额外生成一批数值衍生变量（模拟更多特征，方便测试 100 维左右的场景）
    extra_features = {}
    base_keys = [
        "utilization",
        "dti",
        "max_dpd_12m",
        "n_mob_late_pay",
        "n_bad_loans_hist",
        "n_inq_30d",
        "avg_pay_ratio_6m",
        "cash_advance_freq",
        "ratio_balance_income",
        "ratio_loan_income",
    ]
    for i in range(1, 31):  # 生成 30 个衍生变量 feat_01 ~ feat_30
        k = base_keys[(i - 1) % len(base_keys)]
        noise = rng.normal(loc=0.0, scale=0.1, size=n_samples)
        extra_features[f"feat_{i:02d}"] = base_data[k] * (1 + noise)

    all_data = {**base_data, **extra_features}
    df = pd.DataFrame(all_data)

    data_path = "sample_data.csv"
    df.to_csv(data_path, index=False)

    # 字段字典
    fields = [
        "y",
        "age",
        "income",
        "work_years",
        "credit_limit",
        "current_balance",
        "utilization",
        "loan_amount",
        "dti",
        "max_dpd_12m",
        "n_mob_late_pay",
        "n_bad_loans_hist",
        "n_inq_7d",
        "n_inq_30d",
        "n_inq_90d",
        "n_cards",
        "avg_pay_ratio_6m",
        "cash_advance_freq",
        "months_on_book",
        "n_loans_active",
        "ratio_balance_income",
        "ratio_loan_income",
        "ratio_cards_limit",
    ]
    cn_names = [
        "是否为好样本(1=好,0=坏)",
        "年龄",
        "年收入",
        "工作年限",
        "授信额度",
        "当前余额",
        "额度使用率",
        "贷款金额",
        "收入负债比",
        "近12个月最大逾期天数",
        "近几期逾期期数",
        "历史不良贷款个数",
        "7天内查询次数",
        "30天内查询次数",
        "90天内查询次数",
        "持卡数量",
        "近6个月平均还款率",
        "取现频率",
        "开户月数",
        "在贷笔数",
        "余额/收入比",
        "贷款金额/收入比",
        "持卡数×单卡额度衍生",
    ]

    # 为衍生变量补充中文名：衍生变量01、衍生变量02...
    for i in range(1, 31):
        fields.append(f"feat_{i:02d}")
        cn_names.append(f"衍生变量{i:02d}")

    fields.append("flagtrte")
    cn_names.append("训练/样本集标识")

    dict_df = pd.DataFrame({"field": fields, "cn_name": cn_names})
    dict_path = "sample_dict.csv"
    dict_df.to_csv(dict_path, index=False)

    print(f"已生成示例数据: {os.path.abspath(data_path)}")
    print(f"已生成字段字典: {os.path.abspath(dict_path)}")


if __name__ == "__main__":
    generate_sample_data()


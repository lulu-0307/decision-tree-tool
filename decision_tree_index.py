def apply_decision_tree(x):
    """
    x: dict-like 对象，例如 {'age': 35, 'income': 100000, ...}
    返回值：叶子节点序号（1,2,3,...）
    """
    if x.get('feat_30', 0) <= 2.29202 and x.get('utilization', 0) <= 0.569969 and x.get('work_years', 0) <= 12:
        return 1
    elif x.get('feat_30', 0) <= 2.29202 and x.get('utilization', 0) <= 0.569969 and x.get('work_years', 0) > 12:
        return 2
    elif x.get('feat_30', 0) <= 2.29202 and x.get('utilization', 0) > 0.569969:
        return 3
    elif x.get('feat_30', 0) > 2.29202 and x.get('loan_amount', 0) <= 82734.8:
        return 4
    elif x.get('feat_30', 0) > 2.29202 and x.get('loan_amount', 0) > 82734.8 and x.get('n_loans_active', 0) <= 4:
        return 5
    elif x.get('feat_30', 0) > 2.29202 and x.get('loan_amount', 0) > 82734.8 and x.get('n_loans_active', 0) > 4:
        return 6
    # 默认返回值，可根据需要修改
    return None

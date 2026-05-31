#!/usr/bin/env python3
"""
调试掩码计算问题
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.data_manager import DataManager
from core.sklearn_adapter import SklearnTreeAdapter, SklearnTreeParams

def test_small_tree():
    """用小树测试掩码关系"""
    print("=== 用小树测试掩码关系 ===")

    # 创建一个小数据集
    data = pd.DataFrame({
        'flagtrte': [1, 1, 1, 1, 1, 0, 0],
        'y': [1, 0, 1, 0, 1, 1, 0],
        'feat1': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        'feat2': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    })

    dm = DataManager()
    dm.df = data
    dm.dict_map = {'feat1': '特征1', 'feat2': '特征2'}

    # 训练浅层树
    params = SklearnTreeParams(max_depth=2, min_samples_leaf=1)
    sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

    print(f"sklearn树节点数: {sklearn_tree.tree_.node_count}")
    print(f"训练样本数: {len(X_clean)}")

    # 计算节点掩码
    node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)
    print(f"计算出的掩码节点数: {len(node_masks)}")

    # 检查决策路径
    decision_paths = sklearn_tree.decision_path(X_clean)
    print(f"决策路径形状: {decision_paths.shape}")

    # 打印每个节点的样本数
    for node_id in sorted(node_masks.keys()):
        mask = node_masks[node_id]
        print(f"节点 {node_id}: {mask.sum()} 样本")

    # 转换树
    train_indices = np.where(dm.train_mask)[0]
    sample_indices = train_indices[kept_indices]

    root = SklearnTreeAdapter.convert_to_custom_tree(
        sklearn_tree=sklearn_tree,
        feature_names=dm.feature_list(),
        sample_indices=sample_indices,
        total_samples=len(dm.df),
        node_sample_masks=node_masks
    )

    # 检查掩码关系
    def check_mask_relationships(node, depth=0):
        if node is None:
            return

        indent = "  " * depth
        print(f"{indent}节点 {node.node_id} (深度 {depth}): {node.sample_mask.sum()} 样本")

        if not node.is_leaf():
            left = node.left_child
            right = node.right_child

            left_mask = left.sample_mask
            right_mask = right.sample_mask
            parent_mask = node.sample_mask

            # 检查子集关系
            left_in_parent = (left_mask & parent_mask == left_mask).all()
            right_in_parent = (right_mask & parent_mask == right_mask).all()

            print(f"{indent}  左子节点 {left.node_id} 在父节点中: {left_in_parent}")
            print(f"{indent}  右子节点 {right.node_id} 在父节点中: {right_in_parent}")

            if not left_in_parent:
                # 调试：找出哪些样本在左子节点但不在父节点
                diff = left_mask & ~parent_mask
                diff_indices = np.where(diff)[0]
                print(f"{indent}    差异样本索引: {diff_indices}")
                # 检查这些样本在决策路径中
                for idx in diff_indices[:5]:  # 前几个
                    path = decision_paths.indices[decision_paths.indptr[idx]:decision_paths.indptr[idx+1]]
                    print(f"{indent}      样本 {idx} 路径: {path}")

            # 检查左右子节点是否不相交
            left_right_intersection = (left_mask & right_mask).sum()
            print(f"{indent}  左右子节点交集样本数: {left_right_intersection}")

            check_mask_relationships(left, depth + 1)
            check_mask_relationships(right, depth + 1)

    check_mask_relationships(root)

    # 打印sklearn树结构
    print("\n=== sklearn树结构 ===")
    tree = sklearn_tree.tree_
    for i in range(tree.node_count):
        left = tree.children_left[i]
        right = tree.children_right[i]
        feature = tree.feature[i]
        threshold = tree.threshold[i]
        n_samples = tree.n_node_samples[i]

        if left == -1:  # 叶子节点
            print(f"节点 {i}: 叶子, {n_samples} 样本, 值: {tree.value[i]}")
        else:
            print(f"节点 {i}: 特征 {feature} ≤ {threshold:.3f}, {n_samples} 样本")

    return sklearn_tree, node_masks, root

def test_mask_calculation():
    """测试掩码计算是否正确"""
    print("\n=== 测试掩码计算 ===")

    # 创建更简单的数据
    np.random.seed(42)
    n_samples = 10
    data = pd.DataFrame({
        'flagtrte': [1] * n_samples,
        'y': np.random.choice([0, 1], n_samples),
        'x1': np.random.randn(n_samples),
        'x2': np.random.randn(n_samples)
    })

    dm = DataManager()
    dm.df = data
    dm.dict_map = {'x1': 'X1', 'x2': 'X2'}

    params = SklearnTreeParams(max_depth=3, min_samples_leaf=1)
    sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

    # 计算节点掩码
    node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)

    # 验证：每个样本应该出现在从根到叶子的路径上的所有节点中
    decision_paths = sklearn_tree.decision_path(X_clean)

    for sample_idx in range(len(X_clean)):
        path = decision_paths.indices[decision_paths.indptr[sample_idx]:decision_paths.indptr[sample_idx+1]]

        # 检查路径中的每个节点是否在node_masks中，并且该样本的掩码为True
        for node_id in path:
            if node_id in node_masks:
                assert node_masks[node_id][sample_idx], f"样本 {sample_idx} 应在节点 {node_id} 掩码中但不在"
            else:
                print(f"警告: 节点 {node_id} 不在node_masks中")

    print("✓ 掩码计算验证通过")

    # 打印掩码统计
    print(f"\n掩码统计:")
    for node_id in sorted(node_masks.keys()):
        mask = node_masks[node_id]
        print(f"节点 {node_id}: {mask.sum()} 样本")

if __name__ == "__main__":
    test_small_tree()
    test_mask_calculation()
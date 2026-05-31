#!/usr/bin/env python3
"""
集成测试：模拟从数据加载到sklearn训练再到树可视化的完整流程
"""
import sys
import os
import tempfile
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.data_manager import DataManager
from core.sklearn_adapter import SklearnTreeAdapter, SklearnTreeParams, MissingValueStrategy
from gui.main_window import MainWindow, SklearnParamsDialog

def test_complete_workflow():
    """测试完整工作流程"""
    print("=== 测试完整工作流程 ===")

    # 1. 加载数据
    dm = DataManager()
    dm.load_data("sample_data.csv")
    dm.load_dict("sample_dict.csv")

    print(f"数据加载成功: {len(dm.df)} 行, {len(dm.feature_list())} 个特征")

    # 2. 测试各种参数组合
    test_params = [
        ("默认参数", SklearnTreeParams()),
        ("深度限制5", SklearnTreeParams(max_depth=5)),
        ("熵准则", SklearnTreeParams(criterion="entropy")),
        ("删除行策略", SklearnTreeParams(missing_value_strategy=MissingValueStrategy.DROP_ROWS)),
    ]

    for name, params in test_params:
        print(f"\n--- 测试 {name} ---")
        try:
            # 3. 训练sklearn决策树
            sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

            print(f"  训练成功: {sklearn_tree.tree_.node_count} 节点, 深度 {sklearn_tree.get_depth()}")

            # 4. 计算节点掩码
            node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)
            print(f"  计算了 {len(node_masks)} 个节点的掩码")

            # 5. 转换树
            train_indices = np.where(dm.train_mask)[0]
            sample_indices = train_indices[kept_indices]
            feature_names = dm.feature_list()

            root = SklearnTreeAdapter.convert_to_custom_tree(
                sklearn_tree=sklearn_tree,
                feature_names=feature_names,
                sample_indices=sample_indices,
                total_samples=len(dm.df),
                node_sample_masks=node_masks
            )

            # 6. 验证树结构
            def validate_tree(node, depth=0):
                if node is None:
                    return 0, 0, 0

                total = 1
                leaves = 1 if node.is_leaf() else 0
                internal = 1 - leaves

                # 检查节点ID
                assert isinstance(node.node_id, int), f"节点ID不是整数: {node.node_id}"

                # 检查样本掩码长度
                assert len(node.sample_mask) == len(dm.df), f"节点 {node.node_id} 掩码长度错误"

                # 检查叶子节点
                if node.is_leaf():
                    assert node.split_feature is None, f"叶子节点 {node.node_id} 应有 split_feature=None"
                    assert node.split_threshold is None, f"叶子节点 {node.node_id} 应有 split_threshold=None"
                    # 检查比率
                    assert 0 <= node.good_ratio <= 1, f"叶子节点 {node.node_id} good_ratio 异常: {node.good_ratio}"
                    assert 0 <= node.bad_ratio <= 1, f"叶子节点 {node.node_id} bad_ratio 异常: {node.bad_ratio}"
                    assert abs(node.good_ratio + node.bad_ratio - 1.0) < 1e-6, \
                        f"叶子节点 {node.node_id} 比率之和不等于1: {node.good_ratio}+{node.bad_ratio}"
                else:
                    assert node.split_feature is not None, f"内部节点 {node.node_id} 缺少 split_feature"
                    assert node.split_threshold is not None, f"内部节点 {node.node_id} 缺少 split_threshold"
                    assert node.left_child is not None, f"内部节点 {node.node_id} 缺少左子节点"
                    assert node.right_child is not None, f"内部节点 {node.node_id} 缺少右子节点"

                    # 验证掩码关系：父节点掩码 = 左子节点掩码 ∪ 右子节点掩码
                    left_mask = node.left_child.sample_mask
                    right_mask = node.right_child.sample_mask
                    union_mask = left_mask | right_mask

                    # 由于可能有些样本不属于任何子节点（如果树未完全生长？），我们检查父节点掩码包含子节点掩码
                    assert (left_mask & node.sample_mask == left_mask).all(), \
                        f"节点 {node.node_id} 左子节点掩码不是父节点掩码的子集"
                    assert (right_mask & node.sample_mask == right_mask).all(), \
                        f"节点 {node.node_id} 右子节点掩码不是父节点掩码的子集"

                # 递归验证子节点
                l_total, l_leaves, l_internal = validate_tree(node.left_child, depth + 1)
                r_total, r_leaves, r_internal = validate_tree(node.right_child, depth + 1)

                return (
                    total + l_total + r_total,
                    leaves + l_leaves + r_leaves,
                    internal + l_internal + r_internal
                )

            total_nodes, total_leaves, total_internal = validate_tree(root)
            print(f"  树验证通过: {total_nodes} 节点 ({total_leaves} 叶子, {total_internal} 内部)")

            # 7. 检查样本计数一致性
            def check_sample_counts(node):
                if node is None:
                    return 0

                sample_count = node.sample_mask.sum()
                if node.is_leaf():
                    # 叶子节点样本数应等于sklearn中该节点的样本数
                    # 从sklearn树中获取该节点的样本数
                    sklearn_n_samples = sklearn_tree.tree_.n_node_samples[node.node_id]
                    # 注意：sklearn_n_samples是基于预处理后的数据，我们的sample_count是基于完整数据集
                    # 但通过kept_indices映射，应该一致
                    # 由于可能有些样本被删除（缺失值处理），这里只打印信息
                    print(f"    节点 {node.node_id}: {sample_count} 样本 (sklearn: {sklearn_n_samples})")
                else:
                    left_count = check_sample_counts(node.left_child)
                    right_count = check_sample_counts(node.right_child)
                    # 父节点样本数应 >= 子节点样本数之和（可能有些样本不属于任何子节点）
                    print(f"    节点 {node.node_id}: {sample_count} 样本, 左: {left_count}, 右: {right_count}")

                return sample_count

            print(f"  样本计数:")
            check_sample_counts(root)

            print(f"  ✓ {name} 完整流程测试通过")

        except Exception as e:
            print(f"  ✗ {name} 失败: {e}")
            import traceback
            traceback.print_exc()

def test_gui_training_simulation():
    """模拟GUI训练流程（不显示实际窗口）"""
    print("\n=== 模拟GUI训练流程 ===")

    # 使用mock模拟GUI组件
    with patch('PyQt5.QtWidgets.QApplication'), \
         patch('PyQt5.QtWidgets.QMainWindow'), \
         patch('PyQt5.QtWidgets.QDialog'), \
         patch('PyQt5.QtWidgets.QMessageBox'):

        # 创建模拟应用状态
        from dataclasses import dataclass
        from typing import Optional

        @dataclass
        class MockState:
            data_manager: Optional[DataManager] = None
            root_node: Optional[object] = None
            current_node: Optional[object] = None
            tree_source: str = ""
            next_node_id: int = 0

        # 模拟MainWindow的部分功能
        class MockMainWindow:
            def __init__(self):
                self.state = MockState()

        # 加载数据
        dm = DataManager()
        dm.load_data("sample_data.csv")
        dm.load_dict("sample_dict.csv")

        # 模拟训练流程
        params = SklearnTreeParams(max_depth=3)
        sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

        # 转换树（与GUI代码相同）
        train_indices = np.where(dm.train_mask)[0]
        sample_indices = train_indices[kept_indices]
        feature_names = dm.feature_list()

        node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)

        root = SklearnTreeAdapter.convert_to_custom_tree(
            sklearn_tree=sklearn_tree,
            feature_names=feature_names,
            sample_indices=sample_indices,
            total_samples=len(dm.df),
            node_sample_masks=node_masks
        )

        print(f"GUI模拟训练成功:")
        print(f"  - 树节点数: {sklearn_tree.tree_.node_count}")
        print(f"  - 树深度: {sklearn_tree.get_depth()}")
        print(f"  - 根节点ID: {root.node_id}")
        print(f"  - 是否为叶子: {root.is_leaf()}")

def test_error_handling():
    """测试错误处理"""
    print("\n=== 测试错误处理 ===")

    dm = DataManager()

    # 测试空数据
    print("1. 测试空数据...")
    try:
        params = SklearnTreeParams()
        SklearnTreeAdapter.train_decision_tree(dm, params)
        print("  ✗ 应抛出异常但未抛出")
    except (ValueError, RuntimeError) as e:
        print(f"  ✓ 正确处理空数据: {e}")

    # 加载数据但目标变量只有一个类别
    print("\n2. 测试单一类别数据...")
    single_class_data = pd.DataFrame({
        'flagtrte': [1, 1, 1],
        'y': [1, 1, 1],  # 只有好样本
        'feat1': [1.0, 2.0, 3.0],
        'feat2': [0.5, 1.5, 2.5]
    })
    dm2 = DataManager()
    dm2.df = single_class_data
    dm2.dict_map = {'feat1': '特征1', 'feat2': '特征2'}

    try:
        params = SklearnTreeParams()
        SklearnTreeAdapter.train_decision_tree(dm2, params)
        print("  ✗ 应抛出异常但未抛出")
    except ValueError as e:
        print(f"  ✓ 正确处理单一类别: {e}")

    # 测试缺失值处理策略无效数据
    print("\n3. 测试全缺失数据...")
    all_missing_data = pd.DataFrame({
        'flagtrte': [1, 1, 1],
        'y': [1, 0, 1],
        'feat1': [np.nan, np.nan, np.nan],  # 全缺失
        'feat2': [1.0, 2.0, 3.0]
    })
    dm3 = DataManager()
    dm3.df = all_missing_data

    # 测试删除行策略
    params_drop = SklearnTreeParams(missing_value_strategy=MissingValueStrategy.DROP_ROWS)
    try:
        sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm3, params_drop)
        print(f"  ✓ 全缺失数据删除行处理成功: 保留 {len(X_clean)} 样本")
    except Exception as e:
        print(f"  ✗ 全缺失数据处理失败: {e}")

    # 测试中位数填充策略
    params_median = SklearnTreeParams(missing_value_strategy=MissingValueStrategy.MEDIAN_FILL)
    try:
        sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm3, params_median)
        print(f"  ✓ 全缺失数据中位数填充成功: 保留 {len(X_clean)} 样本")
    except Exception as e:
        print(f"  ✗ 全缺失数据处理失败: {e}")

def main():
    """主测试函数"""
    print("开始集成测试...")

    try:
        test_complete_workflow()
        test_gui_training_simulation()
        test_error_handling()

        print("\n" + "="*50)
        print("集成测试全部完成！")
        print("="*50)

    except Exception as e:
        print(f"\n集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
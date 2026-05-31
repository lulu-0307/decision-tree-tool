#!/usr/bin/env python3
"""
测试sklearn适配器的独立测试脚本
"""
import pandas as pd
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.data_manager import DataManager
from core.sklearn_adapter import SklearnTreeAdapter, SklearnTreeParams, MissingValueStrategy
from core.tree import TreeNode

def test_data_loading():
    """测试数据加载和基本属性"""
    print("=== 测试数据加载 ===")
    dm = DataManager()
    dm.load_data("sample_data.csv")
    dm.load_dict("sample_dict.csv")

    print(f"数据行数: {len(dm.df)}")
    print(f"特征数量: {len(dm.feature_list())}")
    print(f"训练样本数: {dm.train_mask.sum()}")
    print(f"OOT样本数: {dm.oot_mask.sum()}")
    print(f"好样本数 (y=1): {(dm.df['y'] == 1).sum()}")
    print(f"坏样本数 (y=0): {(dm.df['y'] == 0).sum()}")

    # 检查必需的列
    assert 'flagtrte' in dm.df.columns, "缺少flagtrte列"
    assert 'y' in dm.df.columns, "缺少y列"
    assert dm.is_ready, "数据管理器未就绪"
    print("✓ 数据加载测试通过")
    return dm

def test_missing_value_preprocessing():
    """测试缺失值预处理"""
    print("\n=== 测试缺失值预处理 ===")
    dm = DataManager()
    dm.load_data("sample_data.csv")

    # 测试各种策略
    strategies = [
        MissingValueStrategy.MEDIAN_FILL,
        MissingValueStrategy.MEAN_FILL,
        MissingValueStrategy.CONSTANT_FILL,
        MissingValueStrategy.DROP_ROWS
    ]

    for strategy in strategies:
        print(f"\n测试策略: {strategy.value}")
        try:
            X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.preprocess_missing_values(
                data_manager=dm,
                strategy=strategy
            )

            print(f"  原始行数: {report.original_rows}")
            print(f"  最终行数: {report.final_rows}")
            print(f"  删除行数: {report.dropped_rows}")
            print(f"  填充字段: {len(report.filled_features)}")

            # 检查没有NaN值
            assert not X_clean.isna().any().any(), f"{strategy.value}后仍有NaN值"
            assert len(X_clean) == len(y_clean), "X和y长度不一致"
            assert len(X_clean) == report.final_rows, "报告行数不一致"

            print(f"  ✓ {strategy.value} 测试通过")
        except Exception as e:
            print(f"  ✗ {strategy.value} 失败: {e}")
            raise

def test_sklearn_training():
    """测试sklearn决策树训练"""
    print("\n=== 测试sklearn决策树训练 ===")
    dm = DataManager()
    dm.load_data("sample_data.csv")
    dm.load_dict("sample_dict.csv")

    # 测试不同参数组合
    test_cases = [
        ("默认参数", SklearnTreeParams()),
        ("限制深度", SklearnTreeParams(max_depth=5)),
        ("熵准则", SklearnTreeParams(criterion="entropy")),
        ("最小样本分裂", SklearnTreeParams(min_samples_split=10)),
        ("最小叶子样本", SklearnTreeParams(min_samples_leaf=5)),
        ("删除行策略", SklearnTreeParams(missing_value_strategy=MissingValueStrategy.DROP_ROWS)),
        ("常数填充策略", SklearnTreeParams(missing_value_strategy=MissingValueStrategy.CONSTANT_FILL)),
    ]

    for name, params in test_cases:
        print(f"\n测试: {name}")
        try:
            sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

            print(f"  树节点数: {sklearn_tree.tree_.node_count}")
            print(f"  树深度: {sklearn_tree.get_depth()}")
            print(f"  训练样本数: {len(X_clean)}")

            # 检查树是否训练成功
            assert sklearn_tree.tree_.node_count > 0, "树没有节点"
            assert sklearn_tree.get_depth() >= 0, "深度无效"

            # 转换树
            train_indices = np.where(dm.train_mask)[0]
            sample_indices = train_indices[kept_indices]
            feature_names = dm.feature_list()

            # 计算节点样本掩码
            node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)
            print(f"  叶子节点数: {len(node_masks)}")

            # 转换sklearn树为自定义树
            root = SklearnTreeAdapter.convert_to_custom_tree(
                sklearn_tree=sklearn_tree,
                feature_names=feature_names,
                sample_indices=sample_indices,
                total_samples=len(dm.df),
                node_sample_masks=node_masks
            )

            # 检查树结构
            def check_node(node):
                if node.is_leaf():
                    assert node.split_feature is None, "叶子节点应有split_feature=None"
                    assert node.split_threshold is None, "叶子节点应有split_threshold=None"
                    # 检查比率在0-1之间
                    assert 0 <= node.good_ratio <= 1, f"叶子节点good_ratio异常: {node.good_ratio}"
                    assert 0 <= node.bad_ratio <= 1, f"叶子节点bad_ratio异常: {node.bad_ratio}"
                    # 检查比率之和接近1（可能有浮点误差）
                    assert abs(node.good_ratio + node.bad_ratio - 1.0) < 1e-6, f"比率之和不等于1: {node.good_ratio}+{node.bad_ratio}"
                else:
                    assert node.split_feature is not None, "内部节点应有split_feature"
                    assert node.split_threshold is not None, "内部节点应有split_threshold"
                    assert node.left_child is not None, "内部节点应有左子节点"
                    assert node.right_child is not None, "内部节点应有右子节点"
                    # 递归检查子节点
                    check_node(node.left_child)
                    check_node(node.right_child)

            check_node(root)
            print(f"  ✓ {name} 测试通过")

        except Exception as e:
            print(f"  ✗ {name} 失败: {e}")
            import traceback
            traceback.print_exc()

def test_tree_conversion_details():
    """测试树转换的细节"""
    print("\n=== 测试树转换细节 ===")
    dm = DataManager()
    dm.load_data("sample_data.csv")

    params = SklearnTreeParams(max_depth=3)  # 限制深度以便调试
    sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

    train_indices = np.where(dm.train_mask)[0]
    sample_indices = train_indices[kept_indices]
    feature_names = dm.feature_list()

    # 计算节点样本掩码
    node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)

    print(f"sklearn树节点数: {sklearn_tree.tree_.node_count}")
    print(f"计算出的掩码节点数: {len(node_masks)}")
    print(f"样本索引长度: {len(sample_indices)}")

    # 检查node_masks中的节点是否都是叶子节点
    tree = sklearn_tree.tree_
    leaf_nodes = np.where(tree.children_left == -1)[0]
    print(f"sklearn叶子节点: {leaf_nodes.tolist()}")
    print(f"node_masks中的节点: {sorted(node_masks.keys())}")

    # 检查node_masks是否包含所有叶子节点
    missing_leaves = set(leaf_nodes) - set(node_masks.keys())
    if missing_leaves:
        print(f"警告: 有些叶子节点没有掩码: {missing_leaves}")

    # 检查非叶子节点是否有掩码
    non_leaf_nodes = set(node_masks.keys()) - set(leaf_nodes)
    if non_leaf_nodes:
        print(f"警告: node_masks包含非叶子节点: {non_leaf_nodes}")

    # 转换树
    root = SklearnTreeAdapter.convert_to_custom_tree(
        sklearn_tree=sklearn_tree,
        feature_names=feature_names,
        sample_indices=sample_indices,
        total_samples=len(dm.df),
        node_sample_masks=node_masks
    )

    # 统计节点
    def count_nodes(node):
        if node is None:
            return 0, 0, 0
        total = 1
        leaves = 1 if node.is_leaf() else 0
        internal = 1 - leaves

        l_total, l_leaves, l_internal = count_nodes(node.left_child)
        r_total, r_leaves, r_internal = count_nodes(node.right_child)

        return (
            total + l_total + r_total,
            leaves + l_leaves + r_leaves,
            internal + l_internal + r_internal
        )

    total_nodes, total_leaves, total_internal = count_nodes(root)
    print(f"转换后树统计:")
    print(f"  总节点数: {total_nodes}")
    print(f"  叶子节点数: {total_leaves}")
    print(f"  内部节点数: {total_internal}")

    # 检查节点ID是否唯一
    node_ids = set()
    def collect_ids(node):
        if node:
            node_ids.add(node.node_id)
            collect_ids(node.left_child)
            collect_ids(node.right_child)

    collect_ids(root)
    print(f"唯一节点ID数: {len(node_ids)} (应与总节点数一致: {total_nodes})")
    assert len(node_ids) == total_nodes, "节点ID不唯一"

    print("✓ 树转换细节测试通过")

def test_edge_cases():
    """测试边界情况"""
    print("\n=== 测试边界情况 ===")

    # 测试小数据集
    print("\n1. 测试小数据集")
    small_data = pd.DataFrame({
        'flagtrte': [1, 1, 1, 0, 0],
        'y': [1, 0, 1, 1, 0],
        'feat1': [1.0, 2.0, 3.0, 4.0, 5.0],
        'feat2': [0.5, 1.5, 2.5, 3.5, 4.5]
    })

    dm = DataManager()
    dm.df = small_data
    dm.dict_map = {'feat1': '特征1', 'feat2': '特征2'}

    params = SklearnTreeParams(max_depth=2)
    try:
        sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)
        print(f"  小数据集训练成功，节点数: {sklearn_tree.tree_.node_count}")
    except Exception as e:
        print(f"  小数据集训练失败: {e}")

    # 测试类别不平衡数据
    print("\n2. 测试类别不平衡数据")
    imbalanced_data = pd.DataFrame({
        'flagtrte': [1] * 100 + [0] * 30,
        'y': [1] * 95 + [0] * 5 + [1] * 25 + [0] * 5,  # 95%好样本
        'feat1': np.random.randn(130),
        'feat2': np.random.randn(130)
    })

    dm2 = DataManager()
    dm2.df = imbalanced_data
    dm2.dict_map = {'feat1': '特征1', 'feat2': '特征2'}

    try:
        sklearn_tree2, X_clean2, y_clean2, kept_indices2, report2 = SklearnTreeAdapter.train_decision_tree(dm2, params)
        print(f"  类别不平衡数据训练成功，节点数: {sklearn_tree2.tree_.node_count}")
    except Exception as e:
        print(f"  类别不平衡数据训练失败: {e}")

    print("✓ 边界情况测试完成")

def main():
    """主测试函数"""
    print("开始sklearn拟合功能检测...")

    try:
        dm = test_data_loading()
        test_missing_value_preprocessing()
        test_sklearn_training()
        test_tree_conversion_details()
        test_edge_cases()

        print("\n" + "="*50)
        print("所有测试完成！")
        print("="*50)

    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
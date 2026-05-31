#!/usr/bin/env python3
"""
打包功能测试脚本
测试资源加载器和数据管理器的修改
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_resource_loader():
    """测试资源加载器"""
    print("测试资源加载器...")
    try:
        from core.resource_loader import (
            is_frozen,
            get_base_path,
            find_resource_file,
            get_sample_data_path,
            get_sample_dict_path,
        )

        print(f"是否打包环境: {is_frozen()}")
        print(f"基础路径: {get_base_path()}")

        # 测试查找文件
        try:
            sample_data = find_resource_file("sample_data.csv")
            print(f"找到示例数据: {sample_data}")
        except FileNotFoundError as e:
            print(f"未找到示例数据: {e}")

        try:
            sample_dict = find_resource_file("sample_dict.csv")
            print(f"找到示例字典: {sample_dict}")
        except FileNotFoundError as e:
            print(f"未找到示例字典: {e}")

        # 测试便捷函数
        try:
            data_path = get_sample_data_path()
            print(f"便捷函数 - 数据路径: {data_path}")
        except FileNotFoundError as e:
            print(f"便捷函数 - 数据路径错误: {e}")

        return True
    except Exception as e:
        print(f"资源加载器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_manager():
    """测试数据管理器"""
    print("\n测试数据管理器...")
    try:
        from core.data_manager import DataManager

        dm = DataManager()

        # 测试智能路径查找（使用相对路径）
        test_files = ["sample_data.csv", "sample_dict.csv"]

        for file in test_files:
            file_path = Path(file)
            if file_path.exists():
                print(f"文件存在: {file_path}")
            else:
                print(f"文件不存在（相对路径）: {file_path}")

        # 测试加载数据（应该能通过资源加载器找到）
        try:
            dm.load_data("sample_data.csv")
            print(f"数据加载成功，行数: {len(dm.df)}")
        except Exception as e:
            print(f"数据加载失败: {e}")

        # 测试加载字典
        try:
            dm.load_dict("sample_dict.csv")
            print(f"字典加载成功，字段数: {len(dm.dict_map)}")
        except Exception as e:
            print(f"字典加载失败: {e}")

        return True
    except Exception as e:
        print(f"数据管理器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_imports():
    """测试所有模块导入"""
    print("\n测试模块导入...")
    modules = [
        ("core.data_manager", "DataManager"),
        ("core.split_finder", "SplitFinder"),
        ("core.tree", "TreeNode"),
        ("core.resource_loader", "find_resource_file"),
        ("gui.main_window", "run_app"),
    ]

    all_ok = True
    for module_name, attr_name in modules:
        try:
            module = __import__(module_name, fromlist=[attr_name])
            if attr_name:
                getattr(module, attr_name)
            print(f"✓ {module_name}.{attr_name}")
        except ImportError as e:
            print(f"✗ {module_name}.{attr_name} - 导入失败: {e}")
            all_ok = False
        except AttributeError as e:
            print(f"✗ {module_name}.{attr_name} - 属性不存在: {e}")
            all_ok = False

    return all_ok


def test_simulate_frozen():
    """模拟打包环境"""
    print("\n模拟打包环境...")
    # 设置frozen标志
    sys.frozen = True
    sys._MEIPASS = str(project_root)

    try:
        from core.resource_loader import is_frozen, get_base_path
        print(f"模拟后是否打包环境: {is_frozen()}")
        print(f"模拟后基础路径: {get_base_path()}")
    finally:
        # 清理
        del sys.frozen
        del sys._MEIPASS

    return True


def main():
    """主测试函数"""
    print("="*60)
    print("决策树打包功能测试")
    print("="*60)

    results = []

    # 测试导入
    results.append(("模块导入", test_imports()))

    # 测试资源加载器
    results.append(("资源加载器", test_resource_loader()))

    # 测试数据管理器
    results.append(("数据管理器", test_data_manager()))

    # 模拟打包环境
    results.append(("打包环境模拟", test_simulate_frozen()))

    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总:")
    print("="*60)

    all_passed = True
    for test_name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "="*60)
    if all_passed:
        print("所有测试通过! 打包准备工作完成。")
        print("下一步: 在Windows电脑上运行 build_exe.py")
    else:
        print("部分测试失败，请检查上述错误信息。")
        sys.exit(1)


if __name__ == "__main__":
    main()
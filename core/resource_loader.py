"""
资源文件路径处理模块

用于处理PyInstaller打包后的资源文件路径问题。
支持开发环境和打包环境的透明切换。
"""

import sys
import os
from pathlib import Path
from typing import Optional, Union


def is_frozen() -> bool:
    """检查是否运行在PyInstaller打包的环境中"""
    return getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS')


def get_base_path() -> Path:
    """
    获取基础路径：
    - 打包环境：返回EXE所在目录
    - 开发环境：返回项目根目录
    """
    if is_frozen():
        # PyInstaller创建的临时文件夹路径
        return Path(sys.executable).parent
    else:
        # 开发环境，返回脚本所在目录的父目录（项目根目录）
        return Path(__file__).parent


def find_resource_file(filename: str, subdir: str = "") -> str:
    """
    智能查找资源文件路径

    Args:
        filename: 文件名（如 "sample_data.csv"）
        subdir: 子目录名（如 "data"），默认为空

    Returns:
        资源文件的绝对路径

    Raises:
        FileNotFoundError: 如果找不到文件
    """
    base_path = get_base_path()

    # 搜索位置优先级：
    search_paths = []

    # 1. 直接在当前目录查找
    search_paths.append(base_path / filename)

    # 2. 在子目录中查找
    if subdir:
        search_paths.append(base_path / subdir / filename)

    # 3. 在项目根目录的父目录中查找（针对开发环境）
    if not is_frozen():
        parent_path = base_path.parent
        search_paths.append(parent_path / filename)
        if subdir:
            search_paths.append(parent_path / subdir / filename)

    # 4. 如果打包运行，也在临时解压目录中查找
    if is_frozen():
        meipass_path = Path(sys._MEIPASS)
        search_paths.append(meipass_path / filename)
        if subdir:
            search_paths.append(meipass_path / subdir / filename)

    # 尝试所有路径
    for path in search_paths:
        if path.exists():
            return str(path.absolute())

    # 如果都找不到，提供有用的错误信息
    error_msg = f"找不到资源文件: {filename}"
    if subdir:
        error_msg += f" (在目录 '{subdir}' 中)"
    error_msg += f"\n搜索过的位置:\n"
    for path in search_paths:
        error_msg += f"  - {path}\n"

    raise FileNotFoundError(error_msg)


def load_text_resource(filename: str, subdir: str = "") -> str:
    """加载文本资源文件"""
    filepath = find_resource_file(filename, subdir)
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def list_available_resources(extension: str = "", subdir: str = "") -> list[str]:
    """
    列出可用的资源文件

    Args:
        extension: 文件扩展名过滤器，如 ".csv"
        subdir: 子目录名

    Returns:
        可用资源文件列表
    """
    base_path = get_base_path()
    search_path = base_path
    if subdir:
        search_path = search_path / subdir

    if not search_path.exists():
        return []

    resources = []
    for item in search_path.iterdir():
        if item.is_file():
            if not extension or item.suffix.lower() == extension.lower():
                resources.append(item.name)

    return sorted(resources)


# 常用资源文件的便捷函数
def get_sample_data_path() -> str:
    """获取示例数据文件路径"""
    return find_resource_file("sample_data.csv")


def get_sample_dict_path() -> str:
    """获取示例字典文件路径"""
    return find_resource_file("sample_dict.csv")


def get_decision_tree_image_path() -> str:
    """获取决策树示例图片路径"""
    return find_resource_file("decision_tree.png")


if __name__ == "__main__":
    # 测试代码
    print(f"是否打包环境: {is_frozen()}")
    print(f"基础路径: {get_base_path()}")

    # 测试查找文件
    try:
        sample_data_path = get_sample_data_path()
        print(f"找到示例数据: {sample_data_path}")
    except FileNotFoundError as e:
        print(f"未找到示例数据: {e}")

    try:
        sample_dict_path = get_sample_dict_path()
        print(f"找到示例字典: {sample_dict_path}")
    except FileNotFoundError as e:
        print(f"未找到示例字典: {e}")

    # 列出可用的CSV文件
    csv_files = list_available_resources(".csv")
    print(f"可用的CSV文件: {csv_files}")
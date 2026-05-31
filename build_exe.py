#!/usr/bin/env python3
"""
决策树工具打包脚本
使用PyInstaller将Python项目打包为Windows可执行文件

用法:
    python build_exe.py
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import argparse


def check_pyinstaller():
    """检查PyInstaller是否已安装"""
    try:
        import PyInstaller
        print(f"PyInstaller版本: {PyInstaller.__version__}")
        return True
    except ImportError:
        print("错误: PyInstaller未安装，请运行: pip install pyinstaller")
        return False


def get_project_root() -> Path:
    """获取项目根目录"""
    return Path(__file__).parent


def create_build_command(project_root: Path, use_upx: bool = True) -> list:
    """
    创建PyInstaller命令

    Args:
        project_root: 项目根目录路径
        use_upx: 是否使用UPX压缩

    Returns:
        命令行参数列表
    """
    # 主程序入口
    main_script = project_root / "main.py"

    # EXE名称
    exe_name = "DecisionTreeTool"

    # 基本命令
    cmd = [
        "pyinstaller",
        "--name", exe_name,
        "--onefile",  # 单文件EXE
        "--windowed",  # 窗口应用（不显示控制台）
        "--clean",  # 清理临时文件
    ]

    # 添加隐藏导入（解决numpy、pandas等导入问题）
    hidden_imports = [
        "numpy",
        "pandas",
        "pandas._libs.tslibs.timedeltas",
        "pandas._libs.tslibs.np_datetime",
        "pandas._libs.tslibs.base",
        "scipy._lib.messagestream",  # pandas可能依赖
        "PyQt5",
        "PyQt5.QtCore",
        "PyQt5.QtGui",
        "PyQt5.QtWidgets",
        "PyQt5.sip",
    ]

    for imp in hidden_imports:
        cmd.extend(["--hidden-import", imp])

    # 收集PyQt5的所有资源文件
    cmd.append("--collect-all")
    cmd.append("PyQt5")

    # 添加数据文件（作为外部文件）
    data_files = [
        ("sample_dict.csv", "."),      # 复制到EXE同级目录
        ("decision_tree.png", "."),    # 复制到EXE同级目录
        # sample_data.csv太大，不包含在打包中，由用户自行提供
    ]

    for src, dest in data_files:
        src_path = project_root / src
        if src_path.exists():
            cmd.extend(["--add-data", f"{src_path}{os.pathsep}{dest}"])
        else:
            print(f"警告: 数据文件不存在，跳过: {src_path}")

    # 添加core和gui模块目录
    for module_dir in ["core", "gui"]:
        module_path = project_root / module_dir
        if module_path.exists():
            # 将模块目录作为数据添加，保持目录结构
            cmd.extend(["--add-data", f"{module_path}{os.pathsep}{module_dir}"])

    # UPX压缩（可选，可减小EXE大小）
    if use_upx:
        cmd.append("--upx-dir=.")
        # 注意：需要下载UPX并放置在当前目录或系统路径

    # 设置图标（可选）
    icon_path = project_root / "decision_tree.png"
    if icon_path.exists():
        cmd.extend(["--icon", str(icon_path)])

    # 设置工作目录为EXE所在目录
    cmd.append("--runtime-tmpdir=.")

    # 主脚本
    cmd.append(str(main_script))

    return cmd


def create_spec_file(project_root: Path) -> Path:
    """
    创建PyInstaller spec文件

    Returns:
        spec文件路径
    """
    spec_content = f"""# -*- mode: python ; coding: utf-8 -*-

import sys
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

# 项目根目录
project_root = r'{project_root}'

# 添加项目根目录到路径
sys.path.insert(0, project_root)

# 数据文件
datas = []

# 添加数据文件
data_files = [
    (os.path.join(project_root, 'sample_dict.csv'), '.'),
    (os.path.join(project_root, 'decision_tree.png'), '.'),
]

for src, dest in data_files:
    if os.path.exists(src):
        datas.append((src, dest))
    else:
        print(f"警告: 数据文件不存在: {{src}}")

# 添加模块目录
for module_dir in ['core', 'gui']:
    module_path = os.path.join(project_root, module_dir)
    if os.path.exists(module_path):
        datas.append((module_path, module_dir))

# PyQt5资源 - 使用兼容方式收集
try:
    # 尝试使用collect_all（PyInstaller 5.0+）
    from PyInstaller.utils.hooks import collect_all
    pyqt5_data = collect_all('PyQt5')
    datas += pyqt5_data[0]
    binaries = pyqt5_data[1]
    hiddenimports = pyqt5_data[2]
except ImportError:
    # 回退到手动收集
    from PyInstaller.utils.hooks import collect_data_files, collect_submodules
    datas += collect_data_files('PyQt5')
    hiddenimports += collect_submodules('PyQt5')
    # binaries需要单独处理
    import PyQt5
    pyqt5_dir = os.path.dirname(PyQt5.__file__)
    binaries = []
    # 添加Qt插件等二进制文件（简化版本）
    for root, dirs, files in os.walk(pyqt5_dir):
        for file in files:
            if file.endswith(('.so', '.dylib', '.dll')):
                full_path = os.path.join(root, file)
                binaries.append((full_path, 'PyQt5'))

# 添加其他隐藏导入
hiddenimports += [
    'numpy',
    'pandas',
    'pandas._libs.tslibs.timedeltas',
    'pandas._libs.tslibs.np_datetime',
    'pandas._libs.tslibs.base',
    'scipy._lib.messagestream',
]

a = Analysis(
    ['main.py'],
    pathex=[project_root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# 单文件EXE配置
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='DecisionTreeTool',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,  # 使用UPX压缩
    runtime_tmpdir=None,
    console=False,  # 窗口应用
    icon=os.path.join(project_root, 'decision_tree.png') if os.path.exists(os.path.join(project_root, 'decision_tree.png')) else None,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
"""

    spec_path = project_root / "DecisionTreeTool.spec"
    with open(spec_path, "w", encoding="utf-8") as f:
        f.write(spec_content)

    return spec_path


def build_with_spec(spec_path: Path) -> bool:
    """使用spec文件构建"""
    try:
        cmd = ["pyinstaller", "--clean", str(spec_path)]
        print(f"运行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("构建输出:", result.stdout)
        if result.stderr:
            print("构建错误:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"构建失败，退出码: {e.returncode}")
        print("标准输出:", e.stdout)
        print("标准错误:", e.stderr)
        return False
    except Exception as e:
        print(f"构建过程中发生错误: {e}")
        return False


def create_release_package(project_root: Path):
    """创建发布包"""
    dist_dir = project_root / "dist"
    release_dir = project_root / "release"

    # 创建release目录
    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(exist_ok=True)

    # EXE文件
    exe_src = dist_dir / "DecisionTreeTool.exe"
    if exe_src.exists():
        exe_dest = release_dir / "DecisionTreeTool.exe"
        shutil.copy2(exe_src, exe_dest)
        print(f"复制EXE文件: {exe_dest}")
    else:
        print(f"错误: EXE文件不存在: {exe_src}")
        return False

    # 数据文件 - 包含所有资源文件
    data_files = ["sample_dict.csv", "decision_tree.png", "sample_data.csv"]
    for data_file in data_files:
        src = project_root / data_file
        if src.exists():
            dest = release_dir / data_file
            # 对于大文件，显示进度
            if data_file == "sample_data.csv":
                print(f"复制大文件 {data_file} (约100MB)，请稍候...")
                import time
                start_time = time.time()
                shutil.copy2(src, dest)
                elapsed = time.time() - start_time
                print(f"  完成! 耗时 {elapsed:.1f} 秒")
            else:
                shutil.copy2(src, dest)
                print(f"复制数据文件: {dest}")
        else:
            print(f"警告: 数据文件不存在: {src}")
            if data_file == "sample_data.csv":
                print("  提示: 可以运行 python generate_sample_data.py 生成示例数据")

    # 创建使用说明
    readme_content = """# 决策树工具使用说明

## 文件说明
1. `DecisionTreeTool.exe` - 主程序
2. `sample_dict.csv` - 字段字典文件（示例）
3. `decision_tree.png` - 决策树示例图片
4. `sample_data.csv` - 示例数据文件（已包含，约100MB）

## 使用方法
1. 双击运行 `DecisionTreeTool.exe`
2. 在程序界面中加载数据文件（支持CSV和Parquet格式）
3. 加载字段字典文件（支持CSV和JSON格式）
4. 使用特征选择页面评估分割点
5. 在决策树可视化页面查看树结构

## 数据格式要求
- 数据文件必须包含以下列：
  - `flagtrte`：1表示训练样本，0表示OOT样本
  - `y`：目标变量，1=好样本，0=坏样本
- 字典文件格式：
  - CSV格式：需要`field`和`cn_name`两列
  - JSON格式：字段名到中文名的映射

## 注意事项
1. 程序需要Windows 7及以上操作系统
2. 运行大数据集时需要足够的内存
3. 首次运行可能需要几秒钟加载

## 故障排除
1. 如果程序无法启动，请确保系统已安装VC++运行库
2. 如果数据加载失败，请检查文件格式和路径
3. 如需技术支持，请联系开发者

---
生成时间: {date}
""".format(date=subprocess.getoutput("date"))

    readme_path = release_dir / "README.txt"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    print(f"创建使用说明: {readme_path}")

    # 创建ZIP压缩包（可选）
    import zipfile
    zip_path = project_root / "DecisionTreeTool_Release.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in release_dir.iterdir():
            zipf.write(file, file.name)

    print(f"创建ZIP压缩包: {zip_path}")

    return True


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="决策树工具打包脚本")
    parser.add_argument("--no-upx", action="store_true", help="不使用UPX压缩")
    parser.add_argument("--spec-only", action="store_true", help="仅生成spec文件，不构建")
    parser.add_argument("--package-only", action="store_true", help="仅创建发布包，不重新构建")
    args = parser.parse_args()

    project_root = get_project_root()
    print(f"项目根目录: {project_root}")

    # 检查PyInstaller
    if not check_pyinstaller():
        sys.exit(1)

    if args.package_only:
        # 仅创建发布包
        print("仅创建发布包...")
        create_release_package(project_root)
        return

    # 清理之前的构建文件
    print("清理之前的构建文件...")
    for dir_name in ["build", "dist", "__pycache__"]:
        dir_path = project_root / dir_name
        if dir_path.exists():
            shutil.rmtree(dir_path)
            print(f"删除目录: {dir_path}")

    # 清理模块缓存
    for pycache in project_root.glob("**/__pycache__"):
        if pycache.is_dir():
            shutil.rmtree(pycache)
            print(f"删除缓存目录: {pycache}")

    # 创建spec文件
    print("创建spec文件...")
    spec_path = create_spec_file(project_root)
    print(f"Spec文件: {spec_path}")

    if args.spec_only:
        print("仅生成spec文件，跳过构建")
        return

    # 使用spec文件构建
    print("开始构建EXE...")
    success = build_with_spec(spec_path)

    if success:
        print("构建成功!")

        # 创建发布包
        print("创建发布包...")
        create_release_package(project_root)

        # 显示最终信息
        exe_path = project_root / "dist" / "DecisionTreeTool.exe"
        release_dir = project_root / "release"

        print("\n" + "="*60)
        print("打包完成!")
        print("="*60)
        print(f"EXE文件: {exe_path}")
        print(f"发布包目录: {release_dir}")
        print(f"ZIP文件: {project_root / 'DecisionTreeTool_Release.zip'}")
        print("\n下一步:")
        print("1. 将release目录下的所有文件复制到目标电脑")
        print("2. 所有必需文件已包含在release目录中")
        print("3. 双击DecisionTreeTool.exe运行程序")
        print("="*60)
    else:
        print("构建失败，请检查错误信息")
        sys.exit(1)


if __name__ == "__main__":
    main()
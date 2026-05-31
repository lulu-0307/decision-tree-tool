# -*- mode: python ; coding: utf-8 -*-

import sys
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

# 项目根目录
project_root = r'/Users/lulu/Desktop/01.学习/05.cursor/01.决策树'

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
        print(f"警告: 数据文件不存在: {src}")

# 添加模块目录
for module_dir in ['core', 'gui']:
    module_path = os.path.join(project_root, module_dir)
    if os.path.exists(module_path):
        datas.append((module_path, module_dir))

# PyQt5资源
pyqt5_data = collect_all('PyQt5')
datas += pyqt5_data[0]
binaries = pyqt5_data[1]
hiddenimports = pyqt5_data[2]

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
    hooksconfig={},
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

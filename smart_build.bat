@echo off
REM 智能打包脚本 - 自动检测Python环境

echo ========================================
echo 决策树工具智能打包脚本
echo 自动检测Python环境
echo ========================================
echo.

echo [1/6] 检测Python环境...
echo.

set "PYTHON_FOUND=0"
set "CONDA_FOUND=0"

REM 检查python命令
where python >nul 2>&1
if not errorlevel 1 (
    echo ✓ 找到python命令
    set "PYTHON_FOUND=1"
    python --version
    python -c "import sys; print('Python路径:', sys.executable)"
) else (
    echo ✗ 未找到python命令
)

echo.
echo [2/6] 检查py命令...
where py >nul 2>&1
if not errorlevel 1 (
    echo ✓ 找到py命令
    py --list
) else (
    echo ✗ 未找到py命令
)

echo.
echo [3/6] 检查conda...
where conda >nul 2>&1
if not errorlevel 1 (
    echo ✓ 找到conda命令
    set "CONDA_FOUND=1"
    conda --version
    echo.
    echo 可用conda环境:
    conda info --envs
) else (
    echo ✗ 未找到conda命令
)

echo.
echo [4/6] 检查虚拟环境...
if exist "venv\Scripts\activate.bat" (
    echo ✓ 找到项目虚拟环境 (venv)
) else (
    echo ✗ 未找到项目虚拟环境
)

if exist "venv_pack\Scripts\activate.bat" (
    echo ✓ 找到打包虚拟环境 (venv_pack)
) else (
    echo ✗ 未找到打包虚拟环境
)

echo.
echo [5/6] 选择Python环境...
echo.
echo 请选择Python环境:
echo 1. 使用当前python命令（如果可用）
echo 2. 使用py命令
echo 3. 使用conda base环境
echo 4. 创建/使用venv_pack虚拟环境（推荐）
echo 5. 手动指定Python路径
echo.
set /p CHOICE="请输入选择 (1-5): "

echo.
echo [6/6] 执行打包...
echo.

if "%CHOICE%"=="1" (
    if "%PYTHON_FOUND%"=="1" (
        echo 使用: python build_exe.py
        python build_exe.py
    ) else (
        echo 错误: python命令不可用
        pause
        exit /b 1
    )
) else if "%CHOICE%"=="2" (
    echo 使用: py build_exe.py
    py build_exe.py
) else if "%CHOICE%"=="3" (
    if "%CONDA_FOUND%"=="1" (
        echo 激活conda base环境...
        call conda activate base
        echo 使用: python build_exe.py
        python build_exe.py
    ) else (
        echo 错误: conda命令不可用
        pause
        exit /b 1
    )
) else if "%CHOICE%"=="4" (
    echo 设置打包虚拟环境...
    if not exist "venv_pack" (
        echo 创建虚拟环境 venv_pack...
        python -m venv venv_pack
    )
    echo 激活虚拟环境...
    call venv_pack\Scripts\activate
    echo 升级pip...
    python -m pip install --upgrade pip
    echo 安装依赖...
    pip install numpy pandas PyQt5 pyinstaller
    echo 开始打包...
    python build_exe.py
) else if "%CHOICE%"=="5" (
    set /p PYTHON_PATH="请输入Python解释器完整路径 (如 C:\Python39\python.exe): "
    echo 使用: "%PYTHON_PATH%" build_exe.py
    "%PYTHON_PATH%" build_exe.py
) else (
    echo 错误: 无效选择
    pause
    exit /b 1
)

echo.
if errorlevel 1 (
    echo ========================================
    echo 打包失败! 退出码: %errorlevel%
    echo ========================================
) else (
    echo ========================================
    echo 打包成功!
    echo ========================================
    echo.
    echo 生成的文件:
    echo   - dist\DecisionTreeTool.exe
    echo   - release\ 目录
)

pause
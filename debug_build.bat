@echo off
REM 调试版打包脚本 - 显示详细错误信息

echo ========================================
echo 决策树工具打包调试脚本
echo ========================================
echo 时间: %date% %time%
echo 当前目录: %cd%
echo.

echo 步骤1: 检查Python...
python --version
if errorlevel 1 (
    echo 错误: Python未安装或不在PATH
    pause
    exit /b 1
)

echo.
echo 步骤2: 检查pip...
pip --version
if errorlevel 1 (
    echo 警告: pip检查失败
)

echo.
echo 步骤3: 安装依赖...
pip install -r requirements.txt
if errorlevel 1 (
    echo 警告: 依赖安装可能失败，尝试继续...
)

echo.
echo 步骤4: 检查必要文件...
if not exist "main.py" (
    echo 错误: 找不到main.py
    pause
    exit /b 1
)

if not exist "core\resource_loader.py" (
    echo 错误: 找不到resource_loader.py
    pause
    exit /b 1
)

echo.
echo 步骤5: 运行打包脚本...
echo 开始执行 python build_exe.py ...
echo.

python build_exe.py
if errorlevel 1 (
    echo.
    echo ========================================
    echo 打包失败! 退出码: %errorlevel%
    echo ========================================
    pause
    exit /b %errorlevel%
)

echo.
echo ========================================
echo 打包成功!
echo ========================================
echo.
echo 生成的文件在:
echo   - dist\DecisionTreeTool.exe
echo   - release\ 目录
echo.
pause
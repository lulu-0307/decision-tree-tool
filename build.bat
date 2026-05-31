@echo off
REM 决策树工具打包脚本（Windows版）
REM 用法: build.bat [options]

echo ========================================
echo 决策树工具 Windows 打包脚本
echo ========================================

REM 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请先安装Python 3.7+
    pause
    exit /b 1
)

REM 检查依赖
echo 检查依赖包...
pip install -r requirements.txt

if errorlevel 1 (
    echo 错误: 依赖安装失败
    pause
    exit /b 1
)

REM 生成示例数据（如果不存在）
if not exist "sample_data.csv" (
    echo 示例数据文件不存在，正在生成...
    python generate_sample_data.py

    if errorlevel 1 (
        echo 警告: 示例数据生成失败，继续打包...
    ) else (
        echo 示例数据生成完成
    )
)

REM 运行打包脚本
echo 开始打包...
python build_exe.py %*

if errorlevel 1 (
    echo 错误: 打包失败
    pause
    exit /b 1
)

echo.
echo ========================================
echo 打包完成!
echo ========================================
echo.
echo 生成的文件:
echo   - dist\DecisionTreeTool.exe     (主程序)
echo   - release\                     (发布包目录)
echo   - DecisionTreeTool_Release.zip (压缩包)
echo.
echo 下一步:
echo   1. 将 release 目录下的所有文件复制到目标电脑
echo   2. 双击 DecisionTreeTool.exe 运行程序
echo.
pause
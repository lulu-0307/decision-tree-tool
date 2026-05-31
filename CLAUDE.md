# CLAUDE.md

本文档为 Claude Code (claude.ai/code) 在此代码库中工作提供指导。

## 项目概述

这是一个用于信用风险评估的手动决策树工具，具有 PyQt5 GUI。该工具允许使用 KS 和 Gini 指标交互式构建决策树以评估分割效果。界面为中文，但代码库主要为英文，包含中文注释和字符串。

需要 Python 3.7+（使用 dataclasses、f-strings、类型提示）。

## 常用开发任务

### 环境设置
```bash
# 安装依赖包 (numpy, pandas, PyQt5)
pip install -r requirements.txt
```

### 生成示例数据
```bash
# 生成包含 15 万样本的示例信用风险数据集
python generate_sample_data.py
```
这将在项目根目录创建 `sample_data.csv` 和 `sample_dict.csv`。

### 运行 GUI 应用程序
```bash
python main.py
```
GUI 包含三个页面：
1. **数据加载页面** – 加载数据文件 (CSV/Parquet) 和字段字典文件 (JSON/CSV)
2. **字段选择页面** – 使用 KS/Gini 指标评估分割并手动选择分割点
3. **决策树可视化页面** – 查看和导航决策树

### 应用训练好的树
```bash
# decision_tree_index.py 包含硬编码的决策树函数
# 使用 `apply_decision_tree(x)`，其中 x 是包含特征值的类字典对象
python -c "from decision_tree_index import apply_decision_tree; print(apply_decision_tree({'feat_30': 2.0, 'utilization': 0.5, 'work_years': 10}))"
```

### sklearn自动决策树训练
在字段选择页点击"自动训练决策树"按钮，配置以下参数：
- **分裂标准**：gini（基尼系数）或 entropy（信息熵）
- **最大深度**：限制树深度（留空表示无限制）
- **最小分裂样本数**：节点继续分裂所需的最小样本数
- **最小叶子样本数**：叶子节点所需的最小样本数
- **最大特征数**：每次分裂考虑的最大特征数（留空表示所有特征）
- **随机种子**：确保可重复性（留空表示随机）
- **缺失值处理**：中位数填充、均值填充、删除行或常数填充

训练完成后自动跳转到树可视化页，可继续手动调整或剪枝。

## 架构

### 核心模块 (`core/`)
- **data_manager.py** – 加载数据和字典，管理训练/OOT 掩码
  - 期望包含 `flagtrte` 列 (1=训练, 0=OOT) 和 `y` 列 (1=好样本, 0=坏样本)
  - 字典将字段名映射到中文描述
- **split_finder.py** – 使用 KS 和 Gini 指标评估分割质量
  - `SplitFinder` 类计算特征的最佳阈值
  - 支持对大型数据集进行下采样以提高性能
- **tree.py** – 定义 `TreeNode` 数据类和比率计算
  - 树节点跟踪样本掩码、分割条件和好/坏比率
- **sklearn_adapter.py** – sklearn决策树集成和空值预处理
  - 提供多种缺失值处理策略
  - 训练sklearn决策树并转换为自定义树结构
  - 支持参数配置和训练报告

### GUI (`gui/main_window.py`)
- **AppState** – 跟踪当前树、节点和数据管理器
- **MainWindow** – 三层堆叠窗口部件：
  1. 加载数据和字典
  2. 选择特征和阈值，支持实时预览和sklearn自动训练
  3. 可视化树结构，支持导航和节点详细信息，提供剪枝功能
- 使用 PyQt5 部件和自定义图形进行树可视化

### 支持文件
- **main.py** – 入口点，启动 GUI
- **generate_sample_data.py** – 创建合成信用风险数据
- **decision_tree_index.py** – 应用硬编码树的示例
- **requirements.txt** – Python 依赖项（包括 scikit-learn 用于自动决策树训练）

## 数据格式要求

- **数据文件** (CSV/Parquet)：必须包含列：
  - `flagtrte`：1 表示训练样本，0 表示 OOT（时间外）样本
  - `y`：目标变量，其中 1 = 好样本，0 = 坏样本
  - 额外的特征列（数值型）
- **字典文件** (JSON/CSV)：将字段名映射到中文名
  - CSV 格式需要 `field` 和 `cn_name` 两列
  - JSON 格式直接映射 字段→中文名

## 关键实现细节

- 分割仅对训练样本进行评估 (`flagtrte == 1`)
- KS (Kolmogorov–Smirnov) 指标衡量好/坏分布之间的分离度
- Gini 不纯度衡量节点纯度（越低越好）
- 树构建过程是手动的——用户根据指标选择分割点
- 样本掩码是与完整数据集对齐的布尔数组
- 中文字段名通过字典映射在 GUI 中显示
- 提供剪枝功能：选中内部节点可删除其所有后代节点，使其变为叶子节点

## 开发注意事项

- GUI 文件较大（约 5.3 万行）——修改时关注特定部分
- 核心算法针对大型数据集进行了性能优化（下采样、向量化操作）
- GUI 中的错误消息为中文，但异常为英文
- 项目广泛使用类型提示和数据类
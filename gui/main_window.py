from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any

import numpy as np
from PyQt5.QtCore import Qt, QPointF, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
    QMessageBox,
    QHeaderView,
    QRadioButton,
    QButtonGroup,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsSimpleTextItem,
    QFileDialog,
    QCheckBox,
    QGroupBox,
    QScrollArea,
    QTextEdit,
    QTableWidget,
    QHeaderView,
    QSpinBox,
    QComboBox,
    QGridLayout,
)

from core.data_manager import DataManager
from core.split_finder import SplitFinder, SplitResult
from core.tree import TreeNode, compute_good_bad_ratio
from core.sklearn_adapter import SklearnTreeAdapter, SklearnTreeParams, MissingValueStrategy


@dataclass
class AppState:
    data_manager: DataManager
    root_node: Optional[TreeNode] = None
    current_node: Optional[TreeNode] = None
    next_node_id: int = 0
    tree_source: str = "manual"  # "manual" 或 "sklearn"

    def new_node_id(self) -> int:
        nid = self.next_node_id
        self.next_node_id += 1
        return nid


class SklearnParamsDialog(QDialog):
    """sklearn决策树参数配置对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("sklearn决策树参数配置")
        self.setModal(True)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # 表单布局
        form_layout = QFormLayout()

        # 分裂标准
        self.criterion_combo = QComboBox()
        self.criterion_combo.addItems(["gini", "entropy"])
        self.criterion_combo.setCurrentText("gini")
        form_layout.addRow("分裂标准:", self.criterion_combo)

        # 最大深度（可选）
        self.max_depth_edit = QLineEdit()
        self.max_depth_edit.setPlaceholderText("无限制（留空）")
        form_layout.addRow("最大深度:", self.max_depth_edit)

        # 最小分裂样本数
        self.min_samples_split_spin = QSpinBox()
        self.min_samples_split_spin.setMinimum(2)
        self.min_samples_split_spin.setMaximum(10000)
        self.min_samples_split_spin.setValue(2)
        form_layout.addRow("最小分裂样本数:", self.min_samples_split_spin)

        # 最小叶子样本数
        self.min_samples_leaf_spin = QSpinBox()
        self.min_samples_leaf_spin.setMinimum(1)
        self.min_samples_leaf_spin.setMaximum(5000)
        self.min_samples_leaf_spin.setValue(1)
        form_layout.addRow("最小叶子样本数:", self.min_samples_leaf_spin)

        # 最大特征数（可选）
        self.max_features_edit = QLineEdit()
        self.max_features_edit.setPlaceholderText("所有特征（留空）")
        form_layout.addRow("最大特征数:", self.max_features_edit)

        # 随机种子（可选）
        self.random_state_edit = QLineEdit()
        self.random_state_edit.setPlaceholderText("随机（留空）")
        form_layout.addRow("随机种子:", self.random_state_edit)

        # 缺失值处理策略
        self.missing_strategy_combo = QComboBox()
        self.missing_strategy_combo.addItems([
            "中位数填充",
            "均值填充",
            "删除包含缺失值的行",
            "用常数-999填充"
        ])
        form_layout.addRow("缺失值处理:", self.missing_strategy_combo)

        layout.addLayout(form_layout)

        # 按钮
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def get_params(self) -> SklearnTreeParams:
        """从对话框获取参数"""
        # 解析最大深度
        max_depth_text = self.max_depth_edit.text().strip()
        max_depth = int(max_depth_text) if max_depth_text else None

        # 解析最大特征数
        max_features_text = self.max_features_edit.text().strip()
        max_features = int(max_features_text) if max_features_text else None

        # 解析随机种子
        random_state_text = self.random_state_edit.text().strip()
        random_state = int(random_state_text) if random_state_text else None

        # 映射缺失值处理策略
        strategy_map = {
            "中位数填充": MissingValueStrategy.MEDIAN_FILL,
            "均值填充": MissingValueStrategy.MEAN_FILL,
            "删除包含缺失值的行": MissingValueStrategy.DROP_ROWS,
            "用常数-999填充": MissingValueStrategy.CONSTANT_FILL
        }
        strategy = strategy_map[self.missing_strategy_combo.currentText()]

        return SklearnTreeParams(
            criterion=self.criterion_combo.currentText(),
            max_depth=max_depth,
            min_samples_split=self.min_samples_split_spin.value(),
            min_samples_leaf=self.min_samples_leaf_spin.value(),
            max_features=max_features,
            random_state=random_state,
            missing_value_strategy=strategy
        )


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("手动决策树划分工具")
        self.resize(1000, 700)

        self.state = AppState(data_manager=DataManager())
        self.split_finder: Optional[SplitFinder] = None

        # 预览相关状态
        self._preview_data: Optional[Dict] = None  # 存储预览计算结果
        self._preview_timer = QTimer()  # 防抖计时器
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._on_preview_timeout)

        # 指标显示样式表
        self.metrics_stylesheet = """
QGroupBox#metrics_group {
    font-weight: bold;
    font-size: 14px;
    border: 2px solid #4CAF50;
    border-radius: 8px;
    margin-top: 6px;
    margin-bottom: 6px;
    padding-top: 12px;
    background-color: #f8f9fa;
}

QLabel#metric_title {
    font-size: 12px;
    color: #666;
    font-weight: normal;
}

QLabel#metric_value {
    font-size: 16px;
    font-weight: bold;
    min-height: 24px;
}

QLabel#metric_value_good {
    color: #4CAF50;
    border: 1px solid #C8E6C9;
    border-radius: 4px;
    padding: 2px 6px;
    background-color: #E8F5E9;
}

QLabel#metric_value_warning {
    color: #FF9800;
    border: 1px solid #FFE0B2;
    border-radius: 4px;
    padding: 2px 6px;
    background-color: #FFF3E0;
}

QLabel#metric_value_bad {
    color: #F44336;
    border: 1px solid #FFCDD2;
    border-radius: 4px;
    padding: 2px 6px;
    background-color: #FFEBEE;
}

QLabel#metric_trend_up {
    color: #4CAF50;
    font-weight: bold;
}

QLabel#metric_trend_down {
    color: #F44336;
    font-weight: bold;
}
"""

        # 树页面简化指标样式表
        self.tree_metrics_stylesheet = """
QGroupBox#tree_metrics_group {
    font-weight: bold;
    font-size: 13px;
    border: 1px solid #2196F3;
    border-radius: 6px;
    margin-top: 4px;
    margin-bottom: 4px;
    padding-top: 8px;
    background-color: #E3F2FD;
}

QLabel#tree_metric_label {
    font-size: 13px;
    font-weight: bold;
    padding: 2px 8px;
    border-radius: 4px;
    background-color: #ffffff;
    border: 1px solid #BBDEFB;
    min-width: 100px;
    text-align: center;
}
"""

        self._init_ui()

    # ---------------- UI 初始化 ----------------
    def _init_ui(self) -> None:
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.page_load = self._build_page_load()
        self.page_split = self._build_page_split()
        self.page_tree = self._build_page_tree()

        self.stack.addWidget(self.page_load)
        self.stack.addWidget(self.page_split)
        self.stack.addWidget(self.page_tree)

        self.stack.setCurrentWidget(self.page_load)

    # -------- 页面一：加载数据 --------
    def _build_page_load(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        # 顶部导航栏：三页面自由跳转
        nav_layout = QHBoxLayout()
        btn_nav_load = QPushButton("数据加载页")
        btn_nav_split = QPushButton("字段选择页")
        btn_nav_tree = QPushButton("决策树可视化页")
        btn_nav_load.clicked.connect(self.goto_load_page)
        btn_nav_split.clicked.connect(self.goto_split_page)
        btn_nav_tree.clicked.connect(self.goto_tree_page)
        nav_layout.addWidget(btn_nav_load)
        nav_layout.addWidget(btn_nav_split)
        nav_layout.addWidget(btn_nav_tree)
        layout.addLayout(nav_layout)

        self.data_path_edit = QLineEdit()
        btn_browse_data = QPushButton("选择数据文件")
        btn_browse_data.clicked.connect(self.on_browse_data)

        self.dict_path_edit = QLineEdit()
        btn_browse_dict = QPushButton("选择字段字典文件")
        btn_browse_dict.clicked.connect(self.on_browse_dict)

        hl1 = QHBoxLayout()
        hl1.addWidget(QLabel("数据文件路径："))
        hl1.addWidget(self.data_path_edit)
        hl1.addWidget(btn_browse_data)

        hl2 = QHBoxLayout()
        hl2.addWidget(QLabel("字段字典路径："))
        hl2.addWidget(self.dict_path_edit)
        hl2.addWidget(btn_browse_dict)

        self.load_status_label = QLabel("请先加载数据和字典。")

        self.btn_to_split = QPushButton("进入字段选择页面")
        self.btn_to_split.setEnabled(False)
        self.btn_to_split.clicked.connect(self.on_go_to_split_page)

        layout.addLayout(hl1)
        layout.addLayout(hl2)
        layout.addWidget(self.load_status_label)
        layout.addWidget(self.btn_to_split)
        layout.addStretch()

        return page

    def on_browse_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择数据文件", "", "Data Files (*.csv *.parquet *.pq);;All Files (*)"
        )
        if not path:
            return
        self.data_path_edit.setText(path)
        try:
            self.state.data_manager.load_data(path)
            self._update_load_status()
        except Exception as e:
            QMessageBox.critical(self, "加载数据失败", str(e))

    def on_browse_dict(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择字段字典文件", "", "Dict Files (*.json *.csv);;All Files (*)"
        )
        if not path:
            return
        self.dict_path_edit.setText(path)
        try:
            self.state.data_manager.load_dict(path)
            self._update_load_status()
        except Exception as e:
            QMessageBox.critical(self, "加载字典失败", str(e))

    def _update_load_status(self) -> None:
        dm = self.state.data_manager
        if dm.df is None:
            self.load_status_label.setText("数据尚未加载。")
            self.btn_to_split.setEnabled(False)
            return

        text = f"数据行数：{len(dm.df)}, 字段数：{len(dm.df.columns)}"
        if dm.dict_map:
            text += f"，已加载字典字段数：{len(dm.dict_map)}"

        self.load_status_label.setText(text)
        self.btn_to_split.setEnabled(dm.is_ready)

    def on_go_to_split_page(self) -> None:
        dm = self.state.data_manager
        if not dm.is_ready:
            QMessageBox.warning(self, "提示", "请先加载数据和字典。")
            return

        # 初始化根节点（好/坏占比在训练集上，但长度与原始数据对齐）
        if self.state.root_node is None:
            mask = dm.train_mask
            y_full = dm.get_target_series()
            good_ratio, bad_ratio = compute_good_bad_ratio(y_full, mask)
            root = TreeNode(
                node_id=self.state.new_node_id(),
                depth=0,
                sample_mask=mask,
                condition="",
                parent_id=None,
                good_ratio=good_ratio,
                bad_ratio=bad_ratio,
            )
            self.state.root_node = root
            self.state.current_node = root

        self.split_finder = SplitFinder(dm)
        self.refresh_split_page()
        self.stack.setCurrentWidget(self.page_split)

    # -------- 页面二：字段选择与切分点推荐 --------
    def _build_page_split(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        # 顶部导航栏
        nav_layout = QHBoxLayout()
        btn_nav_load = QPushButton("数据加载页")
        btn_nav_split = QPushButton("字段选择页")
        btn_nav_tree = QPushButton("决策树可视化页")
        btn_nav_load.clicked.connect(self.goto_load_page)
        btn_nav_split.clicked.connect(self.goto_split_page)
        btn_nav_tree.clicked.connect(self.goto_tree_page)
        nav_layout.addWidget(btn_nav_load)
        nav_layout.addWidget(btn_nav_split)
        nav_layout.addWidget(btn_nav_tree)
        layout.addLayout(nav_layout)

        self.current_node_label = QLabel("当前节点：-")

        # 决策树性能指标面板
        self.metrics_group = QGroupBox("决策树性能指标")
        self.metrics_group.setObjectName("metrics_group")
        self.metrics_group.setCheckable(True)  # 可折叠
        self.metrics_group.setChecked(True)    # 默认展开
        self.metrics_group.setStyleSheet(self.metrics_stylesheet)

        metrics_layout = QGridLayout()

        # 第一行：AUC指标
        self.label_auc_tr_title = QLabel("训练集 AUC:")
        self.label_auc_tr_title.setObjectName("metric_title")
        self.label_auc_tr_value = QLabel("-")
        self.label_auc_tr_value.setObjectName("metric_value")

        self.label_auc_oot_title = QLabel("OOT AUC:")
        self.label_auc_oot_title.setObjectName("metric_title")
        self.label_auc_oot_value = QLabel("-")
        self.label_auc_oot_value.setObjectName("metric_value")

        # 第二行：KS指标
        self.label_ks_tr_title = QLabel("训练集 KS:")
        self.label_ks_tr_title.setObjectName("metric_title")
        self.label_ks_tr_value = QLabel("-")
        self.label_ks_tr_value.setObjectName("metric_value")

        self.label_ks_oot_title = QLabel("OOT KS:")
        self.label_ks_oot_title.setObjectName("metric_title")
        self.label_ks_oot_value = QLabel("-")
        self.label_ks_oot_value.setObjectName("metric_value")

        # 第三行：样本统计
        self.label_samples_tr_title = QLabel("训练样本:")
        self.label_samples_tr_title.setObjectName("metric_title")
        self.label_samples_tr_value = QLabel("-")
        self.label_samples_tr_value.setObjectName("metric_value")

        self.label_samples_oot_title = QLabel("OOT样本:")
        self.label_samples_oot_title.setObjectName("metric_title")
        self.label_samples_oot_value = QLabel("-")
        self.label_samples_oot_value.setObjectName("metric_value")

        # 第四行：树结构
        self.label_tree_depth_title = QLabel("树深度:")
        self.label_tree_depth_title.setObjectName("metric_title")
        self.label_tree_depth_value = QLabel("-")
        self.label_tree_depth_value.setObjectName("metric_value")

        self.label_leaf_count_title = QLabel("叶子节点:")
        self.label_leaf_count_title.setObjectName("metric_title")
        self.label_leaf_count_value = QLabel("-")
        self.label_leaf_count_value.setObjectName("metric_value")

        # 添加到网格布局 (2列，多行)
        metrics_layout.addWidget(self.label_auc_tr_title, 0, 0)
        metrics_layout.addWidget(self.label_auc_tr_value, 0, 1)
        metrics_layout.addWidget(self.label_auc_oot_title, 0, 2)
        metrics_layout.addWidget(self.label_auc_oot_value, 0, 3)

        metrics_layout.addWidget(self.label_ks_tr_title, 1, 0)
        metrics_layout.addWidget(self.label_ks_tr_value, 1, 1)
        metrics_layout.addWidget(self.label_ks_oot_title, 1, 2)
        metrics_layout.addWidget(self.label_ks_oot_value, 1, 3)

        metrics_layout.addWidget(self.label_samples_tr_title, 2, 0)
        metrics_layout.addWidget(self.label_samples_tr_value, 2, 1)
        metrics_layout.addWidget(self.label_samples_oot_title, 2, 2)
        metrics_layout.addWidget(self.label_samples_oot_value, 2, 3)

        metrics_layout.addWidget(self.label_tree_depth_title, 3, 0)
        metrics_layout.addWidget(self.label_tree_depth_value, 3, 1)
        metrics_layout.addWidget(self.label_leaf_count_title, 3, 2)
        metrics_layout.addWidget(self.label_leaf_count_value, 3, 3)

        # 添加弹性空间
        metrics_layout.setColumnStretch(4, 1)

        self.metrics_group.setLayout(metrics_layout)

        # 保留原有的tree_metrics_label用于向后兼容（但不再使用）
        self.tree_metrics_label = QLabel("当前树整体指标：-")

        self.table_features = QTableWidget()
        self.table_features.setColumnCount(7)
        self.table_features.setHorizontalHeaderLabels(
            [
                "字段英文名",
                "字段中文名",
                "KS",
                "KS最优阈值",
                "Gini",
                "Gini最优阈值",
                "是否选择",
            ]
        )
        self.table_features.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self.table_features.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_features.setEditTriggers(QTableWidget.NoEditTriggers)

        # 阈值选择区域
        self.threshold_display = QLineEdit()
        self.threshold_display.setPlaceholderText("自动填入推荐阈值（多箱时用逗号分隔，如：0.3, 0.6, 0.9）")

        self.radio_group = QButtonGroup()
        self.radio_ks = QRadioButton("使用 KS 最优阈值")
        self.radio_gini = QRadioButton("使用 Gini 最优阈值")
        self.radio_ks.setChecked(True)
        self.radio_group.addButton(self.radio_ks)
        self.radio_group.addButton(self.radio_gini)

        # 分裂模式选择
        self.radio_split_mode = QButtonGroup()
        self.radio_binary = QRadioButton("二分分裂")
        self.radio_multiway = QRadioButton("多箱分裂")
        self.radio_binary.setChecked(True)
        self.radio_split_mode.addButton(self.radio_binary)
        self.radio_split_mode.addButton(self.radio_multiway)

        # 预览控制
        self.btn_preview = QPushButton("预览分布")
        self.btn_clear_preview = QPushButton("清除预览")
        self.check_show_distribution = QCheckBox("显示分布详情")
        self.check_show_metrics = QCheckBox("显示KS/Gini指标")
        self.check_show_distribution.setChecked(True)
        self.check_show_metrics.setChecked(True)

        # 预览面板
        self.preview_group = QGroupBox("分割效果预览")
        self.preview_group.setCheckable(True)
        self.preview_group.setChecked(True)
        preview_layout = QVBoxLayout()

        # 预览内容区域
        self.preview_text = QTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setMaximumHeight(300)
        self.preview_text.setPlaceholderText("点击'预览分布'查看分割效果...")
        preview_layout.addWidget(self.preview_text)

        self.preview_group.setLayout(preview_layout)

        self.btn_apply_split = QPushButton("应用分裂并查看树")
        self.btn_apply_split.clicked.connect(self.on_apply_split)

        self.btn_auto_train = QPushButton("自动训练决策树")
        self.btn_auto_train.clicked.connect(self.on_auto_train_clicked)

        self.table_features.cellClicked.connect(self.on_feature_row_clicked)

        # 连接预览按钮事件
        self.btn_preview.clicked.connect(self.on_preview_split)
        self.btn_clear_preview.clicked.connect(self.on_clear_preview)
        self.check_show_distribution.stateChanged.connect(self.update_preview_display)
        self.check_show_metrics.stateChanged.connect(self.update_preview_display)
        self.preview_group.toggled.connect(self.on_preview_group_toggled)
        self.threshold_display.textChanged.connect(self.on_threshold_changed)
        self.radio_split_mode.buttonClicked.connect(self.on_split_mode_changed)

        # 第一行：分裂模式
        hl_mode = QHBoxLayout()
        hl_mode.addWidget(QLabel("分裂模式："))
        hl_mode.addWidget(self.radio_binary)
        hl_mode.addWidget(self.radio_multiway)
        hl_mode.addStretch()

        # 第二行：阈值选择
        hl_thr = QHBoxLayout()
        hl_thr.addWidget(self.radio_ks)
        hl_thr.addWidget(self.radio_gini)
        hl_thr.addWidget(QLabel("阈值："))
        hl_thr.addWidget(self.threshold_display)

        # 第三行：预览控制
        hl_preview_ctrl = QHBoxLayout()
        hl_preview_ctrl.addWidget(self.btn_preview)
        hl_preview_ctrl.addWidget(self.btn_clear_preview)
        hl_preview_ctrl.addWidget(self.check_show_distribution)
        hl_preview_ctrl.addWidget(self.check_show_metrics)
        hl_preview_ctrl.addStretch()

        layout.addWidget(self.current_node_label)
        layout.addWidget(self.metrics_group)
        layout.addWidget(self.table_features)
        layout.addLayout(hl_mode)
        layout.addLayout(hl_thr)
        layout.addLayout(hl_preview_ctrl)
        layout.addWidget(self.preview_group)
        # 按钮行：手动分裂和自动训练
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_apply_split)
        button_layout.addWidget(self.btn_auto_train)
        button_layout.addStretch()
        layout.addLayout(button_layout)

        return page

    def refresh_split_page(self) -> None:
        node = self.state.current_node
        dm = self.state.data_manager
        if node is None or dm.df is None or self.split_finder is None:
            return

        desc = node.describe()
        self.current_node_label.setText(
            f"当前节点：ID={node.node_id}, 深度={node.depth}, {desc}；好占比={node.good_ratio:.3f}, 坏占比={node.bad_ratio:.3f}"
        )
        self._update_performance_metrics()

        features = dm.feature_list()
        results = self.split_finder.evaluate_features(features, node.sample_mask)

        self._split_results = results  # 缓存以便点击行时使用

        self.table_features.setRowCount(len(results))
        for row, r in enumerate(results):
            self.table_features.setItem(row, 0, QTableWidgetItem(r.feature))
            self.table_features.setItem(row, 1, QTableWidgetItem(r.feature_cn))
            self.table_features.setItem(row, 2, QTableWidgetItem(f"{r.ks_value:.4f}"))
            self.table_features.setItem(
                row, 3, QTableWidgetItem(f"{r.best_threshold_ks:.6g}")
            )
            self.table_features.setItem(
                row, 4, QTableWidgetItem(f"{r.gini_value:.4f}")
            )
            self.table_features.setItem(
                row, 5, QTableWidgetItem(f"{r.best_threshold_gini:.6g}")
            )

            # 是否选择列：用勾选框风格的 item 占位（这里先不真正用 bool 模型，简化为默认选第一行）
            item_select = QTableWidgetItem("√" if row == 0 else "")
            item_select.setTextAlignment(Qt.AlignCenter)
            self.table_features.setItem(row, 6, item_select)

        if results:
            # 根据分裂模式决定是否自动填充阈值
            if self.radio_binary.isChecked():
                # 二分模式：填充第一个最优KS阈值
                self.threshold_display.setText(f"{results[0].best_threshold_ks:.6g}")
            else:
                # 多箱模式：清空阈值输入，让用户手动输入多个阈值
                self.threshold_display.clear()

        # 清除预览数据
        self.on_clear_preview()

    def _get_selected_feature_and_threshold(self) -> Optional[tuple[str, float]]:
        row = self.table_features.currentRow()
        if row < 0 or row >= len(getattr(self, "_split_results", [])):
            return None

        r: SplitResult = self._split_results[row]
        if self.radio_ks.isChecked():
            thr = r.best_threshold_ks
        else:
            thr = r.best_threshold_gini

        # 如果手工修改了阈值，以文本框为准
        text = self.threshold_display.text().strip()
        if text:
            try:
                thr = float(text)
            except ValueError:
                pass

        return r.feature, float(thr)

    def on_feature_row_clicked(self, row: int, column: int) -> None:
        if row < 0 or row >= len(getattr(self, "_split_results", [])):
            return
        r: SplitResult = self._split_results[row]
        if self.radio_ks.isChecked():
            val = r.best_threshold_ks
        else:
            val = r.best_threshold_gini

        # 根据分裂模式决定是否自动填充
        if self.radio_binary.isChecked():
            self.threshold_display.setText(f"{val:.6g}")
        else:
            # 多箱模式：填充单个阈值，用户可以修改为多个
            self.threshold_display.setText(f"{val:.6g}")
            # 提示用户可以添加多个阈值
            self.preview_text.setPlainText(f"已填充阈值 {val:.6g}\n如需多箱分裂，请用逗号分隔输入多个阈值，如：0.3, 0.6, 0.9")

    # -------- 预览功能相关方法 --------
    def parse_thresholds(self, text: str) -> List[float]:
        """解析阈值输入，支持单个阈值或多个逗号分隔的阈值"""
        text = text.strip()
        if not text:
            return []

        try:
            # 尝试按逗号分割
            parts = [p.strip() for p in text.split(",") if p.strip()]
            thresholds = [float(p) for p in parts]
            # 排序并去重
            thresholds = sorted(set(thresholds))
            return thresholds
        except ValueError:
            # 如果无法解析为多个阈值，尝试作为单个阈值
            try:
                return [float(text)]
            except ValueError:
                return []

    def get_selected_feature(self) -> Optional[str]:
        """获取当前选中的特征"""
        row = self.table_features.currentRow()
        if row < 0 or row >= len(getattr(self, "_split_results", [])):
            return None
        r: SplitResult = self._split_results[row]
        return r.feature

    def on_preview_split(self) -> None:
        """预览分割效果"""
        # 获取选中的特征
        feature = self.get_selected_feature()
        if not feature:
            QMessageBox.warning(self, "提示", "请先在表格中选择一个字段。")
            return

        # 解析阈值
        threshold_text = self.threshold_display.text().strip()
        thresholds = self.parse_thresholds(threshold_text)

        if not thresholds:
            QMessageBox.warning(self, "提示", "请输入有效的阈值。")
            return

        # 检查多箱分裂的阈值数量限制
        if self.radio_multiway.isChecked() and len(thresholds) > 5:
            QMessageBox.warning(self, "提示", "多箱分裂最多支持5个阈值（6个箱）。")
            return

        # 获取当前节点
        node = self.state.current_node
        if node is None or self.split_finder is None:
            return

        try:
            # 根据分裂模式计算预览数据
            if self.radio_binary.isChecked():
                # 二分分裂：使用第一个阈值
                threshold = thresholds[0]
                metrics = self.split_finder.calculate_metrics_for_threshold(
                    feature, threshold, node.sample_mask
                )

                # 获取最优值对比（从缓存的分裂结果中）
                row = self.table_features.currentRow()
                if row >= 0 and row < len(getattr(self, "_split_results", [])):
                    r: SplitResult = self._split_results[row]
                    best_ks = r.ks_value
                    best_ks_thr = r.best_threshold_ks
                    best_gini = r.gini_value
                    best_gini_thr = r.best_threshold_gini
                else:
                    best_ks = 0.0
                    best_ks_thr = 0.0
                    best_gini = 0.0
                    best_gini_thr = 0.0

                # 计算分布详情
                dm = self.state.data_manager
                x_full = dm.get_feature_series(feature).to_numpy(dtype=float)
                y_full = dm.get_target_series().to_numpy()
                mask = node.sample_mask

                left_mask = mask & (x_full <= threshold)
                right_mask = mask & (x_full > threshold)

                left_total = left_mask.sum()
                right_total = right_mask.sum()
                total = left_total + right_total

                if total > 0:
                    left_percent = left_total / total
                    right_percent = right_total / total

                    # 计算坏样本率
                    left_bad_rate = 1.0 - y_full[left_mask & dm.train_mask].mean() if (left_mask & dm.train_mask).sum() > 0 else 0.0
                    right_bad_rate = 1.0 - y_full[right_mask & dm.train_mask].mean() if (right_mask & dm.train_mask).sum() > 0 else 0.0
                else:
                    left_percent = right_percent = 0.0
                    left_bad_rate = right_bad_rate = 0.0

                self._preview_data = {
                    "mode": "binary",
                    "feature": feature,
                    "threshold": threshold,
                    "metrics": metrics,
                    "best_ks": best_ks,
                    "best_ks_thr": best_ks_thr,
                    "best_gini": best_gini,
                    "best_gini_thr": best_gini_thr,
                    "distribution": {
                        "left": {"samples": int(left_total), "percent": left_percent, "bad_rate": left_bad_rate},
                        "right": {"samples": int(right_total), "percent": right_percent, "bad_rate": right_bad_rate},
                    }
                }

            else:
                # 多箱分裂
                metrics = self.split_finder.calculate_multiway_metrics(
                    feature, thresholds, node.sample_mask
                )

                # 计算每个箱的分布详情
                dm = self.state.data_manager
                x_full = dm.get_feature_series(feature).to_numpy(dtype=float)
                y_full = dm.get_target_series().to_numpy()
                mask = node.sample_mask

                bins = []
                n_thresholds = len(thresholds)

                for i in range(n_thresholds + 1):
                    if i == 0:
                        bin_mask = mask & (x_full <= thresholds[0])
                        bin_range = f"≤{thresholds[0]:.3f}"
                    elif i == n_thresholds:
                        bin_mask = mask & (x_full > thresholds[-1])
                        bin_range = f">{thresholds[-1]:.3f}"
                    else:
                        bin_mask = mask & (x_full > thresholds[i-1]) & (x_full <= thresholds[i])
                        bin_range = f"{thresholds[i-1]:.3f}<特征≤{thresholds[i]:.3f}"

                    total_samples = bin_mask.sum()
                    train_mask = bin_mask & dm.train_mask
                    oot_mask = bin_mask & dm.oot_mask

                    train_total = train_mask.sum()
                    oot_total = oot_mask.sum()

                    train_bad_rate = 1.0 - y_full[train_mask].mean() if train_total > 0 else 0.0
                    oot_bad_rate = 1.0 - y_full[oot_mask].mean() if oot_total > 0 else 0.0

                    sample_percent = total_samples / mask.sum() if mask.sum() > 0 else 0.0

                    bins.append({
                        "index": i + 1,
                        "range": bin_range,
                        "samples": int(total_samples),
                        "percent": sample_percent,
                        "train_bad_rate": train_bad_rate,
                        "oot_bad_rate": oot_bad_rate
                    })

                self._preview_data = {
                    "mode": "multiway",
                    "feature": feature,
                    "thresholds": thresholds,
                    "metrics": metrics,
                    "bins": bins
                }

            # 更新显示
            self.update_preview_display()

        except Exception as e:
            QMessageBox.critical(self, "计算失败", f"预览计算时发生错误：{str(e)}")

    def on_clear_preview(self) -> None:
        """清除预览"""
        self._preview_data = None
        self.preview_text.clear()
        self.preview_text.setPlaceholderText("点击'预览分布'查看分割效果...")

    def update_preview_display(self) -> None:
        """更新预览显示"""
        if self._preview_data is None:
            return

        show_distribution = self.check_show_distribution.isChecked()
        show_metrics = self.check_show_metrics.isChecked()

        lines = []

        if self._preview_data["mode"] == "binary":
            # 二分模式显示
            feature = self._preview_data["feature"]
            threshold = self._preview_data["threshold"]
            metrics = self._preview_data["metrics"]
            distribution = self._preview_data["distribution"]

            lines.append(f"【二分分裂预览】")
            lines.append(f"特征：{feature}")
            lines.append(f"阈值：{threshold:.6g}")
            lines.append("")

            if show_distribution:
                lines.append("【分布详情】")
                left = distribution["left"]
                right = distribution["right"]
                lines.append(f"左箱（≤{threshold:.6g}）：")
                lines.append(f"  样本数：{left['samples']:,d} ({left['percent']:.1%})")
                lines.append(f"  TR坏样本率：{left['bad_rate']:.3f}")
                lines.append(f"右箱（>{threshold:.6g}）：")
                lines.append(f"  样本数：{right['samples']:,d} ({right['percent']:.1%})")
                lines.append(f"  TR坏样本率：{right['bad_rate']:.3f}")
                lines.append("")

            if show_metrics:
                lines.append("【指标详情】")
                lines.append(f"当前阈值效果：")
                lines.append(f"  KS值：{metrics['ks_value']:.4f}")
                lines.append(f"  Gini指数：{metrics['gini_value']:.4f}")
                lines.append("")
                lines.append(f"最优值对比：")
                lines.append(f"  最大KS：{self._preview_data['best_ks']:.4f}（阈值：{self._preview_data['best_ks_thr']:.6g}）")
                lines.append(f"  最小Gini：{self._preview_data['best_gini']:.4f}（阈值：{self._preview_data['best_gini_thr']:.6g}）")
                lines.append("")

        else:
            # 多箱模式显示
            feature = self._preview_data["feature"]
            thresholds = self._preview_data["thresholds"]
            metrics = self._preview_data["metrics"]
            bins = self._preview_data["bins"]

            lines.append(f"【多箱分裂预览】")
            lines.append(f"特征：{feature}")
            lines.append(f"阈值：{', '.join(f'{t:.6g}' for t in thresholds)}")
            lines.append(f"箱数：{len(bins)}")
            lines.append("")

            if show_distribution:
                lines.append("【箱分布详情】")
                for bin_info in bins:
                    lines.append(f"箱{bin_info['index']}（{bin_info['range']}）：")
                    lines.append(f"  样本数：{bin_info['samples']:,d} ({bin_info['percent']:.1%})")
                    lines.append(f"  TR坏样本率：{bin_info['train_bad_rate']:.3f}")
                    lines.append(f"  OOT坏样本率：{bin_info['oot_bad_rate']:.3f}")
                lines.append("")

            if show_metrics:
                lines.append("【多箱分割指标】")
                lines.append(f"多箱Gini指数：{metrics['multiway_gini']:.4f}")
                lines.append(f"箱间坏率极差：{metrics['bad_rate_range']:.3f}")
                lines.append(f"平均坏样本率：{metrics['avg_bad_rate']:.3f}")
                lines.append("")

        # 更新预览文本
        self.preview_text.setPlainText("\n".join(lines))

    def on_preview_group_toggled(self, checked: bool) -> None:
        """预览面板折叠/展开"""
        if checked:
            self.preview_text.show()
        else:
            self.preview_text.hide()

    def on_threshold_changed(self) -> None:
        """阈值输入变化时启动防抖计时器"""
        self._preview_timer.start(500)  # 500ms延迟

    def _on_preview_timeout(self) -> None:
        """防抖计时器超时，自动更新预览"""
        if self._preview_data is not None:
            # 如果已有预览数据，自动更新
            self.on_preview_split()

    def on_split_mode_changed(self) -> None:
        """分裂模式变化时更新UI"""
        if self.radio_binary.isChecked():
            self.threshold_display.setPlaceholderText("自动填入推荐阈值，也可手动修改")
        else:
            self.threshold_display.setPlaceholderText("多个阈值用逗号分隔，如：0.3, 0.6, 0.9")

        # 清除现有预览
        self.on_clear_preview()

    def on_apply_split(self) -> None:
        node = self.state.current_node
        dm = self.state.data_manager
        if node is None or dm.df is None:
            QMessageBox.warning(self, "提示", "当前节点或数据不存在。")
            return

        sel = self._get_selected_feature_and_threshold()
        if sel is None:
            QMessageBox.warning(self, "提示", "请先在表格中选择一个字段。")
            return

        feature, thr = sel
        x_full = dm.get_feature_series(feature).to_numpy(dtype=float)

        left_mask = node.sample_mask & (x_full <= thr)
        right_mask = node.sample_mask & (x_full > thr)

        if not left_mask.any() or not right_mask.any():
            QMessageBox.warning(self, "提示", "该阈值导致一侧没有样本，请调整阈值。")
            return

        # 计算训练集上的好坏占比，y 使用全量，mask 同时叠加节点与训练集条件
        y_full = dm.get_target_series()
        left_good, left_bad = compute_good_bad_ratio(
            y_full, left_mask & dm.train_mask
        )
        right_good, right_bad = compute_good_bad_ratio(
            y_full, right_mask & dm.train_mask
        )

        node.split_feature = feature
        node.split_threshold = thr

        cond_left = f"{node.condition} & {feature} <= {thr}" if node.condition else f"{feature} <= {thr}"
        cond_right = f"{node.condition} & {feature} > {thr}" if node.condition else f"{feature} > {thr}"

        left_node = TreeNode(
            node_id=self.state.new_node_id(),
            depth=node.depth + 1,
            sample_mask=left_mask,
            condition=cond_left,
            parent_id=node.node_id,
            good_ratio=left_good,
            bad_ratio=left_bad,
        )
        right_node = TreeNode(
            node_id=self.state.new_node_id(),
            depth=node.depth + 1,
            sample_mask=right_mask,
            condition=cond_right,
            parent_id=node.node_id,
            good_ratio=right_good,
            bad_ratio=right_bad,
        )

        node.left_child = left_node
        node.right_child = right_node

        self.state.current_node = node
        self.refresh_tree_page()
        self.stack.setCurrentWidget(self.page_tree)

    def on_auto_train_clicked(self) -> None:
        """自动训练sklearn决策树"""
        dm = self.state.data_manager
        if dm.df is None or not dm.is_ready:
            QMessageBox.warning(self, "提示", "请先加载数据和字典。")
            return

        # 显示参数配置对话框
        dialog = SklearnParamsDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return  # 用户取消

        # 获取参数
        params = dialog.get_params()

        # 显示训练状态
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # 训练决策树
            sklearn_tree, X_clean, y_clean, kept_indices, report = SklearnTreeAdapter.train_decision_tree(dm, params)

            # 转换树结构
            # 获取训练样本索引（在完整数据集中的位置）
            train_indices = np.where(dm.train_mask)[0]
            # 使用保留样本的索引
            sample_indices = train_indices[kept_indices]
            feature_names = dm.feature_list()

            # 计算节点样本掩码
            node_masks = SklearnTreeAdapter.compute_node_sample_masks(sklearn_tree, X_clean)

            # 转换sklearn树为自定义树
            root = SklearnTreeAdapter.convert_to_custom_tree(
                sklearn_tree=sklearn_tree,
                feature_names=feature_names,
                sample_indices=sample_indices,
                total_samples=len(dm.df),
                node_sample_masks=node_masks
            )

            # 更新应用状态
            self.state.root_node = root
            self.state.current_node = root
            self.state.tree_source = "sklearn"
            self.state.next_node_id = self._get_max_node_id(root) + 1

            # 刷新树页面
            self.refresh_tree_page()

            # 跳转到树可视化页
            self.stack.setCurrentWidget(self.page_tree)

            # 显示训练报告
            self._show_training_report(report, sklearn_tree)

        except Exception as e:
            QMessageBox.critical(self, "训练失败", f"决策树训练失败：{str(e)}")
            import traceback
            traceback.print_exc()
        finally:
            QApplication.restoreOverrideCursor()

    def _get_max_node_id(self, node: Optional[TreeNode]) -> int:
        """获取树中的最大节点ID（用于设置next_node_id）"""
        if node is None:
            return -1
        max_id = node.node_id
        if node.left_child:
            max_id = max(max_id, self._get_max_node_id(node.left_child))
        if node.right_child:
            max_id = max(max_id, self._get_max_node_id(node.right_child))
        return max_id

    def _show_training_report(self, report, sklearn_tree) -> None:
        """显示训练报告"""
        from sklearn.tree import _tree

        tree = sklearn_tree.tree_
        n_nodes = tree.node_count
        n_leaves = (tree.children_left == _tree.TREE_UNDEFINED).sum()
        max_depth = sklearn_tree.get_depth()

        report_text = (
            f"sklearn决策树训练完成！\n\n"
            f"树结构信息：\n"
            f"- 总节点数：{n_nodes}\n"
            f"- 叶子节点数：{n_leaves}\n"
            f"- 最大深度：{max_depth}\n\n"
            f"预处理信息：\n"
            f"- 原始训练样本：{report.original_rows}\n"
            f"- 最终训练样本：{report.final_rows}\n"
        )

        if report.dropped_rows > 0:
            report_text += f"- 删除行数：{report.dropped_rows}\n"

        if report.filled_features:
            report_text += f"- 填充字段数：{len(report.filled_features)}\n"

        QMessageBox.information(self, "训练完成", report_text)

    # -------- 页面三：简单树形可视化 --------
    def _build_page_tree(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        # 顶部导航栏
        nav_layout = QHBoxLayout()
        btn_nav_load = QPushButton("数据加载页")
        btn_nav_split = QPushButton("字段选择页")
        btn_nav_tree = QPushButton("决策树可视化页")
        btn_nav_load.clicked.connect(self.goto_load_page)
        btn_nav_split.clicked.connect(self.goto_split_page)
        btn_nav_tree.clicked.connect(self.goto_tree_page)
        nav_layout.addWidget(btn_nav_load)
        nav_layout.addWidget(btn_nav_split)
        nav_layout.addWidget(btn_nav_tree)
        layout.addLayout(nav_layout)

        # 树页面关键指标显示
        self.tree_page_metrics = QGroupBox("决策树关键指标")
        self.tree_page_metrics.setObjectName("tree_metrics_group")
        self.tree_page_metrics.setStyleSheet(self.tree_metrics_stylesheet)

        tree_metrics_layout = QHBoxLayout()
        self.tree_label_auc = QLabel("AUC: -")
        self.tree_label_auc.setObjectName("tree_metric_label")
        self.tree_label_ks = QLabel("KS: -")
        self.tree_label_ks.setObjectName("tree_metric_label")
        self.tree_label_depth = QLabel("深度: -")
        self.tree_label_depth.setObjectName("tree_metric_label")
        self.tree_label_leaves = QLabel("叶子: -")
        self.tree_label_leaves.setObjectName("tree_metric_label")

        tree_metrics_layout.addWidget(self.tree_label_auc)
        tree_metrics_layout.addWidget(self.tree_label_ks)
        tree_metrics_layout.addWidget(self.tree_label_depth)
        tree_metrics_layout.addWidget(self.tree_label_leaves)
        tree_metrics_layout.addStretch()

        self.tree_page_metrics.setLayout(tree_metrics_layout)

        # 画布与说明
        self.tree_label = QLabel("当前决策树结构（点击叶子节点后，可在该节点继续分裂）：")

        self.tree_view = QGraphicsView()
        self.tree_scene = QGraphicsScene()
        self.tree_view.setScene(self.tree_scene)
        # 启用抗锯齿
        from PyQt5.QtGui import QPainter
        self.tree_view.setRenderHint(QPainter.Antialiasing)
        # 允许拖动平移
        self.tree_view.setDragMode(QGraphicsView.ScrollHandDrag)
        # 缩放时以鼠标为中心
        self.tree_view.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.tree_view.setResizeAnchor(QGraphicsView.AnchorUnderMouse)

        self.selected_node_label = QLabel("当前选中节点：无")
        self.btn_split_selected = QPushButton("在选中节点继续分裂")
        self.btn_split_selected.clicked.connect(self.on_split_selected_node)
        self.btn_prune_selected = QPushButton("剪枝选中节点")
        self.btn_prune_selected.clicked.connect(self.on_prune_selected_node)
        self.btn_prune_selected.setEnabled(False)  # 默认禁用，需要选中节点后启用

        # 导出按钮：图片 + 代码
        self.btn_export_image = QPushButton("导出决策树图片")
        self.btn_export_image.clicked.connect(self.on_export_tree_image)
        self.btn_export_code_index = QPushButton("导出决策树代码(叶子序号)")
        self.btn_export_code_index.clicked.connect(
            lambda: self.on_export_tree_code(mode="index")
        )
        self.btn_export_code_bad = QPushButton("导出决策树代码(叶子坏样本率)")
        self.btn_export_code_bad.clicked.connect(
            lambda: self.on_export_tree_code(mode="bad_rate")
        )

        export_layout = QHBoxLayout()
        export_layout.addWidget(self.btn_export_image)
        export_layout.addWidget(self.btn_export_code_index)
        export_layout.addWidget(self.btn_export_code_bad)

        layout.addWidget(self.tree_page_metrics)
        layout.addWidget(self.tree_label)

        # 缩放控制按钮
        zoom_layout = QHBoxLayout()
        btn_zoom_in = QPushButton("放大")
        btn_zoom_out = QPushButton("缩小")
        btn_fit_view = QPushButton("适应视图")
        btn_zoom_in.clicked.connect(self.zoom_in)
        btn_zoom_out.clicked.connect(self.zoom_out)
        btn_fit_view.clicked.connect(self.fit_view)
        zoom_layout.addWidget(btn_zoom_in)
        zoom_layout.addWidget(btn_zoom_out)
        zoom_layout.addWidget(btn_fit_view)
        zoom_layout.addStretch()
        layout.addLayout(zoom_layout)

        layout.addWidget(self.tree_view, stretch=1)
        layout.addWidget(self.selected_node_label)
        layout.addWidget(self.btn_split_selected)
        layout.addWidget(self.btn_prune_selected)
        layout.addLayout(export_layout)
        layout.addStretch()

        return page

    # -------- 页面导航逻辑 --------
    def goto_load_page(self) -> None:
        self.stack.setCurrentWidget(self.page_load)

    def goto_split_page(self) -> None:
        dm = self.state.data_manager
        if not dm.is_ready or self.state.root_node is None:
            QMessageBox.warning(
                self, "提示", "请先在数据加载页完成数据/字典加载，并至少完成一次初始化。"
            )
            return
        if self.state.current_node is None:
            self.state.current_node = self.state.root_node
        self.refresh_split_page()
        self.stack.setCurrentWidget(self.page_split)

    def goto_tree_page(self) -> None:
        if self.state.root_node is None:
            QMessageBox.warning(self, "提示", "尚未构建任何决策树结构。")
            return
        self.refresh_tree_page()
        self.stack.setCurrentWidget(self.page_tree)

    def _build_tree_text(self, node: Optional[TreeNode], indent: int = 0) -> str:
        if node is None:
            return ""
        prefix = "  " * indent
        cond = node.describe()
        line = (
            f"{prefix}- 节点ID={node.node_id}, 深度={node.depth}, 条件=[{cond}], "
            f"好占比={node.good_ratio:.3f}, 坏占比={node.bad_ratio:.3f}"
        )
        if node.split_feature is not None:
            line += f", 切分: {node.split_feature} @ {node.split_threshold:.6g}"
        lines = [line]
        if node.left_child is not None:
            lines.append(self._build_tree_text(node.left_child, indent + 1))
        if node.right_child is not None:
            lines.append(self._build_tree_text(node.right_child, indent + 1))
        return "\n".join(lines)

    # -------- 树视图缩放控制 --------
    def zoom_in(self) -> None:
        """放大树视图"""
        self.tree_view.scale(1.2, 1.2)

    def zoom_out(self) -> None:
        """缩小树视图"""
        self.tree_view.scale(0.8, 0.8)

    def fit_view(self) -> None:
        """适应视图"""
        if self.tree_scene.itemsBoundingRect().isEmpty():
            return
        self.tree_view.fitInView(self.tree_scene.itemsBoundingRect(), Qt.KeepAspectRatio)

    def _format_threshold(self, value: float) -> str:
        """智能格式化阈值小数位数"""
        if value == 0:
            return "0.00"
        elif abs(value) < 0.01:
            return f"{value:.4f}"  # 很小值显示4位
        elif abs(value) < 1:
            return f"{value:.3f}"  # 小数显示3位
        elif abs(value) < 10:
            return f"{value:.2f}"  # 个位数显示2位
        elif abs(value) < 100:
            return f"{value:.1f}"  # 十位数显示1位
        else:
            return f"{value:.0f}"  # 大数显示整数

    def refresh_tree_page(self) -> None:
        """基于当前决策树在 QGraphicsScene 中画圆圈和连线，并计算各节点统计。"""
        # 断开selectionChanged信号，避免清理时触发事件
        try:
            self.tree_scene.selectionChanged.disconnect()
        except:
            pass  # 如果没有连接，忽略错误
        self.tree_scene.clear()

        root = self.state.root_node
        dm = self.state.data_manager
        if root is None or dm.df is None:
            return

        # 更新性能指标显示
        self._update_performance_metrics()

        # 更新树标签，显示树来源
        source_text = "（sklearn自动生成）" if self.state.tree_source == "sklearn" else "（手动构建）"
        self.tree_label.setText(f"当前决策树结构{source_text}（点击叶子节点后，可在该节点继续分裂）：")

        # 递归计算子树布局
        node_map: Dict[int, TreeNode] = {}
        centers: Dict[int, QPointF] = {}

        # 第一次遍历：收集所有节点并计算子树宽度
        subtree_widths: Dict[int, float] = {}

        def calc_subtree_width(node: Optional[TreeNode]) -> float:
            if node is None:
                return 0.0
            node_map[node.node_id] = node
            if node.is_leaf():
                width = 1.0
            else:
                left_width = calc_subtree_width(node.left_child)
                right_width = calc_subtree_width(node.right_child)
                width = left_width + right_width
            subtree_widths[node.node_id] = width
            return width

        total_width = calc_subtree_width(root)

        # 第二次遍历：分配坐标
        y_gap = 160.0  # 垂直间距（增大以适应标签）
        x_gap = 130.0  # 水平间距（基础单位，增大以适应标签）
        small_radius = 10.0  # 节点小圆点半径
        label_offset = 15.0  # 标签距节点距离
        line_height = 14.0   # 标签行高（根据字体大小调整）

        def assign_positions(node: Optional[TreeNode], depth: int, x_offset: float) -> float:
            if node is None:
                return 0.0

            # 计算子节点位置
            left_width = subtree_widths.get(node.left_child.node_id, 0.0) if node.left_child else 0.0
            right_width = subtree_widths.get(node.right_child.node_id, 0.0) if node.right_child else 0.0

            # 当前节点的x位置：左子树宽度的一半 + 偏移量
            current_x = x_offset + left_width * x_gap / 2.0
            y = depth * y_gap

            centers[node.node_id] = QPointF(current_x, y)

            # 递归处理子节点
            if node.left_child:
                assign_positions(node.left_child, depth + 1, x_offset)
            if node.right_child:
                assign_positions(node.right_child, depth + 1, x_offset + left_width * x_gap)

            return current_x

        assign_positions(root, 0, 0.0)

        # 预先计算 y 与样本/坏样本统计
        y_full = dm.get_target_series()

        # 绘制所有节点
        for node_id, center in centers.items():
            node = node_map.get(node_id)
            if node is None:
                continue

            # 统计：训练 / OOT 坏样本率与样本占比
            mask_all = node.sample_mask
            train_mask = mask_all & dm.train_mask
            oot_mask = mask_all & dm.oot_mask

            total = mask_all.sum()
            if total == 0:
                continue
            train_total = train_mask.sum()
            oot_total = oot_mask.sum()

            # 这里假设 y==1 为"好样本"，坏样本率 = 1 - 好样本率
            train_bad_rate = (
                1.0
                - float(y_full[train_mask].mean())
                if train_total > 0
                else 0.0
            )
            oot_bad_rate = (
                1.0 - float(y_full[oot_mask].mean()) if oot_total > 0 else 0.0
            )

            # 叶子样本占比：该节点 TR / OOT 样本数 / 全部样本数
            n_all = len(dm.df)
            train_share = train_total / n_all if n_all > 0 else 0.0
            oot_share = oot_total / n_all if n_all > 0 else 0.0

            # 汇总从根到该节点所用字段
            used_features: List[str] = []
            cur = node
            while cur is not None:
                if cur.split_feature and cur.split_feature not in used_features:
                    used_features.append(cur.split_feature)
                parent = node_map.get(cur.parent_id) if cur.parent_id is not None else None
                cur = parent
            used_features = list(reversed(used_features))
            fields_en = ", ".join(used_features) if used_features else "-"
            fields_cn = (
                ", ".join(dm.dict_map.get(f, f) for f in used_features)
                if used_features
                else "-"
            )

            # 绘制节点：小圆点，叶子节点白色，内部节点浅灰色
            from PyQt5.QtGui import QPen, QBrush, QFont

            pen = QPen(Qt.black)
            brush = QBrush(Qt.white if node.is_leaf() else Qt.lightGray)

            circle = QGraphicsEllipseItem(
                center.x() - small_radius,
                center.y() - small_radius,
                small_radius * 2,
                small_radius * 2,
            )
            circle.setPen(pen)
            circle.setBrush(brush)

            # Tooltip: 仅显示中文特征名（内部节点）或"叶子节点"
            if node.split_feature and node.split_threshold is not None:
                feature_cn = dm.dict_map.get(node.split_feature, node.split_feature)
                circle.setToolTip(feature_cn)
            else:
                circle.setToolTip("叶子节点")

            # 将节点引用挂到图元上，便于点击
            circle.setData(0, node.node_id)
            circle.setFlag(QGraphicsEllipseItem.ItemIsSelectable, True)
            self.tree_scene.addItem(circle)

            # 创建标签（节点右侧显示详细信息）
            label_x = center.x() + small_radius + label_offset
            label_y = center.y() - small_radius

            # 主字体：9pt
            main_font = QFont()
            main_font.setPointSize(9)

            # 第一行：ID
            id_text = QGraphicsSimpleTextItem(f"ID:{node.node_id}")
            id_text.setFont(main_font)
            id_text.setPos(label_x, label_y)
            self.tree_scene.addItem(id_text)

            # 内部节点：显示特征和阈值
            if node.split_feature and node.split_threshold is not None:
                # 第二行：特征（英文名）
                feature_en = node.split_feature
                feature_text = QGraphicsSimpleTextItem(feature_en)

                # 长特征名使用更小字体
                if len(feature_en) > 15:
                    feature_font = QFont()
                    feature_font.setPointSize(8)
                    feature_text.setFont(feature_font)
                else:
                    feature_text.setFont(main_font)

                feature_text.setPos(label_x, label_y + line_height)
                self.tree_scene.addItem(feature_text)

                # 第三行：阈值（动态格式化）
                thr_text = QGraphicsSimpleTextItem(f"≤{self._format_threshold(node.split_threshold)}")
                thr_text.setFont(main_font)
                thr_text.setPos(label_x, label_y + line_height * 2)
                self.tree_scene.addItem(thr_text)

                # 样本量行偏移
                sample_offset = 3
            else:
                # 叶子节点：没有特征和阈值行
                sample_offset = 1

            # 训练集样本量行
            train_text = QGraphicsSimpleTextItem(f"T:{train_total}({train_bad_rate*100:.2f}%)")
            train_text.setFont(main_font)
            train_text.setPos(label_x, label_y + line_height * sample_offset)
            self.tree_scene.addItem(train_text)

            # OOT样本量行
            oot_text = QGraphicsSimpleTextItem(f"O:{oot_total}({oot_bad_rate*100:.2f}%)")
            oot_text.setFont(main_font)
            oot_text.setPos(label_x, label_y + line_height * (sample_offset + 1))
            self.tree_scene.addItem(oot_text)

        # 画父子连线（从节点中心到节点中心）
        for node_id, center in centers.items():
            node = node_map.get(node_id)
            if node is None:
                continue

            for child in (node.left_child, node.right_child):
                if child is None:
                    continue
                child_center = centers.get(child.node_id)
                if child_center is None:
                    continue
                line = QGraphicsLineItem(
                    center.x(),
                    center.y(),
                    child_center.x(),
                    child_center.y(),
                )
                self.tree_scene.addItem(line)

        # 绑定选择事件：点击叶子节点后更新当前选中节点
        self.tree_scene.selectionChanged.connect(self.on_scene_selection_changed)

        # 自动调整视图，但保持可缩放
        if centers:
            self.tree_view.fitInView(self.tree_scene.itemsBoundingRect(), Qt.KeepAspectRatio)

    def on_scene_selection_changed(self) -> None:
        selected_items = self.tree_scene.selectedItems()
        if not selected_items:
            self.selected_node_label.setText("当前选中节点：无")
            self._selected_node_for_split = None
            return
        item = selected_items[0]
        node_id = item.data(0)

        def find_node(n: Optional[TreeNode], target_id: int) -> Optional[TreeNode]:
            if n is None:
                return None
            if n.node_id == target_id:
                return n
            left = find_node(n.left_child, target_id)
            if left is not None:
                return left
            return find_node(n.right_child, target_id)

        node = find_node(self.state.root_node, node_id)
        self._selected_node_for_split = node
        if node is None:
            self.selected_node_label.setText("当前选中节点：无")
            self.btn_split_selected.setEnabled(False)
            self.btn_prune_selected.setEnabled(False)
        else:
            self.selected_node_label.setText(
                f"当前选中节点：ID={node.node_id}, 深度={node.depth}, 叶子={node.is_leaf()}"
            )
            # 分裂按钮：只在叶子节点启用
            self.btn_split_selected.setEnabled(node.is_leaf())
            # 剪枝按钮：只在内部节点（非叶子）启用
            self.btn_prune_selected.setEnabled(not node.is_leaf())

    def on_split_selected_node(self) -> None:
        """在图上选中的叶子节点继续分裂。"""
        node = getattr(self, "_selected_node_for_split", None)
        if node is None:
            QMessageBox.warning(self, "提示", "请先在图中点击选择一个节点。")
            return
        if not node.is_leaf():
            QMessageBox.warning(self, "提示", "当前节点已分裂，请选择叶子节点继续分裂。")
            return
        self.state.current_node = node
        self.refresh_split_page()
        self.stack.setCurrentWidget(self.page_split)

    def on_prune_selected_node(self) -> None:
        """剪枝选中节点：删除该节点的所有后代节点，使其变为叶子节点。"""
        node = getattr(self, "_selected_node_for_split", None)
        if node is None:
            QMessageBox.warning(self, "提示", "请先选中一个节点进行剪枝。")
            return

        # 确认对话框
        reply = QMessageBox.question(
            self,
            "确认剪枝",
            f"确定要剪枝节点 {node.node_id} 吗？\n"
            "这将删除该节点的所有后代节点，使其变为叶子节点。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        # 执行剪枝
        node.prune()

        # 刷新树显示
        self.refresh_tree_page()

        # 更新选中节点状态（现在它是叶子节点了）
        self.selected_node_label.setText(f"当前选中节点：{node.node_id}（叶子节点）")
        self.btn_split_selected.setEnabled(True)  # 叶子节点可以继续分裂
        self.btn_prune_selected.setEnabled(False)  # 叶子节点不能剪枝

        QMessageBox.information(self, "提示", f"节点 {node.node_id} 剪枝完成。")

    # -------- 导出功能：图片 & 代码 --------
    def on_export_tree_image(self) -> None:
        if self.state.root_node is None:
            QMessageBox.warning(self, "提示", "当前还没有可导出的决策树。")
            return

        # 检查场景是否有内容
        if self.tree_scene.itemsBoundingRect().isEmpty():
            QMessageBox.warning(self, "提示", "决策树场景为空，请先构建决策树。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存决策树图片",
            "decision_tree.png",
            "PNG Images (*.png)",
        )
        if not path:
            return

        # 确保路径以 .png 结尾
        if not path.lower().endswith('.png'):
            path += '.png'

        try:
            # 以场景中所有图元的边界为基础，四周留出较大空白，避免导出图片裁剪节点
            rect = self.tree_scene.itemsBoundingRect().adjusted(-100, -100, 100, 100)
            from PyQt5.QtGui import QImage, QPainter

            width = max(int(rect.width()), 400)
            height = max(int(rect.height()), 400)

            # 限制最大尺寸，避免内存问题
            max_size = 10000
            if width > max_size or height > max_size:
                scale = max_size / max(width, height)
                width = int(width * scale)
                height = int(height * scale)

            image = QImage(width, height, QImage.Format_ARGB32)
            if image.isNull():
                QMessageBox.critical(self, "错误", "无法创建图像，可能内存不足。")
                return

            image.fill(Qt.white)

            painter = QPainter(image)
            if not painter.isActive():
                QMessageBox.critical(self, "错误", "无法初始化绘图设备。")
                return

            painter.translate(-rect.left(), -rect.top())
            self.tree_scene.render(painter)
            painter.end()

            if image.save(path):
                QMessageBox.information(self, "提示", f"图片已保存到：{path}")
            else:
                QMessageBox.warning(self, "提示", f"图片保存失败，请检查路径是否有写入权限：{path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"导出图片时发生错误：{str(e)}")

    def on_export_tree_code(self, mode: str = "index") -> None:
        """
        导出决策树等价的 if-else 代码。
        mode:
          - 'index': 叶子返回序号 1,2,3,...
          - 'bad_rate': 叶子返回训练集坏样本率
        """
        root = self.state.root_node
        dm = self.state.data_manager
        if root is None or dm.df is None:
            QMessageBox.warning(self, "提示", "当前还没有可导出的决策树。")
            return

        # 收集所有叶子节点路径
        leaves: List[Tuple[TreeNode, List[Tuple[str, float, str]]]] = []

        def collect(
            node: Optional[TreeNode], path: List[Tuple[str, float, str]]
        ) -> None:
            if node is None:
                return
            if node.is_leaf():
                leaves.append((node, list(path)))
                return
            if node.split_feature is None or node.split_threshold is None:
                leaves.append((node, list(path)))
                return
            # 左：<= 阈值；右：> 阈值
            left_cond = (node.split_feature, float(node.split_threshold), "<=")
            right_cond = (node.split_feature, float(node.split_threshold), ">")
            collect(node.left_child, path + [left_cond])
            collect(node.right_child, path + [right_cond])

        collect(root, [])

        if not leaves:
            QMessageBox.warning(self, "提示", "当前树没有叶子节点，无法导出。")
            return

        # 生成代码
        lines: List[str] = []
        lines.append("def apply_decision_tree(x):")
        lines.append('    """')
        lines.append("    x: dict-like 对象，例如 {'age': 35, 'income': 100000, ...}")
        if mode == "index":
            lines.append("    返回值：叶子节点序号（1,2,3,...）")
        else:
            lines.append("    返回值：叶子节点在训练集上的坏样本率（0~1）")
        lines.append('    """')

        # 生成 if-elif 链
        for idx, (node, path) in enumerate(leaves, start=1):
            prefix = "    if" if idx == 1 else "    elif"
            if not path:
                cond_str = " True"
            else:
                cond_parts = [
                    f"x.get('{feat}', 0) {op} {thr:.6g}"
                    for (feat, thr, op) in path
                ]
                cond_str = " " + " and ".join(cond_parts)

            lines.append(f"{prefix}{cond_str}:")
            if mode == "index":
                lines.append(f"        return {idx}")
            else:
                bad_rate = node.bad_ratio  # 训练集上的坏样本占比
                lines.append(f"        return {bad_rate:.6g}")

        lines.append("    # 默认返回值，可根据需要修改")
        lines.append("    return None")

        code_str = "\n".join(lines) + "\n"

        default_name = (
            "decision_tree_index.py" if mode == "index" else "decision_tree_badrate.py"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存决策树代码",
            default_name,
            "Python Files (*.py);;All Files (*)",
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(code_str)
            QMessageBox.information(self, "提示", f"代码已保存到：{path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))

    # -------- 树整体指标（KS / AUC）计算 --------
    def _tree_leaf_scores(self) -> Optional[np.ndarray]:
        """为每个样本生成一个基于叶子节点坏样本率的打分。"""
        root = self.state.root_node
        dm = self.state.data_manager
        if root is None or dm.df is None:
            return None

        scores = np.zeros(len(dm.df), dtype=float)

        def fill_leaf_scores(node: Optional[TreeNode]) -> None:
            if node is None:
                return
            if node.is_leaf():
                # 以"坏样本率"作为该叶子的分数：1 - good_ratio
                score = 1.0 - node.good_ratio
                scores[node.sample_mask] = score
            else:
                fill_leaf_scores(node.left_child)
                fill_leaf_scores(node.right_child)

        fill_leaf_scores(root)
        return scores

    @staticmethod
    def _calc_auc_ks(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
        """在给定 mask 的样本上计算 AUC 和 KS。"""
        s = scores[mask]
        y = labels[mask]
        if len(s) == 0:
            return 0.0, 0.0
        pos = (y == 1).astype(float)
        neg = 1.0 - pos
        n_pos = pos.sum()
        n_neg = neg.sum()
        if n_pos == 0 or n_neg == 0:
            return 0.0, 0.0

        # AUC：基于排序和秩的标准实现
        order = np.argsort(s)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(s) + 1)
        sum_ranks_pos = (ranks * pos).sum()
        auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

        # KS
        s_sorted = s[order]
        y_sorted = y[order]
        cum_pos = np.cumsum(y_sorted) / n_pos
        cum_neg = np.cumsum(1 - y_sorted) / n_neg
        ks = float(np.max(np.abs(cum_pos - cum_neg)))
        return float(auc), float(ks)

    def _calculate_tree_statistics(self) -> Dict[str, Any]:
        """计算树的结构统计信息"""

        def traverse(node: Optional[TreeNode], depth: int = 0) -> Dict[str, Any]:
            if node is None:
                return {'max_depth': depth, 'leaf_count': 0, 'total_nodes': 0}

            if node.is_leaf():
                return {'max_depth': depth, 'leaf_count': 1, 'total_nodes': 1}
            else:
                left_stats = traverse(node.left_child, depth + 1)
                right_stats = traverse(node.right_child, depth + 1)

                return {
                    'max_depth': max(depth + 1, left_stats['max_depth'], right_stats['max_depth']),
                    'leaf_count': left_stats['leaf_count'] + right_stats['leaf_count'],
                    'total_nodes': 1 + left_stats['total_nodes'] + right_stats['total_nodes']
                }

        root = self.state.root_node
        if root is None:
            return {'max_depth': 0, 'leaf_count': 0, 'total_nodes': 0}

        return traverse(root)

    def _calculate_all_metrics(self) -> Dict[str, Any]:
        """计算所有性能指标"""

        metrics = {}

        # 检查数据可用性
        dm = self.state.data_manager
        if dm.df is None or self.state.root_node is None:
            return metrics

        # 计算AUC/KS
        scores = self._tree_leaf_scores()
        if scores is not None:
            y_full = dm.get_target_series().to_numpy()
            train_mask = dm.train_mask
            oot_mask = dm.oot_mask

            auc_tr, ks_tr = self._calc_auc_ks(scores, y_full, train_mask)
            auc_oot, ks_oot = self._calc_auc_ks(scores, y_full, oot_mask)

            metrics.update({
                'auc_tr': auc_tr, 'ks_tr': ks_tr,
                'auc_oot': auc_oot, 'ks_oot': ks_oot,
                'auc_decay': auc_tr - auc_oot if auc_tr > 0 else 0.0,
                'ks_decay': ks_tr - ks_oot if ks_tr > 0 else 0.0
            })

        # 计算样本统计
        df = dm.df
        if df is not None:
            train_mask = dm.train_mask
            oot_mask = dm.oot_mask
            train_samples = train_mask.sum()
            oot_samples = oot_mask.sum()
            train_good = (df.loc[train_mask, 'y'] == 1).sum()
            train_bad = train_samples - train_good
            oot_good = (df.loc[oot_mask, 'y'] == 1).sum()
            oot_bad = oot_samples - oot_good

            metrics.update({
                'train_samples': int(train_samples),
                'oot_samples': int(oot_samples),
                'train_good_ratio': train_good / train_samples if train_samples > 0 else 0.0,
                'oot_good_ratio': oot_good / oot_samples if oot_samples > 0 else 0.0,
                'train_good_count': int(train_good),
                'train_bad_count': int(train_bad),
                'oot_good_count': int(oot_good),
                'oot_bad_count': int(oot_bad)
            })

        # 计算树结构统计
        tree_stats = self._calculate_tree_statistics()
        metrics.update(tree_stats)

        return metrics

    def _get_metric_color_class(self, metric_name: str, value: float) -> str:
        """根据指标值返回对应的颜色CSS类名"""
        if metric_name in ['auc_tr', 'auc_oot']:
            if value >= 0.7:
                return 'metric_value_good'
            elif value >= 0.5:
                return 'metric_value_warning'
            else:
                return 'metric_value_bad'
        elif metric_name in ['ks_tr', 'ks_oot']:
            if value >= 0.3:
                return 'metric_value_good'
            elif value >= 0.2:
                return 'metric_value_warning'
            else:
                return 'metric_value_bad'
        elif metric_name in ['auc_decay', 'ks_decay']:
            # 衰减越小越好
            if value <= 0.05:  # 小于5%的衰减
                return 'metric_value_good'
            elif value <= 0.1:  # 5%-10%的衰减
                return 'metric_value_warning'
            else:
                return 'metric_value_bad'
        else:
            return 'metric_value'  # 默认样式

    def _reset_metrics_to_default(self) -> None:
        """重置所有性能指标标签为默认值"""
        self.tree_metrics_label.setText("当前树整体指标：-")

        # 重置新的指标标签
        default_labels = [
            self.label_auc_tr_value,
            self.label_auc_oot_value,
            self.label_ks_tr_value,
            self.label_ks_oot_value,
            self.label_samples_tr_value,
            self.label_samples_oot_value,
            self.label_tree_depth_value,
            self.label_leaf_count_value
        ]

        for label in default_labels:
            label.setText("-")
            label.setObjectName("metric_value")  # 重置为默认样式

        # 重置树页面指标
        if hasattr(self, 'tree_label_auc'):
            self.tree_label_auc.setText("AUC: -")
        if hasattr(self, 'tree_label_ks'):
            self.tree_label_ks.setText("KS: -")
        if hasattr(self, 'tree_label_depth'):
            self.tree_label_depth.setText("深度: -")
        if hasattr(self, 'tree_label_leaves'):
            self.tree_label_leaves.setText("叶子: -")

    def _update_performance_metrics(self) -> None:
        """更新决策树性能指标显示（新版本）"""
        # 计算所有指标
        metrics = self._calculate_all_metrics()

        # 检查是否有有效数据
        if not metrics:
            self._reset_metrics_to_default()
            return

        # 更新各个指标标签
        # AUC指标
        self.label_auc_tr_value.setText(f"{metrics.get('auc_tr', 0.0):.3f}")
        self.label_auc_tr_value.setObjectName(self._get_metric_color_class('auc_tr', metrics.get('auc_tr', 0.0)))

        self.label_auc_oot_value.setText(f"{metrics.get('auc_oot', 0.0):.3f}")
        self.label_auc_oot_value.setObjectName(self._get_metric_color_class('auc_oot', metrics.get('auc_oot', 0.0)))

        # KS指标
        self.label_ks_tr_value.setText(f"{metrics.get('ks_tr', 0.0):.3f}")
        self.label_ks_tr_value.setObjectName(self._get_metric_color_class('ks_tr', metrics.get('ks_tr', 0.0)))

        self.label_ks_oot_value.setText(f"{metrics.get('ks_oot', 0.0):.3f}")
        self.label_ks_oot_value.setObjectName(self._get_metric_color_class('ks_oot', metrics.get('ks_oot', 0.0)))

        # 样本统计
        self.label_samples_tr_value.setText(f"{metrics.get('train_samples', 0):,}")
        self.label_samples_oot_value.setText(f"{metrics.get('oot_samples', 0):,}")

        # 树结构统计
        self.label_tree_depth_value.setText(f"{metrics.get('max_depth', 0)}")
        self.label_leaf_count_value.setText(f"{metrics.get('leaf_count', 0)}")

        # 更新原有的tree_metrics_label以保持向后兼容
        auc_tr = metrics.get('auc_tr', 0.0)
        ks_tr = metrics.get('ks_tr', 0.0)
        auc_oot = metrics.get('auc_oot', 0.0)
        ks_oot = metrics.get('ks_oot', 0.0)
        self.tree_metrics_label.setText(
            f"当前树整体指标：TR AUC={auc_tr:.3f}, KS={ks_tr:.3f}；"
            f"OOT AUC={auc_oot:.3f}, KS={ks_oot:.3f}"
        )

        # 重新应用样式表以确保颜色生效
        self.label_auc_tr_value.style().polish(self.label_auc_tr_value)
        self.label_auc_oot_value.style().polish(self.label_auc_oot_value)
        self.label_ks_tr_value.style().polish(self.label_ks_tr_value)
        self.label_ks_oot_value.style().polish(self.label_ks_oot_value)

        # 更新树页面指标
        if hasattr(self, 'tree_label_auc'):
            # 使用训练集AUC作为树页面的AUC指标
            auc_display = metrics.get('auc_tr', 0.0)
            self.tree_label_auc.setText(f"AUC: {auc_display:.3f}")

        if hasattr(self, 'tree_label_ks'):
            ks_display = metrics.get('ks_tr', 0.0)
            self.tree_label_ks.setText(f"KS: {ks_display:.3f}")

        if hasattr(self, 'tree_label_depth'):
            depth_display = metrics.get('max_depth', 0)
            self.tree_label_depth.setText(f"深度: {depth_display}")

        if hasattr(self, 'tree_label_leaves'):
            leaves_display = metrics.get('leaf_count', 0)
            self.tree_label_leaves.setText(f"叶子: {leaves_display}")

    def _update_tree_metrics_label(self) -> None:
        """在字段选择页显示当前整棵树在 TR / OOT 上的 AUC 和 KS。（兼容旧版本）"""
        # 调用新版本的函数
        self._update_performance_metrics()


def run_app() -> None:
    import sys

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


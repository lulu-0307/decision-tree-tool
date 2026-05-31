from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .resource_loader import find_resource_file


@dataclass
class DataManager:
    """
    负责数据与字典加载，以及训练 / oot 掩码管理。
    """

    df: Optional[pd.DataFrame] = None
    dict_map: Dict[str, str] = field(default_factory=dict)
    flag_column: str = "flagtrte"
    target_column: str = "y"

    train_values: Sequence[int] = (1,)
    oot_values: Sequence[int] = (0,)

    def load_data(self, path: str) -> None:
        # 智能路径查找：如果文件不存在，尝试通过资源加载器查找
        original_path = path
        path_obj = Path(path)

        # 如果路径不存在，尝试查找资源文件
        if not path_obj.exists():
            try:
                # 尝试查找文件（不指定子目录）
                resolved_path = find_resource_file(path_obj.name)
                path = resolved_path
                print(f"数据文件路径解析: '{original_path}' -> '{resolved_path}'")
            except FileNotFoundError:
                # 如果找不到，保持原路径，让后续的异常处理
                pass

        # 现在加载文件
        if path.lower().endswith(".csv"):
            self.df = pd.read_csv(path)
        elif path.lower().endswith((".parquet", ".pq")):
            self.df = pd.read_parquet(path)
        else:
            raise ValueError(f"暂不支持的文件格式: {path}")

        if self.flag_column not in self.df.columns:
            raise ValueError(f"数据集中缺少标识列: {self.flag_column}")
        if self.target_column not in self.df.columns:
            raise ValueError(f"数据集中缺少目标列: {self.target_column}")

    def load_dict(self, path: str) -> None:
        # 智能路径查找：如果文件不存在，尝试通过资源加载器查找
        original_path = path
        path_obj = Path(path)

        # 如果路径不存在，尝试查找资源文件
        if not path_obj.exists():
            try:
                # 尝试查找文件（不指定子目录）
                resolved_path = find_resource_file(path_obj.name)
                path = resolved_path
                print(f"字典文件路径解析: '{original_path}' -> '{resolved_path}'")
            except FileNotFoundError:
                # 如果找不到，保持原路径，让后续的异常处理
                pass

        # 现在加载文件
        if path.lower().endswith(".json"):
            self.dict_map = pd.read_json(path, typ="series").to_dict()
        elif path.lower().endswith(".csv"):
            dict_df = pd.read_csv(path)
            if {"field", "cn_name"}.issubset(dict_df.columns):
                self.dict_map = (
                    dict_df.set_index("field")["cn_name"].astype(str).to_dict()
                )
            else:
                raise ValueError("字典 csv 需包含 'field' 和 'cn_name' 两列")
        else:
            raise ValueError(f"暂不支持的字典文件格式: {path}")

    @property
    def is_ready(self) -> bool:
        return self.df is not None and len(self.dict_map) > 0

    @property
    def train_mask(self) -> np.ndarray:
        if self.df is None:
            raise RuntimeError("数据尚未加载")
        return self.df[self.flag_column].isin(self.train_values).to_numpy()

    @property
    def oot_mask(self) -> np.ndarray:
        if self.df is None:
            raise RuntimeError("数据尚未加载")
        return self.df[self.flag_column].isin(self.oot_values).to_numpy()

    def get_feature_series(self, feature: str, mask: Optional[np.ndarray] = None) -> pd.Series:
        if self.df is None:
            raise RuntimeError("数据尚未加载")
        if feature not in self.df.columns:
            raise KeyError(f"字段不存在: {feature}")
        if mask is None:
            return self.df[feature]
        if len(mask) != len(self.df):
            raise ValueError("mask 长度与数据行数不一致")
        return self.df.loc[mask, feature]

    def get_target_series(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        if self.df is None:
            raise RuntimeError("数据尚未加载")
        if mask is None:
            return self.df[self.target_column]
        if len(mask) != len(self.df):
            raise ValueError("mask 长度与数据行数不一致")
        return self.df.loc[mask, self.target_column]

    def feature_list(self) -> Sequence[str]:
        if self.df is None:
            return []
        exclude = {self.flag_column, self.target_column}
        return [c for c in self.df.columns if c not in exclude]


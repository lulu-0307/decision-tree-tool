from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class TreeNode:
    node_id: int
    depth: int
    sample_mask: np.ndarray
    condition: str = ""

    parent_id: Optional[int] = None
    split_feature: Optional[str] = None
    split_threshold: Optional[float] = None

    good_ratio: float = 0.0
    bad_ratio: float = 0.0

    left_child: Optional["TreeNode"] = None
    right_child: Optional["TreeNode"] = None

    def is_leaf(self) -> bool:
        return self.left_child is None and self.right_child is None

    def describe(self) -> str:
        if self.depth == 0:
            return "根节点"
        return self.condition or "内部节点"

    def prune(self) -> None:
        """删除当前节点的所有后代节点，使其变为叶子节点。

        注意：此操作会递归删除左右子树，并将 split_feature 和 split_threshold 清空。
        """
        # 先递归剪枝子节点，确保子树被正确清理
        if self.left_child is not None:
            self.left_child.prune()
            self.left_child = None
        if self.right_child is not None:
            self.right_child.prune()
            self.right_child = None
        # 清除分裂信息，因为现在这是一个叶子节点
        self.split_feature = None
        self.split_threshold = None


def compute_good_bad_ratio(
    y: pd.Series, sample_mask: np.ndarray
) -> Tuple[float, float]:
    if len(y) != len(sample_mask):
        raise ValueError("y 与 sample_mask 长度不一致")

    masked_y = y[sample_mask]
    if masked_y.empty:
        return 0.0, 0.0

    total = float(len(masked_y))
    good = float((masked_y == 1).sum())
    bad = total - good
    return good / total, bad / total


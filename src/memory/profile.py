"""结构化长期记忆：例如显式保存的常用喂养单位，不做医疗状态推断。"""

from typing import Protocol

from src.graph.state import BabyProfile


class ProfileStore(Protocol):
    def load(self, baby_id: str) -> BabyProfile | None:
        """‘老样子’仅使用明确保存的值；显式当轮值优先，冲突或缺失时询问。"""
        ...

    def save_confirmed(self, profile: BabyProfile, *, expected_version: str | None) -> BabyProfile:
        """单次记录不更新默认值；明确同意后才保存，版本冲突不静默覆盖。"""
        ...

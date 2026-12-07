from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Tuple


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(value) for value in traj.get(key, [])]


def _valid_len(traj: Mapping[str, Any]) -> int:
    return min(
        len(traj.get("micro_ids", traj.get("poi_ids", []))),
        len(traj.get("macro_ids", [])),
        len(traj.get("cat_ids", [])),
        len(traj.get("abs_time_ids", [])),
        len(traj.get("gap_ids", [])),
    )


class GateState:
    """Autoregressive prefix memory used by the behavior policy."""

    def __init__(self) -> None:
        self.visited: List[int] = []
        self.poi_macro: Dict[int, int] = {}
        self.poi_cat: Dict[int, int] = {}
        self.by_cellcat: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.by_cat: Dict[int, List[int]] = defaultdict(list)
        self.anchor: Dict[Tuple[int, int], int] = {}

    def add(self, poi: int, macro: int, cat: int) -> None:
        poi = int(poi)
        macro = int(macro)
        cat = int(cat)
        self.visited.append(poi)
        self.poi_macro[poi] = macro
        self.poi_cat[poi] = cat
        self.by_cellcat[(macro, cat)].append(poi)
        self.by_cat[cat].append(poi)
        self.anchor.setdefault((macro, cat), poi)

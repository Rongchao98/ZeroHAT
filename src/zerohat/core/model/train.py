from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ...utils import (
    Firewall,
    SPECIAL_OFFSET,
    ensure_dir,
    load_pickle,
    save_json,
    save_pickle,
    set_seed,
    write_csv,
)
from ..retrieval.query import load_support_environment
from .candidate_pool import candidates_for_mode
from .env_memory import (
    CELL_FEATURE_NAMES,
    LAW_PROFILE_FEATURE_NAMES,
    PAIR_FEATURE_NAMES,
    POI_FEATURE_NAMES,
    SUPPORT_LOGIT_NAMES,
    CityMemory,
)
from .policy import (
    ACTION_FEATURE_NAMES,
    ROLE_NAMES,
    ZeroHATPolicy,
    masked_cross_entropy,
    option_entropy,
)
from .public_context_features import load_public_context_features, parse_group_profile_specs


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(x) for x in traj.get(key, [])]


def _valid_len(traj: Mapping[str, Any]) -> int:
    return min(
        len(traj.get("macro_ids", [])),
        len(traj.get("micro_ids", [])),
        len(traj.get("cat_ids", [])),
        len(traj.get("abs_time_ids", [])),
        len(traj.get("gap_ids", [])),
    )


def _mode_recent_tiebreak(values: Sequence[int]) -> Optional[int]:
    if not values:
        return None
    counts: Dict[int, int] = {}
    for value in values:
        counts[int(value)] = counts.get(int(value), 0) + 1
    best_count = max(counts.values())
    best = {poi for poi, count in counts.items() if count == best_count}
    for value in reversed(values):
        if int(value) in best:
            return int(value)
    return int(values[-1])


def _target_role_exact(
    prefix_micro: Sequence[int],
    prefix_macro: Sequence[int],
    prefix_cat: Sequence[int],
    target: int,
    target_macro: int,
    target_cat: int,
) -> int:
    target = int(target)
    key = (int(target_macro), int(target_cat))
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    for poi, macro, cat in zip(prefix_micro, prefix_macro, prefix_cat):
        poi_i = int(poi)
        k = (int(macro), int(cat))
        by_cellcat.setdefault(k, []).append(poi_i)
        by_cat.setdefault(int(cat), []).append(poi_i)
        anchor.setdefault(k, poi_i)
    cellcat_values = by_cellcat.get(key, [])
    cat_values = by_cat.get(int(target_cat), [])
    if cellcat_values:
        if int(cellcat_values[-1]) == target:
            return ROLE_NAMES.index("recent_cellcat")
        freq = _mode_recent_tiebreak(cellcat_values)
        if freq == target:
            return ROLE_NAMES.index("freq_cellcat")
        if anchor.get(key) == target:
            return ROLE_NAMES.index("anchor_cellcat")
    if cat_values:
        if int(cat_values[-1]) == target:
            return ROLE_NAMES.index("recent_cat")
        freq = _mode_recent_tiebreak(cat_values)
        if freq == target:
            return ROLE_NAMES.index("freq_cat")
    return ROLE_NAMES.index("keep")


def _target_role_structure(
    prefix_micro: Sequence[int],
    prefix_macro: Sequence[int],
    prefix_cat: Sequence[int],
    target: int,
    target_macro: int,
    target_cat: int,
) -> int:
    target = int(target)
    key = (int(target_macro), int(target_cat))
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    for poi, macro, cat in zip(prefix_micro, prefix_macro, prefix_cat):
        poi_i = int(poi)
        k = (int(macro), int(cat))
        by_cellcat.setdefault(k, []).append(poi_i)
        by_cat.setdefault(int(cat), []).append(poi_i)
        anchor.setdefault(k, poi_i)
    cellcat_values = by_cellcat.get(key, [])
    cat_values = by_cat.get(int(target_cat), [])
    is_previous = bool(prefix_micro and int(prefix_micro[-1]) == target)
    cellcat_count = sum(1 for poi in cellcat_values if int(poi) == target)
    cat_count = sum(1 for poi in cat_values if int(poi) == target)

    if cellcat_values:
        if is_previous and int(cellcat_values[-1]) == target:
            return ROLE_NAMES.index("recent_cellcat")
        freq = _mode_recent_tiebreak(cellcat_values)
        if cellcat_count >= 2 and freq == target:
            return ROLE_NAMES.index("freq_cellcat")
        if anchor.get(key) == target:
            return ROLE_NAMES.index("anchor_cellcat")
        if len(cellcat_values) >= 3:
            return ROLE_NAMES.index("freq_cellcat")
        if len(cellcat_values) >= 2:
            return ROLE_NAMES.index("anchor_cellcat")
        return ROLE_NAMES.index("recent_cellcat")

    if cat_values:
        freq = _mode_recent_tiebreak(cat_values)
        if cat_count >= 2 and freq == target:
            return ROLE_NAMES.index("freq_cat")
        if len(cat_values) >= 6:
            return ROLE_NAMES.index("freq_cat")
        if len(cat_values) >= 4:
            return ROLE_NAMES.index("recent_cat")
    return ROLE_NAMES.index("keep")


def _target_role(
    prefix_micro: Sequence[int],
    prefix_macro: Sequence[int],
    prefix_cat: Sequence[int],
    target: int,
    target_macro: int,
    target_cat: int,
    role_label_mode: str,
) -> int:
    if str(role_label_mode) == "exact":
        return _target_role_exact(
            prefix_micro, prefix_macro, prefix_cat, target, target_macro, target_cat
        )
    if str(role_label_mode) == "structure":
        return _target_role_structure(
            prefix_micro, prefix_macro, prefix_cat, target, target_macro, target_cat
        )
    raise ValueError(f"Unsupported role_label_mode={role_label_mode!r}")


def _structure_prior_scores(
    memory: CityMemory,
    candidates: Sequence[int],
    prefix_micro: Sequence[int],
    prefix_macro: Sequence[int],
    prefix_cat: Sequence[int],
    intent_category: Optional[int],
) -> List[float]:
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    for poi, macro, cat in zip(prefix_micro, prefix_macro, prefix_cat):
        poi_i = int(poi)
        macro_i = int(macro)
        cat_i = int(cat)
        key = (macro_i, cat_i)
        by_cellcat.setdefault(key, []).append(poi_i)
        by_cat.setdefault(cat_i, []).append(poi_i)
        anchor.setdefault(key, poi_i)

    out: List[float] = []
    for pid in candidates:
        pid_i = int(pid)
        macro_i = memory.macro_of(pid_i)
        cat_i = memory.category_of(pid_i)
        key = (macro_i, cat_i)
        cellcat_values = by_cellcat.get(key, [])
        cat_values = by_cat.get(cat_i, [])
        score = 0.0
        if cellcat_values:
            score += 1.50 * float(int(cellcat_values[-1]) == pid_i)
            score += 1.20 * float(_mode_recent_tiebreak(cellcat_values) == pid_i)
            score += 1.00 * float(anchor.get(key) == pid_i)
            score += min(1.0, math.log1p(float(len(cellcat_values))) / 2.0)
        if cat_values:
            score += 0.55 * float(int(cat_values[-1]) == pid_i)
            score += 0.40 * float(_mode_recent_tiebreak(cat_values) == pid_i)
            score += 0.20 * min(1.0, math.log1p(float(len(cat_values))) / 3.0)
        if (
            intent_category is not None
            and int(intent_category) > 0
            and cat_i == int(intent_category)
        ):
            score += 0.25
        out.append(float(score))
    return out


def _last_seen_inv(values: Sequence[int], target: int) -> float:
    target = int(target)
    for offset, value in enumerate(reversed(values), start=1):
        if int(value) == target:
            return 1.0 / float(offset)
    return 0.0


def _candidate_action_features(
    memory: CityMemory,
    candidates: Sequence[int],
    prefix_micro: Sequence[int],
    prefix_macro: Sequence[int],
    prefix_cat: Sequence[int],
    intent_category: Optional[int],
) -> List[List[float]]:
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    visit_counts: Dict[int, int] = {}
    for poi, macro, cat in zip(prefix_micro, prefix_macro, prefix_cat):
        poi_i = int(poi)
        macro_i = int(macro)
        cat_i = int(cat)
        key = (macro_i, cat_i)
        by_cellcat.setdefault(key, []).append(poi_i)
        by_cat.setdefault(cat_i, []).append(poi_i)
        anchor.setdefault(key, poi_i)
        visit_counts[poi_i] = visit_counts.get(poi_i, 0) + 1

    previous_poi = int(prefix_micro[-1]) if prefix_micro else None
    out: List[List[float]] = []
    for pid in candidates:
        pid_i = int(pid)
        macro_i = memory.macro_of(pid_i)
        cat_i = memory.category_of(pid_i)
        key = (macro_i, cat_i)
        cellcat_values = by_cellcat.get(key, [])
        cat_values = by_cat.get(cat_i, [])
        freq_cellcat = _mode_recent_tiebreak(cellcat_values)
        freq_cat = _mode_recent_tiebreak(cat_values)
        values = [
            float(bool(cellcat_values) and int(cellcat_values[-1]) == pid_i),
            float(freq_cellcat is not None and int(freq_cellcat) == pid_i),
            float(anchor.get(key) == pid_i),
            float(bool(cat_values) and int(cat_values[-1]) == pid_i),
            float(freq_cat is not None and int(freq_cat) == pid_i),
            min(1.0, math.log1p(float(len(cellcat_values))) / 3.0),
            min(1.0, math.log1p(float(len(cat_values))) / 5.0),
            min(1.0, math.log1p(float(visit_counts.get(pid_i, 0))) / 3.0),
            _last_seen_inv(prefix_micro, pid_i),
            float(previous_poi is not None and int(previous_poi) == pid_i),
            float(
                intent_category is not None
                and int(intent_category) > 0
                and cat_i == int(intent_category)
            ),
            float(pid_i in visit_counts),
        ]
        if len(values) != len(ACTION_FEATURE_NAMES):
            raise RuntimeError("candidate action feature length mismatch")
        out.append(values)
    return out


def _load_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return dict(data)


def _max_ids_from_data(
    data_root: Path, cities: Sequence[str], splits: Sequence[str]
) -> Dict[str, int]:
    out = {"cat": 256, "time": 128, "gap": 64}
    for city in cities:
        vocab_path = Path(data_root) / city.lower() / "vocab.pkl"
        has_vocab_sizes = False
        if vocab_path.exists():
            vocab = load_pickle(vocab_path)
            cat_size = int(vocab.get("cat_vocab_size", 0))
            time_size = int(vocab.get("abs_time_vocab_size", 0))
            gap_size = int(vocab.get("gap_vocab_size", 0))
            has_vocab_sizes = cat_size > 0 and time_size > 0 and gap_size > 0
            out["cat"] = max(out["cat"], cat_size + 8)
            out["time"] = max(out["time"], time_size + 8)
            out["gap"] = max(out["gap"], gap_size + 8)
        if has_vocab_sizes:
            continue
        for split in splits:
            path = Path(data_root) / city.lower() / f"{split}.pkl"
            if not path.exists():
                continue
            for traj in load_pickle(path)[:2000]:
                for key, dst in [("cat_ids", "cat"), ("abs_time_ids", "time"), ("gap_ids", "gap")]:
                    vals = [int(x) for x in traj.get(key, [])]
                    if vals:
                        out[dst] = max(out[dst], max(vals) + 8)
    return out


class ZeroHATEventDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        memories: Mapping[str, CityMemory],
        max_len: int,
        k_total: int,
        city_contexts: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> None:
        self.rows = list(rows)
        self.memories = dict(memories)
        self.max_len = int(max_len)
        self.k_total = int(k_total)
        self.city_contexts = {
            str(city).lower(): [float(v) for v in values]
            for city, values in dict(city_contexts or {}).items()
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[int(idx)]
        memory = self.memories[row["city"]]
        prefix = memory.event_tensors(
            row["prefix_micro"],
            row["prefix_macro"],
            row["prefix_cat"],
            row["prefix_time"],
            row["prefix_gap"],
            self.max_len,
        )
        candidates = [int(pid) for pid in row["candidates"]]
        pad = self.k_total - len(candidates)
        cand_poi = [memory.poi_features(pid) for pid in candidates] + [
            [0.0] * len(POI_FEATURE_NAMES) for _ in range(pad)
        ]
        pair = memory.pair_features(
            candidates,
            previous_poi=row["previous_poi"],
            previous_macro=row["previous_macro"],
            intent_category=row["target_cat"],
            abs_time_id=row["target_time"],
            gap_id=row["target_gap"],
            visited_pois=row["visited"],
        ) + [[0.0] * len(PAIR_FEATURE_NAMES) for _ in range(pad)]
        structure_prior = _structure_prior_scores(
            memory,
            candidates,
            row["prefix_micro"],
            row["prefix_macro"],
            row["prefix_cat"],
            row["target_cat"],
        ) + [0.0 for _ in range(pad)]
        candidate_action_features = _candidate_action_features(
            memory,
            candidates,
            row["prefix_micro"],
            row["prefix_macro"],
            row["prefix_cat"],
            row["target_cat"],
        ) + [[0.0] * len(ACTION_FEATURE_NAMES) for _ in range(pad)]
        candidate_macro = [memory.macro_of(pid) for pid in candidates] + [0 for _ in range(pad)]
        cell_target = -1
        for cidx, macro in enumerate(candidate_macro[: len(candidates)]):
            if int(macro) == int(row["target_macro"]):
                cell_target = cidx
                break
        out: Dict[str, Any] = {
            **prefix,
            "candidate_poi_features": torch.tensor(cand_poi, dtype=torch.float32),
            "pair_features": torch.tensor(pair, dtype=torch.float32),
            "structure_prior_features": torch.tensor(structure_prior, dtype=torch.float32),
            "candidate_action_features": torch.tensor(
                candidate_action_features, dtype=torch.float32
            ),
            "city_law_features": torch.tensor(memory.law_profile_features(), dtype=torch.float32),
            "candidate_mask": torch.tensor(
                [True] * len(candidates) + [False] * pad, dtype=torch.bool
            ),
            "target_idx": torch.tensor(int(row["target_idx"]), dtype=torch.long),
            "cell_target_idx": torch.tensor(int(cell_target), dtype=torch.long),
            "target_cat": torch.tensor(int(row["target_cat"]), dtype=torch.long),
            "target_time": torch.tensor(int(row["target_time"]), dtype=torch.long),
            "target_gap": torch.tensor(int(row["target_gap"]), dtype=torch.long),
            "target_repeat": torch.tensor(float(row["target_repeat"]), dtype=torch.float32),
            "target_role": torch.tensor(int(row.get("target_role", 0)), dtype=torch.long),
        }
        if self.city_contexts:
            out["city_context_features"] = torch.tensor(
                self.city_contexts.get(str(row["city"]).lower(), []),
                dtype=torch.float32,
            )
        return out


def _collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    keys = list(batch[0].keys())
    return {key: torch.stack([item[key] for item in batch], dim=0) for key in keys}


def collect_rows(
    city: str,
    data_root: Path,
    env: Mapping[str, Any],
    split: str,
    max_events: int,
    k_total: int,
    max_len: int,
    firewall: Firewall,
    candidate_mode: str = "current",
    partial_label_training: bool = False,
    role_label_mode: str = "exact",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    city = city.lower()
    path = Path(data_root) / city / f"{split}.pkl"
    firewall.record(path, city, "hat", split=split)
    trajs = load_pickle(path)
    total = 0
    missed = 0
    rows: List[Dict[str, Any]] = []
    next_progress = 50000
    for traj in trajs:
        n = _valid_len(traj)
        micro = _seq(traj, "micro_ids")[:n]
        macro = _seq(traj, "macro_ids")[:n]
        cat = _seq(traj, "cat_ids")[:n]
        times = _seq(traj, "abs_time_ids")[:n]
        gaps = _seq(traj, "gap_ids")[:n]
        visited: List[int] = []
        for i in range(1, n):
            target = int(micro[i])
            if target < SPECIAL_OFFSET:
                continue
            candidates, _ = candidates_for_mode(
                env,
                candidate_mode=str(candidate_mode),
                previous_poi=int(micro[i - 1]),
                previous_macro=int(macro[i - 1]),
                intent_category=int(cat[i]),
                visited_pois=visited,
                k_total=int(k_total),
            )
            total += 1
            if total >= next_progress:
                print(
                    f"[ZeroHAT collect] {city}/{split}: events={total} examples={len(rows)} "
                    f"miss={missed / max(1, total):.4f}",
                    flush=True,
                )
                next_progress += 50000
            target_idx = int(candidates.index(target)) if target in candidates else -1
            if target in candidates:
                pass
            else:
                missed += 1
            if target_idx >= 0 or bool(partial_label_training):
                prefix_start = max(0, i - int(max_len))
                rows.append(
                    {
                        "city": city,
                        "prefix_micro": micro[prefix_start:i],
                        "prefix_macro": macro[prefix_start:i],
                        "prefix_cat": cat[prefix_start:i],
                        "prefix_time": times[prefix_start:i],
                        "prefix_gap": gaps[prefix_start:i],
                        "previous_poi": int(micro[i - 1]),
                        "previous_macro": int(macro[i - 1]),
                        "visited": list(visited),
                        "candidates": [int(pid) for pid in candidates],
                        "target_idx": int(target_idx),
                        "target_micro": int(target),
                        "target_macro": int(macro[i]),
                        "target_cat": int(cat[i]),
                        "target_time": int(times[i]),
                        "target_gap": int(gaps[i]),
                        "target_repeat": int(target in set(visited)),
                        "target_role": _target_role(
                            micro[prefix_start:i],
                            macro[prefix_start:i],
                            cat[prefix_start:i],
                            target,
                            macro[i],
                            cat[i],
                            role_label_mode,
                        ),
                    }
                )
            visited.append(int(micro[i - 1]))
            if max_events and total >= int(max_events):
                print(
                    f"[ZeroHAT collect] {city}/{split}: done events={total} examples={len(rows)} "
                    f"miss={missed / max(1, total):.4f}",
                    flush=True,
                )
                return rows, _collection_row(city, split, total, missed, rows)
    print(
        f"[ZeroHAT collect] {city}/{split}: done events={total} examples={len(rows)} "
        f"miss={missed / max(1, total):.4f}",
        flush=True,
    )
    return rows, _collection_row(city, split, total, missed, rows)


def _collection_row(
    city: str, split: str, total: int, missed: int, rows: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    return {
        "city": city.lower(),
        "split": split,
        "events_seen": int(total),
        "examples": int(len(rows)),
        "candidate_miss_rate": float(missed / max(1, total)),
        "average_candidates": float(
            sum(len(row["candidates"]) for row in rows) / max(1, len(rows))
        ),
    }


def _to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _run_eval(model: ZeroHATPolicy, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    poi_total = 0
    cell_total = 0
    poi_loss_sum = 0.0
    poi_hits = {1: 0, 5: 0, 10: 0, 32: 0}
    cell_hits = {1: 0, 5: 0, 10: 0, 32: 0}
    cat_correct = 0
    time_correct = 0
    gap_correct = 0
    repeat_correct = 0
    role_correct = 0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(batch)
            batch_n = int(batch["target_idx"].size(0))
            total += batch_n

            poi_valid = batch["target_idx"] >= 0
            if torch.any(poi_valid):
                loss = F.cross_entropy(
                    out["poi_logits"][poi_valid], batch["target_idx"][poi_valid], reduction="sum"
                )
                poi_loss_sum += float(loss.detach().cpu())
                poi_total += int(poi_valid.sum().detach().cpu())
                order = torch.argsort(out["poi_logits"][poi_valid], dim=1, descending=True)
                target = batch["target_idx"][poi_valid][:, None]
                for k in poi_hits:
                    poi_hits[k] += int(
                        torch.any(order[:, : min(k, order.size(1))] == target, dim=1)
                        .sum()
                        .detach()
                        .cpu()
                    )

            cell_valid = batch["cell_target_idx"] >= 0
            if torch.any(cell_valid):
                cell_total += int(cell_valid.sum().detach().cpu())
                cell_order = torch.argsort(
                    out["cell_candidate_logits"][cell_valid], dim=1, descending=True
                )
                cell_target = batch["cell_target_idx"][cell_valid][:, None]
                for k in cell_hits:
                    cell_hits[k] += int(
                        torch.any(cell_order[:, : min(k, cell_order.size(1))] == cell_target, dim=1)
                        .sum()
                        .detach()
                        .cpu()
                    )

            cat_correct += int(
                (out["cat_logits"].argmax(dim=1) == batch["target_cat"]).sum().detach().cpu()
            )
            time_correct += int(
                (out["time_logits"].argmax(dim=1) == batch["target_time"]).sum().detach().cpu()
            )
            gap_correct += int(
                (out["gap_logits"].argmax(dim=1) == batch["target_gap"]).sum().detach().cpu()
            )
            repeat_pred = (torch.sigmoid(out["repeat_logits"]) >= 0.5).float()
            repeat_correct += int((repeat_pred == batch["target_repeat"]).sum().detach().cpu())
            role_correct += int(
                (out["role_logits"].argmax(dim=1) == batch["target_role"]).sum().detach().cpu()
            )
    row = {
        "examples": float(total),
        "poi_examples": float(poi_total),
        "cell_examples": float(cell_total),
        "loss": float(poi_loss_sum / max(1, poi_total)),
        "poi_loss": float(poi_loss_sum / max(1, poi_total)),
        "poi_candidate_hit_rate": float(poi_total / max(1, total)),
        "cell_candidate_hit_rate": float(cell_total / max(1, total)),
        "cat_acc": float(cat_correct / max(1, total)),
        "time_acc": float(time_correct / max(1, total)),
        "gap_acc": float(gap_correct / max(1, total)),
        "repeat_acc": float(repeat_correct / max(1, total)),
        "role_acc": float(role_correct / max(1, total)),
    }
    for k, value in poi_hits.items():
        row[f"top{k}"] = float(value / max(1, poi_total))
        row[f"poi_top{k}"] = float(value / max(1, poi_total))
        row[f"poi_uncond_top{k}"] = float(value / max(1, total))
    for k, value in cell_hits.items():
        row[f"cell_top{k}"] = float(value / max(1, cell_total))
        row[f"cell_uncond_top{k}"] = float(value / max(1, total))
    return row


def train_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = _load_config(args.config)
    for section in ["data", "model", "training", "loss"]:
        setattr(
            args,
            section,
            {**cfg.get(section, {}), **getattr(args, section, {})}
            if hasattr(args, section)
            else cfg.get(section, {}),
        )
    source_cities = [
        str(c).lower()
        for c in (args.source_cities or cfg.get("source_cities", ["atl", "bos", "sea"]))
    ]
    target_cities = [
        str(c).lower() for c in (args.target_cities or cfg.get("target_cities", ["ord", "lax"]))
    ]
    support_mode = args.support_mode or cfg.get("support_mode", "popularity_cell_flow")
    candidate_mode = str(
        args.candidate_mode or cfg.get("candidate", {}).get("candidate_mode", "current")
    )
    partial_label_training = bool(
        args.partial_label_training or cfg.get("training", {}).get("partial_label_training", False)
    )
    data_root = Path(args.data_root or cfg.get("data_root", "data/processed"))
    support_root = Path(args.support_root or cfg.get("support_root", "data/supports"))
    out_dir = ensure_dir(Path(args.out_dir or cfg.get("out_dir", "runs/zerohat")))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    train_split = str(cfg.get("train_split", args.train_split))
    eval_split = str(cfg.get("eval_split", args.eval_split))
    max_len = int(args.max_len or cfg.get("model", {}).get("max_len", 64))
    k_total = int(args.k_total or cfg.get("candidate", {}).get("k_total", 256))
    max_train = int(
        args.max_train_events_per_city
        or cfg.get("training", {}).get("max_train_events_per_city", 20000)
    )
    max_eval = int(
        args.max_eval_events_per_city
        or cfg.get("training", {}).get("max_eval_events_per_city", 5000)
    )
    context_cfg = cfg.get("city_context", {})
    context_specs = parse_group_profile_specs(
        args.city_context_profile_jsons or context_cfg.get("profile_jsons", [])
    )
    city_context_feature_names: List[str] = []
    city_contexts: Dict[str, List[float]] = {}
    if context_specs:
        city_context_feature_names, city_contexts = load_public_context_features(
            context_specs,
            sorted(set(source_cities + target_cities)),
        )
        print(
            f"[ZeroHAT train] loaded public city context dim={len(city_context_feature_names)} "
            f"groups={sorted(context_specs)}",
            flush=True,
        )

    firewall = Firewall("train", observed=source_cities, unobserved=target_cities)
    envs: Dict[str, Mapping[str, Any]] = {}
    memories: Dict[str, CityMemory] = {}
    for city in source_cities:
        env_path = support_root / support_mode / city / "city_environment.pkl"
        firewall.record(env_path, city, "environment")
        env = load_support_environment(support_root, support_mode, city)
        metadata = env.get("metadata", {})
        if bool(metadata.get("paper_facing", False)) and (
            bool(metadata.get("uses_poi_transition_support", False))
            or bool(metadata.get("uses_cell_to_poi_transition_support", False))
        ):
            raise RuntimeError(f"{support_mode}/{city} contains forbidden transition support")
        envs[city] = env
        memories[city] = CityMemory.from_env(env)

    t0 = time.perf_counter()
    train_rows: List[Dict[str, Any]] = []
    train_collection: List[Dict[str, Any]] = []
    eval_rows_by_city: Dict[str, List[Dict[str, Any]]] = {}
    eval_collection: List[Dict[str, Any]] = []
    for city in source_cities:
        rows, summary = collect_rows(
            city,
            data_root,
            envs[city],
            train_split,
            max_train,
            k_total,
            max_len,
            firewall,
            candidate_mode,
            partial_label_training=partial_label_training,
            role_label_mode=str(args.role_label_mode or "exact"),
        )
        train_rows.extend(rows)
        train_collection.append(summary)
        ev_rows, ev_summary = collect_rows(
            city,
            data_root,
            envs[city],
            eval_split,
            max_eval,
            k_total,
            max_len,
            firewall,
            candidate_mode,
            partial_label_training=partial_label_training,
            role_label_mode=str(args.role_label_mode or "exact"),
        )
        eval_rows_by_city[city] = ev_rows
        eval_collection.append(ev_summary)
        print(
            f"[ZeroHAT train] collected {city}: train={summary['examples']} "
            f"eval={ev_summary['examples']} miss={summary['candidate_miss_rate']:.4f}",
            flush=True,
        )

    max_ids = _max_ids_from_data(data_root, source_cities, [train_split, eval_split])
    model_cfg = cfg.get("model", {})
    model = ZeroHATPolicy(
        d_model=int(args.d_model or model_cfg.get("d_model", 128)),
        n_layers=int(args.n_layers or model_cfg.get("n_layers", 4)),
        dropout=float(args.dropout if args.dropout is not None else model_cfg.get("dropout", 0.1)),
        num_options=int(args.num_options or model_cfg.get("num_options", 8)),
        max_cat_id=max_ids["cat"],
        max_time_id=max_ids["time"],
        max_gap_id=max_ids["gap"],
        law_energy_mode=str(
            args.law_energy_mode or model_cfg.get("law_energy_mode", "support_fusion")
        ),
        law_energy_scale=float(
            args.law_energy_scale
            if args.law_energy_scale is not None
            else model_cfg.get("law_energy_scale", 1.0)
        ),
        law_distance_d0=float(
            args.law_distance_d0
            if args.law_distance_d0 is not None
            else model_cfg.get("law_distance_d0", 1.0e-3)
        ),
        num_roles=len(ROLE_NAMES),
        transition_prior_mode=str(
            args.transition_prior_mode or model_cfg.get("transition_prior_mode", "none")
        ),
        transition_prior_scale=float(
            args.transition_prior_scale
            if args.transition_prior_scale is not None
            else model_cfg.get("transition_prior_scale", 0.0)
        ),
        transition_prior_normalize=(
            False
            if bool(args.no_transition_prior_normalize)
            else bool(model_cfg.get("transition_prior_normalize", True))
        ),
        transition_alpha_mode=str(
            args.transition_alpha_mode or model_cfg.get("transition_alpha_mode", "fixed")
        ),
        transition_alpha_init=float(
            args.transition_alpha_init
            if args.transition_alpha_init is not None
            else model_cfg.get("transition_alpha_init", -2.0)
        ),
        structure_prior_mode=str(
            args.structure_prior_mode or model_cfg.get("structure_prior_mode", "none")
        ),
        structure_prior_scale=float(
            args.structure_prior_scale
            if args.structure_prior_scale is not None
            else model_cfg.get("structure_prior_scale", 0.0)
        ),
        structure_alpha_mode=str(
            args.structure_alpha_mode or model_cfg.get("structure_alpha_mode", "fixed")
        ),
        structure_alpha_init=float(
            args.structure_alpha_init
            if args.structure_alpha_init is not None
            else model_cfg.get("structure_alpha_init", -2.0)
        ),
        action_prior_mode=str(args.action_prior_mode or model_cfg.get("action_prior_mode", "none")),
        action_prior_scale=float(
            args.action_prior_scale
            if args.action_prior_scale is not None
            else model_cfg.get("action_prior_scale", 0.0)
        ),
        action_alpha_mode=str(
            args.action_alpha_mode or model_cfg.get("action_alpha_mode", "fixed")
        ),
        action_alpha_init=float(
            args.action_alpha_init
            if args.action_alpha_init is not None
            else model_cfg.get("action_alpha_init", -2.0)
        ),
        city_context_dim=len(city_context_feature_names),
        city_context_mode=str(
            args.city_context_mode
            or model_cfg.get(
                "city_context_mode", context_cfg.get("mode", "add" if context_specs else "none")
            )
        ),
        encoder_backend=str(model_cfg.get("backbone_backend", "auto")),
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device)
    train_ds = ZeroHATEventDataset(
        train_rows,
        memories,
        max_len=max_len,
        k_total=k_total,
        city_contexts=city_contexts,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size or cfg.get("training", {}).get("batch_size", 128)),
        shuffle=True,
        num_workers=int(args.num_workers or cfg.get("training", {}).get("num_workers", 0)),
        collate_fn=_collate,
    )
    eval_loaders = {
        city: DataLoader(
            ZeroHATEventDataset(
                rows, memories, max_len=max_len, k_total=k_total, city_contexts=city_contexts
            ),
            batch_size=int(args.batch_size or cfg.get("training", {}).get("batch_size", 128)),
            shuffle=False,
            num_workers=0,
            collate_fn=_collate,
        )
        for city, rows in eval_rows_by_city.items()
    }
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr or cfg.get("training", {}).get("lr", 3e-4)),
        weight_decay=float(
            args.weight_decay
            if args.weight_decay is not None
            else cfg.get("training", {}).get("weight_decay", 1e-4)
        ),
    )
    loss_cfg = cfg.get("loss", {})
    weights = {
        "cat": float(loss_cfg.get("lambda_cat", 0.2)),
        "gap": float(loss_cfg.get("lambda_gap", 0.2)),
        "time": float(loss_cfg.get("lambda_time", 0.2)),
        "cell": float(loss_cfg.get("lambda_cell", 0.3)),
        "repeat": float(loss_cfg.get("lambda_repeat", 0.1)),
        "option": float(loss_cfg.get("lambda_option", 0.01)),
        "law_kl": float(
            args.lambda_law_kl
            if args.lambda_law_kl is not None
            else loss_cfg.get("lambda_law_kl", 0.0)
        ),
        "role": float(
            args.lambda_role if args.lambda_role is not None else loss_cfg.get("lambda_role", 0.0)
        ),
    }
    role_counts = torch.bincount(
        torch.tensor([int(row.get("target_role", 0)) for row in train_rows], dtype=torch.long),
        minlength=len(ROLE_NAMES),
    ).float()
    role_weights = torch.zeros_like(role_counts)
    present_roles = role_counts > 0
    if bool(present_roles.any()):
        role_weights[present_roles] = role_counts[present_roles].sum() / (
            role_counts[present_roles].clamp_min(1.0) * float(int(present_roles.sum().item()))
        )
        role_weights[present_roles] = role_weights[present_roles].clamp(
            min=0.25, max=float(args.role_class_weight_max)
        )
    role_weights = role_weights.to(device)
    best = float("inf")
    history: List[Dict[str, Any]] = []
    epochs = int(args.epochs or cfg.get("training", {}).get("epochs", 10))
    use_amp = bool(cfg.get("training", {}).get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    for epoch in range(epochs):
        model.train()
        losses: List[float] = []
        support_weight_sum = torch.zeros(len(SUPPORT_LOGIT_NAMES), dtype=torch.float64)
        support_weight_n = 0
        transition_alpha_sum = 0.0
        transition_alpha_n = 0
        structure_alpha_sum = 0.0
        structure_alpha_n = 0
        action_alpha_sum = 0.0
        action_alpha_n = 0
        for batch in train_loader:
            batch = _to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(batch)
                loss = masked_cross_entropy(out["poi_logits"], batch["target_idx"])
                loss = loss + weights["cat"] * masked_cross_entropy(
                    out["cat_logits"], batch["target_cat"]
                )
                loss = loss + weights["time"] * masked_cross_entropy(
                    out["time_logits"], batch["target_time"]
                )
                loss = loss + weights["gap"] * masked_cross_entropy(
                    out["gap_logits"], batch["target_gap"]
                )
                loss = loss + weights["cell"] * masked_cross_entropy(
                    out["cell_candidate_logits"], batch["cell_target_idx"]
                )
                loss = loss + weights["repeat"] * F.binary_cross_entropy_with_logits(
                    out["repeat_logits"], batch["target_repeat"]
                )
                if weights["role"] > 0.0:
                    loss = loss + weights["role"] * F.cross_entropy(
                        out["role_logits"], batch["target_role"], weight=role_weights
                    )
                loss = loss - weights["option"] * option_entropy(out["option_probs"])
                if weights["law_kl"] > 0.0:
                    prior_prob = F.softmax(out["law_prior_logits"].detach(), dim=-1)
                    model_log_prob = F.log_softmax(out["poi_logits"], dim=-1)
                    law_kl = F.kl_div(model_log_prob, prior_prob, reduction="batchmean")
                    loss = loss + weights["law_kl"] * law_kl
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg.get("training", {}).get("grad_clip", 1.0))
            )
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            support_weight_sum += out["support_weights"].detach().double().sum(dim=0).cpu()
            support_weight_n += int(out["support_weights"].size(0))
            transition_alpha_sum += float(out["transition_alpha"].detach().float().sum().cpu())
            transition_alpha_n += int(out["transition_alpha"].numel())
            structure_alpha_sum += float(out["structure_alpha"].detach().float().sum().cpu())
            structure_alpha_n += int(out["structure_alpha"].numel())
            action_alpha_sum += float(out["action_alpha"].detach().float().sum().cpu())
            action_alpha_n += int(out["action_alpha"].numel())
        city_eval = []
        for city, loader in eval_loaders.items():
            city_eval.append({"city": city, **_run_eval(model, loader, device)})
        eval_loss = sum(row["loss"] for row in city_eval) / max(1, len(city_eval))
        support_mean = (support_weight_sum / max(1, support_weight_n)).tolist()
        row = {
            "epoch": epoch + 1,
            "train_loss": float(sum(losses) / max(1, len(losses))),
            "eval_loss": float(eval_loss),
            "city_eval": city_eval,
            "support_weight_mean": {
                name: float(value) for name, value in zip(SUPPORT_LOGIT_NAMES, support_mean)
            },
            "transition_alpha_mean": float(transition_alpha_sum / max(1, transition_alpha_n)),
            "structure_alpha_mean": float(structure_alpha_sum / max(1, structure_alpha_n)),
            "action_alpha_mean": float(action_alpha_sum / max(1, action_alpha_n)),
        }
        history.append(row)
        print(
            f"[ZeroHAT train] epoch={epoch + 1} train_loss={row['train_loss']:.4f} "
            f"eval_loss={row['eval_loss']:.4f} backend={model.backend}",
            flush=True,
        )
        ckpt = {
            "schema": "zerohat_checkpoint_v1",
            "state_dict": model.state_dict(),
            "model_config": {
                "d_model": model.d_model,
                "n_layers": int(args.n_layers or model_cfg.get("n_layers", 4)),
                "dropout": float(
                    args.dropout if args.dropout is not None else model_cfg.get("dropout", 0.1)
                ),
                "num_options": model.num_options,
                "law_energy_mode": model.law_energy_mode,
                "law_energy_scale": model.law_energy_scale,
                "law_distance_d0": model.law_distance_d0,
                "num_roles": model.num_roles,
                "transition_prior_mode": model.transition_prior_mode,
                "transition_prior_scale": model.transition_prior_scale,
                "transition_prior_normalize": model.transition_prior_normalize,
                "transition_alpha_mode": model.transition_alpha_mode,
                "transition_alpha_init": model.transition_alpha_init,
                "structure_prior_mode": model.structure_prior_mode,
                "structure_prior_scale": model.structure_prior_scale,
                "structure_alpha_mode": model.structure_alpha_mode,
                "structure_alpha_init": model.structure_alpha_init,
                "action_prior_mode": model.action_prior_mode,
                "action_prior_scale": model.action_prior_scale,
                "action_alpha_mode": model.action_alpha_mode,
                "action_alpha_init": model.action_alpha_init,
                "city_context_dim": model.city_context_dim,
                "city_context_mode": model.city_context_mode,
                "backbone_backend": model.backend,
                "city_context_feature_names": city_context_feature_names,
                "role_label_mode": str(args.role_label_mode or "exact"),
                "max_cat_id": max_ids["cat"],
                "max_time_id": max_ids["time"],
                "max_gap_id": max_ids["gap"],
                "max_len": max_len,
                "k_total": k_total,
                "candidate_mode": candidate_mode,
                "partial_label_training": partial_label_training,
                "role_auxiliary": weights["role"] > 0.0,
            },
            "metadata": {
                "source_cities": source_cities,
                "target_cities": target_cities,
                "support_mode": support_mode,
                "candidate_mode": candidate_mode,
                "partial_label_training": partial_label_training,
                "support_root": str(support_root),
                "data_root": str(data_root),
                "backbone_backend": model.backend,
                "decoder": "dot_pointer_no_cross_attention",
                "transition_prior_mode": model.transition_prior_mode,
                "transition_prior_scale": model.transition_prior_scale,
                "transition_alpha_mode": model.transition_alpha_mode,
                "structure_prior_mode": model.structure_prior_mode,
                "structure_prior_scale": model.structure_prior_scale,
                "structure_alpha_mode": model.structure_alpha_mode,
                "action_prior_mode": model.action_prior_mode,
                "action_prior_scale": model.action_prior_scale,
                "action_alpha_mode": model.action_alpha_mode,
                "city_context_dim": model.city_context_dim,
                "city_context_mode": model.city_context_mode,
                "city_context_profile_jsons": {
                    group: str(path) for group, path in context_specs.items()
                },
                "city_context_feature_names": city_context_feature_names,
                "role_label_mode": str(args.role_label_mode or "exact"),
                "paper_facing": True,
                "uses_poi_transition_support": False,
                "uses_cell_to_poi_transition_support": False,
                "zero_shot_firewall": firewall.manifest(),
            },
        }
        torch.save(ckpt, out_dir / "last.pt")
        if eval_loss < best:
            best = eval_loss
            torch.save(ckpt, out_dir / "best.pt")
    source_eval = []
    for city, loader in eval_loaders.items():
        source_eval.append({"city": city, **_run_eval(model, loader, device)})
    summary = {
        "schema": "zerohat_training_summary_v1",
        "source_cities": source_cities,
        "target_cities": target_cities,
        "support_mode": support_mode,
        "candidate_mode": candidate_mode,
        "partial_label_training": partial_label_training,
        "device": str(device),
        "backbone_backend": model.backend,
        "decoder": "dot_pointer_no_cross_attention",
        "transition_prior_mode": model.transition_prior_mode,
        "transition_prior_scale": model.transition_prior_scale,
        "transition_prior_normalize": model.transition_prior_normalize,
        "transition_alpha_mode": model.transition_alpha_mode,
        "transition_alpha_init": model.transition_alpha_init,
        "structure_prior_mode": model.structure_prior_mode,
        "structure_prior_scale": model.structure_prior_scale,
        "structure_alpha_mode": model.structure_alpha_mode,
        "structure_alpha_init": model.structure_alpha_init,
        "action_prior_mode": model.action_prior_mode,
        "action_prior_scale": model.action_prior_scale,
        "action_alpha_mode": model.action_alpha_mode,
        "action_alpha_init": model.action_alpha_init,
        "city_context_dim": model.city_context_dim,
        "city_context_mode": model.city_context_mode,
        "city_context_profile_jsons": {group: str(path) for group, path in context_specs.items()},
        "city_context_feature_names": city_context_feature_names,
        "feature_names": {
            "poi": POI_FEATURE_NAMES,
            "cell": CELL_FEATURE_NAMES,
            "pair": PAIR_FEATURE_NAMES,
            "support_logits": SUPPORT_LOGIT_NAMES,
            "law_profile": LAW_PROFILE_FEATURE_NAMES,
            "roles": ROLE_NAMES,
            "action": ACTION_FEATURE_NAMES,
            "city_context": city_context_feature_names,
        },
        "loss_weights": weights,
        "role_label_mode": str(args.role_label_mode or "exact"),
        "role_counts": {name: int(role_counts[idx].item()) for idx, name in enumerate(ROLE_NAMES)},
        "role_class_weights": {
            name: float(role_weights.detach().cpu()[idx].item())
            for idx, name in enumerate(ROLE_NAMES)
        },
        "train_collection": train_collection,
        "eval_collection": eval_collection,
        "history": history,
        "source_eval": source_eval,
        "elapsed_sec": float(time.perf_counter() - t0),
        "zero_shot_firewall": firewall.manifest(),
    }
    save_json(summary, out_dir / "training_summary.json")
    write_csv(source_eval, out_dir / "source_eval.csv")
    save_pickle(summary, out_dir / "training_summary.pkl")
    return summary


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ZeroHAT on source-city demonstrations.")
    parser.add_argument("--config")
    parser.add_argument("--source_cities", nargs="+")
    parser.add_argument("--target_cities", nargs="+")
    parser.add_argument("--data_root")
    parser.add_argument("--support_root")
    parser.add_argument("--support_mode")
    parser.add_argument("--out_dir")
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--eval_split", default="val")
    parser.add_argument("--max_train_events_per_city", type=int)
    parser.add_argument("--max_eval_events_per_city", type=int)
    parser.add_argument("--max_len", type=int)
    parser.add_argument("--k_total", type=int)
    parser.add_argument("--candidate_mode")
    parser.add_argument("--partial_label_training", action="store_true")
    parser.add_argument("--d_model", type=int)
    parser.add_argument("--n_layers", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--num_options", type=int)
    parser.add_argument("--law_energy_mode", choices=["support_fusion", "lace"])
    parser.add_argument("--law_energy_scale", type=float)
    parser.add_argument("--law_distance_d0", type=float)
    parser.add_argument("--lambda_law_kl", type=float)
    parser.add_argument("--lambda_role", type=float)
    parser.add_argument("--role_class_weight_max", type=float, default=8.0)
    parser.add_argument("--role_label_mode", choices=["exact", "structure"], default="exact")
    parser.add_argument(
        "--transition_prior_mode", choices=["none", "od_flow", "od_flow_cat", "role_transition"]
    )
    parser.add_argument("--transition_prior_scale", type=float)
    parser.add_argument("--no_transition_prior_normalize", action="store_true")
    parser.add_argument("--transition_alpha_mode", choices=["fixed", "learned"])
    parser.add_argument("--transition_alpha_init", type=float)
    parser.add_argument("--structure_prior_mode", choices=["none", "memory"])
    parser.add_argument("--structure_prior_scale", type=float)
    parser.add_argument("--structure_alpha_mode", choices=["fixed", "learned"])
    parser.add_argument("--structure_alpha_init", type=float)
    parser.add_argument("--action_prior_mode", choices=["none", "learned"])
    parser.add_argument("--action_prior_scale", type=float)
    parser.add_argument("--action_alpha_mode", choices=["fixed", "learned"])
    parser.add_argument("--action_alpha_init", type=float)
    parser.add_argument(
        "--city_context_profile_jsons",
        nargs="*",
        help="Public context specs such as census=path road=path osm=path.",
    )
    parser.add_argument("--city_context_mode", choices=["none", "add"])
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    train_from_args(argument_parser().parse_args())

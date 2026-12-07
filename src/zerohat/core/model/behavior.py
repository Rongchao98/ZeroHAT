from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ...utils import ensure_dir, load_pickle, save_json, save_pickle
from .trace_schema import GateState, _seq, _valid_len


ACTION_NAMES = [
    "keep",
    "recent_cellcat",
    "freq_cellcat",
    "anchor_cellcat",
    "recent_cat",
    "freq_cat",
]
ACTION_TO_INDEX = {name: idx for idx, name in enumerate(ACTION_NAMES)}
MEMORY_ACTIONS = set(ACTION_NAMES[1:])

FEATURE_NAMES = [
    "step_frac",
    "abs_time_scaled",
    "gap_scaled",
    "prefix_log",
    "unique_log",
    "cellcat_seen_share",
    "cat_seen_share",
    "recent_cellcat_share",
    "recent_cat_share",
]
for _action in ACTION_NAMES[1:]:
    FEATURE_NAMES.append(f"has_{_action}")
for _action in ACTION_NAMES[1:]:
    FEATURE_NAMES.append(f"{_action}_count_log")
for _action in ACTION_NAMES[1:]:
    FEATURE_NAMES.append(f"{_action}_last_seen_inv")
for _action in ACTION_NAMES[1:]:
    FEATURE_NAMES.append(f"{_action}_is_previous")


def _mode_recent_tiebreak(values: Sequence[int]) -> Optional[int]:
    if not values:
        return None
    counts = Counter(int(v) for v in values)
    best_count = max(counts.values())
    best = {poi for poi, count in counts.items() if count == best_count}
    for poi in reversed(values):
        if int(poi) in best:
            return int(poi)
    return int(values[-1])


def _candidate_map(state: GateState, macro: int, cat: int) -> Dict[str, int]:
    out: Dict[str, int] = {}
    key = (int(macro), int(cat))
    cellcat_values = state.by_cellcat.get(key, [])
    cat_values = state.by_cat.get(int(cat), [])
    if cellcat_values:
        out["recent_cellcat"] = int(cellcat_values[-1])
        freq = _mode_recent_tiebreak(cellcat_values)
        if freq is not None:
            out["freq_cellcat"] = int(freq)
    if key in state.anchor:
        out["anchor_cellcat"] = int(state.anchor[key])
    if cat_values:
        out["recent_cat"] = int(cat_values[-1])
        freq = _mode_recent_tiebreak(cat_values)
        if freq is not None:
            out["freq_cat"] = int(freq)
    return out


def _last_seen_inv(visited: Sequence[int], poi: Optional[int]) -> float:
    if poi is None:
        return 0.0
    target = int(poi)
    for offset, old in enumerate(reversed(visited), start=1):
        if int(old) == target:
            return 1.0 / float(offset)
    return 0.0


def _action_features(
    state: GateState,
    candidates_by_action: Mapping[str, int],
    *,
    target_macro: int,
    target_cat: int,
    abs_time: int,
    gap: int,
    step_idx: int,
    seq_len: int,
) -> List[float]:
    visited = state.visited
    counts = Counter(visited)
    prefix_len = len(visited)
    recent = visited[-8:]
    key = (int(target_macro), int(target_cat))
    cellcat_seen = len(state.by_cellcat.get(key, []))
    cat_seen = len(state.by_cat.get(int(target_cat), []))
    recent_cellcat = 0
    recent_cat = 0
    for old in recent:
        recent_cellcat += int(
            state.poi_macro.get(int(old)) == int(target_macro)
            and state.poi_cat.get(int(old)) == int(target_cat)
        )
        recent_cat += int(state.poi_cat.get(int(old)) == int(target_cat))

    vals: List[float] = [
        float(step_idx / max(1, seq_len - 1)),
        float(int(abs_time) / 255.0),
        float(int(gap) / 128.0),
        math.log1p(float(prefix_len)) / 5.0,
        math.log1p(float(len(counts))) / 5.0,
        float(cellcat_seen / max(1, prefix_len)),
        float(cat_seen / max(1, prefix_len)),
        float(recent_cellcat / max(1, len(recent))),
        float(recent_cat / max(1, len(recent))),
    ]
    for action in ACTION_NAMES[1:]:
        vals.append(float(action in candidates_by_action))
    for action in ACTION_NAMES[1:]:
        poi = candidates_by_action.get(action)
        vals.append(math.log1p(float(counts.get(int(poi), 0))) / 5.0 if poi is not None else 0.0)
    for action in ACTION_NAMES[1:]:
        vals.append(_last_seen_inv(visited, candidates_by_action.get(action)))
    for action in ACTION_NAMES[1:]:
        poi = candidates_by_action.get(action)
        vals.append(float(poi is not None and prefix_len > 0 and int(poi) == int(visited[-1])))
    return vals


def _label_exact_action(
    state: GateState,
    candidates_by_action: Mapping[str, int],
    target_macro: int,
    target_cat: int,
    true_poi: int,
) -> str:
    true_poi = int(true_poi)
    key = (int(target_macro), int(target_cat))
    cellcat_values = [int(v) for v in state.by_cellcat.get(key, [])]
    cat_values = [int(v) for v in state.by_cat.get(int(target_cat), [])]
    is_previous = bool(state.visited and int(state.visited[-1]) == true_poi)
    cellcat_count = sum(1 for v in cellcat_values if int(v) == true_poi)
    cat_count = sum(1 for v in cat_values if int(v) == true_poi)
    if is_previous and candidates_by_action.get("recent_cellcat") == true_poi:
        return "recent_cellcat"
    if cellcat_count >= 2 and candidates_by_action.get("freq_cellcat") == true_poi:
        return "freq_cellcat"
    if candidates_by_action.get("anchor_cellcat") == true_poi:
        return "anchor_cellcat"
    if candidates_by_action.get("recent_cellcat") == true_poi:
        return "recent_cellcat"
    if candidates_by_action.get("recent_cat") == true_poi:
        return "recent_cat"
    if cat_count >= 2 and candidates_by_action.get("freq_cat") == true_poi:
        return "freq_cat"
    if candidates_by_action.get("freq_cat") == true_poi:
        return "freq_cat"
    return "keep"


def _label_structure_action(
    state: GateState,
    candidates_by_action: Mapping[str, int],
    target_macro: int,
    target_cat: int,
    true_poi: int,
) -> str:
    true_poi = int(true_poi)
    key = (int(target_macro), int(target_cat))
    cellcat_values = [int(v) for v in state.by_cellcat.get(key, [])]
    cat_values = [int(v) for v in state.by_cat.get(int(target_cat), [])]
    is_previous = bool(state.visited and int(state.visited[-1]) == true_poi)
    cellcat_count = sum(1 for v in cellcat_values if int(v) == true_poi)
    cat_count = sum(1 for v in cat_values if int(v) == true_poi)

    # Exact repeats remain the highest-confidence structural action.
    if is_previous and candidates_by_action.get("recent_cellcat") == true_poi:
        return "recent_cellcat"
    if cellcat_count >= 2 and candidates_by_action.get("freq_cellcat") == true_poi:
        return "freq_cellcat"
    if candidates_by_action.get("anchor_cellcat") == true_poi:
        return "anchor_cellcat"

    # Structure-aware supervision: when real HAT revisits a known cell-category,
    # prefer a stable memory role even if the exact POI differs. This gives the
    # policy a utility-oriented label while keeping one-off exploration as keep.
    if len(cellcat_values) >= 3 and "freq_cellcat" in candidates_by_action:
        return "freq_cellcat"
    if len(cellcat_values) >= 2 and "anchor_cellcat" in candidates_by_action:
        return "anchor_cellcat"
    if len(cellcat_values) >= 2 and "recent_cellcat" in candidates_by_action:
        return "recent_cellcat"

    # Category-only memory is weaker, so require more evidence.
    if cat_count >= 2 and candidates_by_action.get("freq_cat") == true_poi:
        return "freq_cat"
    if len(cat_values) >= 6 and "freq_cat" in candidates_by_action:
        return "freq_cat"
    if len(cat_values) >= 4 and "recent_cat" in candidates_by_action:
        return "recent_cat"
    return "keep"


def _label_action(
    state: GateState,
    candidates_by_action: Mapping[str, int],
    target_macro: int,
    target_cat: int,
    true_poi: int,
    label_mode: str,
) -> str:
    if str(label_mode) == "exact":
        return _label_exact_action(state, candidates_by_action, target_macro, target_cat, true_poi)
    if str(label_mode) == "structure":
        return _label_structure_action(
            state, candidates_by_action, target_macro, target_cat, true_poi
        )
    raise ValueError(f"Unsupported label_mode={label_mode!r}")


def collect_rows(
    data_root: Path,
    cities: Sequence[str],
    max_events_per_city: int,
    label_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    xs: List[List[float]] = []
    ys: List[int] = []
    summaries: List[Dict[str, Any]] = []
    for city in [c.lower() for c in cities]:
        events = 0
        action_counts = Counter()
        for traj in load_pickle(data_root / city / "train.pkl"):
            n = _valid_len(traj)
            micro = (_seq(traj, "micro_ids") or _seq(traj, "poi_ids"))[:n]
            macro = _seq(traj, "macro_ids")[:n]
            cat = _seq(traj, "cat_ids")[:n]
            times = _seq(traj, "abs_time_ids")[:n]
            gaps = _seq(traj, "gap_ids")[:n]
            state = GateState()
            for idx in range(n):
                events += 1
                candidates = _candidate_map(state, macro[idx], cat[idx])
                label = _label_action(
                    state, candidates, macro[idx], cat[idx], micro[idx], label_mode
                )
                xs.append(
                    _action_features(
                        state,
                        candidates,
                        target_macro=macro[idx],
                        target_cat=cat[idx],
                        abs_time=times[idx],
                        gap=gaps[idx],
                        step_idx=idx,
                        seq_len=n,
                    )
                )
                ys.append(ACTION_TO_INDEX[label])
                action_counts[label] += 1
                state.add(micro[idx], macro[idx], cat[idx])
                if max_events_per_city and events >= int(max_events_per_city):
                    break
            if max_events_per_city and events >= int(max_events_per_city):
                break
        summary = {
            "city": city,
            "events": events,
            "rows": events,
            "label_mode": str(label_mode),
            "action_counts": {name: int(action_counts.get(name, 0)) for name in ACTION_NAMES},
            "memory_action_rate": float(
                sum(action_counts.get(name, 0) for name in ACTION_NAMES[1:]) / max(1, events)
            ),
        }
        summaries.append(summary)
        print(
            f"[action collect] {city} events={events} "
            f"memory_rate={summary['memory_action_rate']:.4f} counts={summary['action_counts']}",
            flush=True,
        )
    if not xs:
        raise RuntimeError("No action-policy training rows collected.")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long), summaries


class ActionPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(ACTION_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_policy(
    x: torch.Tensor, y: torch.Tensor, args: argparse.Namespace, device: torch.device
) -> Tuple[ActionPolicy, Dict[str, Any]]:
    n = int(x.size(0))
    gen = torch.Generator().manual_seed(int(args.seed))
    perm = torch.randperm(n, generator=gen)
    n_val = max(1, int(0.1 * n))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    model = ActionPolicy(
        len(FEATURE_NAMES), hidden_dim=int(args.hidden_dim), dropout=float(args.dropout)
    ).to(device)
    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx].to(device), y[val_idx].to(device)
    counts = torch.bincount(y_train, minlength=len(ACTION_NAMES)).float()
    weights = torch.zeros_like(counts)
    present = counts > 0
    if bool(present.any()):
        weights[present] = counts[present].sum() / (
            counts[present].clamp_min(1.0) * float(int(present.sum().item()))
        )
        weights[present] = weights[present].clamp(min=0.25, max=8.0)
    weights = weights.to(device)
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=int(args.batch_size), shuffle=True
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    best_state = None
    best_score = -1.0
    history: List[Dict[str, Any]] = []
    for epoch in range(int(args.epochs)):
        model.train()
        loss_sum = 0.0
        seen = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(
                logits, yb, weight=weights, label_smoothing=float(args.label_smoothing)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach().cpu()) * int(xb.size(0))
            seen += int(xb.size(0))
        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            probs = F.softmax(logits, dim=-1)
            pred = logits.argmax(dim=-1)
            acc = float((pred == y_val).float().mean().detach().cpu())
            memory_truth = y_val > 0
            memory_pred = pred > 0
            tp = int((memory_pred & memory_truth).sum().detach().cpu())
            fp = int((memory_pred & ~memory_truth).sum().detach().cpu())
            fn = int((~memory_pred & memory_truth).sum().detach().cpu())
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = 2 * precision * recall / max(1.0e-8, precision + recall)
            row = {
                "epoch": epoch + 1,
                "loss": loss_sum / max(1, seen),
                "accuracy": acc,
                "memory_precision": precision,
                "memory_recall": recall,
                "memory_f1": f1,
                "mean_keep_prob": float(probs[:, 0].mean().detach().cpu()),
            }
        history.append(row)
        print(
            f"[action train] epoch={row['epoch']} loss={row['loss']:.4f} acc={row['accuracy']:.4f} "
            f"mem_p={row['memory_precision']:.4f} mem_r={row['memory_recall']:.4f} mem_f1={row['memory_f1']:.4f}",
            flush=True,
        )
        score = float(f1 + 0.25 * acc)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "rows": n,
        "action_counts": {
            name: int((y == idx).sum().item()) for idx, name in enumerate(ACTION_NAMES)
        },
        "memory_action_rate": float((y > 0).float().mean().item()),
        "class_weights": [float(v) for v in weights.detach().cpu().tolist()],
        "history": history,
        "best_score": best_score,
    }


def _choose_action(probs: Sequence[float], candidates: Mapping[str, int], threshold: float) -> str:
    ranked = sorted(range(len(ACTION_NAMES)), key=lambda idx: float(probs[idx]), reverse=True)
    for idx in ranked:
        action = ACTION_NAMES[int(idx)]
        if action == "keep":
            return "keep"
        if action in candidates and float(probs[idx]) >= float(threshold):
            return action
    return "keep"


def apply_policy(
    model: ActionPolicy,
    samples_dir: Path,
    out_dir: Path,
    cities: Sequence[str],
    thresholds: Sequence[float],
    device: torch.device,
) -> List[Dict[str, Any]]:
    out_rows: List[Dict[str, Any]] = []
    threshold_dirs = {
        float(t): ensure_dir(out_dir / f"action_t{int(round(float(t) * 100)):02d}")
        for t in thresholds
    }
    for city in [c.lower() for c in cities]:
        samples = load_pickle(samples_dir / f"{city}.pkl")
        per_threshold_samples = {float(t): [] for t in thresholds}
        stats = {
            float(t): {
                "events": 0,
                "eligible": 0,
                "replaced": 0,
                "prob_sum": 0.0,
                **{name: 0 for name in ACTION_NAMES},
            }
            for t in thresholds
        }
        for traj in samples:
            states = {float(t): GateState() for t in thresholds}
            outputs = {float(t): {"micro": [], "macro": [], "cat": []} for t in thresholds}
            n = _valid_len(traj)
            base_micro = (_seq(traj, "micro_ids") or _seq(traj, "poi_ids"))[:n]
            base_macro = _seq(traj, "macro_ids")[:n]
            base_cat = _seq(traj, "cat_ids")[:n]
            times = _seq(traj, "abs_time_ids")[:n]
            gaps = _seq(traj, "gap_ids")[:n]
            for idx in range(n):
                for threshold in [float(t) for t in thresholds]:
                    state = states[threshold]
                    candidates = _candidate_map(state, base_macro[idx], base_cat[idx])
                    feat = _action_features(
                        state,
                        candidates,
                        target_macro=base_macro[idx],
                        target_cat=base_cat[idx],
                        abs_time=times[idx],
                        gap=gaps[idx],
                        step_idx=idx,
                        seq_len=n,
                    )
                    with torch.no_grad():
                        probs = (
                            F.softmax(
                                model(torch.tensor([feat], dtype=torch.float32, device=device)),
                                dim=-1,
                            )[0]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                    action = _choose_action(probs, candidates, threshold)
                    chosen = int(base_micro[idx])
                    out_macro = int(base_macro[idx])
                    out_cat = int(base_cat[idx])
                    stats[threshold]["events"] += 1
                    stats[threshold]["eligible"] += int(bool(candidates))
                    stats[threshold]["prob_sum"] += float(max(probs))
                    stats[threshold][action] += 1
                    if action in MEMORY_ACTIONS:
                        candidate = int(candidates[action])
                        if candidate != int(base_micro[idx]):
                            chosen = candidate
                            out_macro = int(state.poi_macro.get(chosen, base_macro[idx]))
                            out_cat = int(state.poi_cat.get(chosen, base_cat[idx]))
                            stats[threshold]["replaced"] += 1
                    outputs[threshold]["micro"].append(chosen)
                    outputs[threshold]["macro"].append(out_macro)
                    outputs[threshold]["cat"].append(out_cat)
                    state.add(chosen, out_macro, out_cat)
            for threshold in [float(t) for t in thresholds]:
                out = dict(traj)
                out["micro_ids"] = outputs[threshold]["micro"]
                out["poi_ids"] = list(outputs[threshold]["micro"])
                out["macro_ids"] = outputs[threshold]["macro"]
                out["cat_ids"] = outputs[threshold]["cat"]
                meta = dict(out.get("metadata", {}))
                meta["postprocess"] = "learned_action_policy_v1"
                meta["action_threshold"] = float(threshold)
                out["metadata"] = meta
                per_threshold_samples[threshold].append(out)
        for threshold in [float(t) for t in thresholds]:
            save_pickle(per_threshold_samples[threshold], threshold_dirs[threshold] / f"{city}.pkl")
            st = stats[threshold]
            events = max(1, int(st["events"]))
            row = {
                "city": city,
                "threshold": threshold,
                "events": int(st["events"]),
                "eligible_rate": float(st["eligible"] / events),
                "replacement_rate": float(st["replaced"] / events),
                "mean_max_prob": float(st["prob_sum"] / events),
                **{f"action_rate_{name}": float(st[name] / events) for name in ACTION_NAMES},
            }
            out_rows.append(row)
            print(
                f"[action apply] {city} t={threshold:.2f} eligible={row['eligible_rate']:.4f} "
                f"replacement={row['replacement_rate']:.4f} keep={row['action_rate_keep']:.4f}",
                flush=True,
            )
    save_json(
        {"schema": "learned_action_policy_apply_v1", "rows": out_rows}, out_dir / "manifest.json"
    )
    return out_rows

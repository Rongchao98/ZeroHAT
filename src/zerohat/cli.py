"""Public prepare/train/generate commands for the final ZeroHAT pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .prepare import GROUPS, prepare_dataset
from .utils import Firewall, ensure_dir, load_json, load_pickle, save_json, save_pickle, set_seed


def _dataset(path):
    root = Path(path).resolve()
    return root, load_json(root / "dataset.json")


def train(args):
    import torch
    import yaml
    from .core.model import behavior, train as encoder
    from .core.retrieval.query import load_support_environment
    from .core.source_prior import SourceBehaviorPrior

    root, data = _dataset(args.data)
    run = Path(args.run).resolve()
    if run.exists() and any(run.iterdir()):
        raise ValueError(f"Run directory is not empty: {run}. Choose a fresh --run directory.")
    ensure_dir(run)
    config = yaml.safe_load(Path(args.config).read_text())
    backend = config.get("model", {}).get("backbone_backend")
    if backend not in {"gru_fallback", "mamba_ssm"}:
        raise ValueError("Set model.backbone_backend explicitly to gru_fallback or mamba_ssm")
    seed = int(args.seed)
    set_seed(seed)
    config.update(source_cities=data["sources"], target_cities=data["targets"], seed=seed)
    config_path = run / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [
        "--config",
        str(config_path),
        "--source_cities",
        *data["sources"],
        "--target_cities",
        *data["targets"],
        "--data_root",
        str(root / "processed"),
        "--support_root",
        str(root / "supports"),
        "--out_dir",
        str(run / "encoder"),
        "--seed",
        str(seed),
    ]
    if args.cpu:
        command.append("--cpu")
    encoder.train_from_args(encoder.argument_parser().parse_args(command))

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    options = {
        "epochs": 16,
        "batch_size": 2048,
        "hidden_dim": 96,
        "dropout": 0.05,
        "lr": 0.0008,
        "weight_decay": 0.0001,
        "label_smoothing": 0.0,
        "max_train_events_per_city": 160000,
        **config.get("behavior", {}),
        "seed": seed,
    }
    if int(options["epochs"]) < 1:
        raise ValueError("behavior.epochs must be at least one")
    x, y, collection = behavior.collect_rows(
        root / "processed", data["sources"], int(options["max_train_events_per_city"]), "structure"
    )
    model, summary = behavior.train_policy(x, y, SimpleNamespace(**options), device)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "hidden_dim": int(options["hidden_dim"]),
            "dropout": float(options["dropout"]),
            "feature_names": behavior.FEATURE_NAMES,
            "action_names": behavior.ACTION_NAMES,
            "label_mode": "structure",
        },
        run / "behavior.pt",
    )
    save_json({"collection": collection, "training": summary}, run / "behavior_training.json")
    envs = {
        city: load_support_environment(root / "supports", "popularity_cell_flow", city)
        for city in data["sources"]
    }
    firewall = Firewall("train", data["sources"], data["targets"])
    prior = SourceBehaviorPrior()
    prior.fit(root / "processed", data["sources"], envs, firewall)
    save_pickle(prior, run / "source_prior.pkl")
    save_json(
        {
            "sources": data["sources"],
            "seed": seed,
            "backend": backend,
            "category_ids": load_json(root / "mappings" / f"{data['sources'][0]}.json")[
                "category_ids"
            ],
            "implementation": "staged_generation_behavior_transition_weighted_fusion",
            "target_hats_loaded": False,
        },
        run / "model.json",
    )
    print(f"Training complete: {run}")


def _export(records, mapping, output):
    pois = {v: k for k, v in mapping["poi_ids"].items()}
    cells = {v: k for k, v in mapping["cell_ids"].items()}
    cats = {v: k for k, v in mapping["category_ids"].items()}
    with Path(output).open("w", encoding="utf-8") as handle:
        for i, row in enumerate(records):
            events = [
                {
                    "poi_id": pois[p],
                    "cell_id": cells[c],
                    "category": cats[q],
                    "minute_bin_start": (t - 3) * 15,
                    "gap_bin_start_minutes": (g - 3) * 15,
                    "timestamp": ts,
                }
                for p, c, q, t, g, ts in zip(
                    row["micro_ids"],
                    row["macro_ids"],
                    row["cat_ids"],
                    row["abs_time_ids"],
                    row["gap_ids"],
                    row["timestamps"],
                )
            ]
            handle.write(
                json.dumps(
                    {
                        "trace_id": f"synthetic_{i:06d}",
                        "synthetic": True,
                        "region": row.get("city", output.stem),
                        "events": events,
                    }
                )
                + "\n"
            )


def generate(args):
    import torch
    from .core.model import behavior, realization, sample, transition
    from .core.retrieval.query import load_support_environment

    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive")
    root, data = _dataset(args.data)
    run = Path(args.run).resolve()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {output}. Choose a fresh --output directory."
        )
    metadata = load_json(run / "model.json")
    sources = metadata["sources"]
    if sources != data["sources"]:
        raise ValueError("Prepared source regions do not match the trained model")
    targets = args.targets or data["targets"]
    if not targets or len(set(targets)) != len(targets) or set(targets) - set(data["targets"]):
        raise ValueError(
            "--targets must be distinct prepared target regions, disjoint from sources"
        )
    for city in targets:
        category_ids = load_json(root / "mappings" / f"{city}.json")["category_ids"]
        if category_ids != metadata["category_ids"]:
            raise ValueError("Category vocabulary changed. Prepare a shared taxonomy and retrain.")
    ensure_dir(output)
    rng = set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint = sample._load_checkpoint(run / "encoder/best.pt", device)
    cfg = checkpoint["model_config"]
    prior = load_pickle(run / "source_prior.pkl")
    base_dir = ensure_dir(output / "stages/base")
    for city in targets:
        env = load_support_environment(root / "supports", "popularity_cell_flow", city)
        records, stats = sample.sample_city(
            city,
            env,
            prior,
            model,
            args.num_samples,
            int(cfg.get("max_len", 64)),
            int(cfg.get("k_total", 256)),
            1.0,
            device,
            rng,
            "hybrid_64_supply_heavy",
        )
        save_pickle(records, base_dir / f"{city}.pkl")
        save_json(stats, base_dir / f"{city}.json")
    ckpt = torch.load(run / "behavior.pt", map_location=device, weights_only=True)
    if (
        ckpt["action_names"] != behavior.ACTION_NAMES
        or ckpt["feature_names"] != behavior.FEATURE_NAMES
    ):
        raise ValueError("Behavior checkpoint action/feature schema mismatch")
    policy = behavior.ActionPolicy(
        len(behavior.FEATURE_NAMES), ckpt["hidden_dim"], ckpt["dropout"]
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"], strict=True)
    policy.eval()
    behavior_dir = output / "stages/behavior"
    behavior.apply_policy(policy, base_dir, behavior_dir, targets, [0.50, 0.65], device)
    head_dirs = {}
    for threshold in ("t50", "t65"):
        for constraint, name in (
            ("any", "any"),
            ("same_cell_or_cat", "cellorcat"),
            ("same_cat", "cat"),
            ("same_cell_cat", "cc"),
        ):
            head = f"{threshold}_{name}_m0"
            dest = output / "stages/transition" / head
            transition.run_policy(
                base_dir=base_dir,
                intervention_dir=behavior_dir / f"action_{threshold}",
                out_dir=dest,
                cities=targets,
                name=head,
                constraint=constraint,
                margin=0.0,
                prob=1.0,
                backward_weight=1.0,
                forward_weight=0.35,
                pop_weight=0.05,
                seed=args.seed,
            )
            head_dirs[head] = dest
    groups = realization._load_group_profiles(
        [f"{g}={root / 'profiles' / g / 'public_city_profiles.json'}" for g in GROUPS]
    )
    final = output / "final"
    realization.run_policy(
        base_dir=base_dir,
        variant_dirs=head_dirs,
        groups=groups,
        source_cities=sources,
        cities=targets,
        out_dir=final,
        policy={
            "name": "zerohat",
            "base_weight": 0.15,
            "margin": 0.02,
            "temperature": 0.08,
            "mode": "expanded_semantic",
        },
        sim_temperature=0.1,
    )
    for city in targets:
        _export(
            load_pickle(final / f"{city}.pkl"),
            load_json(root / "mappings" / f"{city}.json"),
            final / f"{city}.jsonl",
        )
    save_json(
        {
            "seed": args.seed,
            "targets": targets,
            "num_samples": args.num_samples,
            "model": str(run),
            "target_hats_loaded": False,
            "context_provenance": {c: data["provenance"][c] for c in targets},
        },
        output / "generation.json",
    )
    print(f"Generated HATs (JSONL and indexed pickle): {final}")


def main():
    parser = argparse.ArgumentParser(
        description="ZeroHAT (AAAI 2027): prepare data, train, generate HATs."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate and convert your JSON/JSONL data")
    prepare.add_argument("--input", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--sources", nargs="+", required=True)
    prepare.add_argument("--targets", nargs="+", required=True)
    training = commands.add_parser(
        "train", help="Train the encoder and six-action behavioral policy"
    )
    training.add_argument("--data", required=True, type=Path)
    training.add_argument("--run", required=True, type=Path)
    training.add_argument("--config", required=True, type=Path)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--cpu", action="store_true")
    generation = commands.add_parser(
        "generate", help="Generate target HATs without target individual traces"
    )
    generation.add_argument("--data", required=True, type=Path)
    generation.add_argument("--run", required=True, type=Path)
    generation.add_argument("--output", required=True, type=Path)
    generation.add_argument("--targets", nargs="+")
    generation.add_argument("--num-samples", type=int, default=10000)
    generation.add_argument("--seed", type=int, default=42)
    generation.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_dataset(args.input, args.output, args.sources, args.targets)
            print(f"Prepared data: {args.output}")
        elif args.command == "train":
            train(args)
        else:
            generate(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()

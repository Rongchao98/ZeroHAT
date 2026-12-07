# ZeroHAT

Official code for **ZeroHAT: Behavior-Conditioned Zero-Shot Human Activity Trace Generation (AAAI2027)**.

[arXiv:2609.20310](https://arxiv.org/abs/2609.20310)

ZeroHAT learns from source-region human activity traces (HATs) and generates timestamped POI activity sequences for unseen target regions using their contextual information. This repository contains the final method's training and inference code, without baselines or ablation experiments.

[![Overview of the ZeroHAT framework](assets/framework.png)](assets/framework.pdf)

**Data privacy:** The original experimental dataset (Veraset movement) is private and is not distributed. No real traces, real-derived example traces, pretrained weights, or experiment artifacts are included. Every example under `examples/toy/` is entirely fictional. Use data you are authorized to process.

## Install

Use Python 3.10+ and install PyTorch for your CPU/CUDA environment, then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick Start

Run these commands from the repository root. The small CPU example exercises the complete pipeline; it is not intended to produce research-quality traces.

```bash
zerohat prepare --input examples/toy --output data/toy \
  --sources source_a source_b --targets target

zerohat train --data data/toy --run runs/toy \
  --config configs/toy.yaml --cpu

zerohat generate --data data/toy --run runs/toy \
  --output runs/toy-generated --num-samples 10 --cpu
```

Readable outputs are saved to `runs/toy-generated/final/target.jsonl`; indexed `.pkl` outputs and intermediate generation stages are also saved locally. `python -m zerohat` is equivalent to `zerohat`.

## Use Your Own Data

Provide a POI/context file for each region and training/validation HATs for source regions only:

```text
your_data/
  source_a/{context.json,train.jsonl,val.jsonl}
  source_b/{context.json,train.jsonl,val.jsonl}
  target/context.json
```

Each JSONL line is one daily HAT, for example:

```json
{"events": [{"poi_id": "home_1", "minute": 480}, {"poi_id": "office_2", "minute": 540}]}
```

`context.json` lists POIs with their IDs, cell IDs, categories, coordinates and optional popularity, plus optional coarse cell flows. See [Data Format](docs/DATA_FORMAT.md) and the toy files for complete examples. The converter validates inputs and builds indexed vocabularies and contextual features automatically. It does not read target HAT files or construct target OD/popularity from trajectories.

Replace the paths/region names in Quick Start and use `configs/default.yaml` for normal training. Omit `--cpu` to use an available GPU. Choose new output directories when rerunning; existing results are not overwritten. Training saves the encoder, behavioral policy and source priors, so generation does not reread source HATs.

## Implementation

- `src/zerohat/prepare.py`: portable data adapter and validation.
- `src/zerohat/core/model/`: consistency-aware encoder, six-action behavioral policy, candidate construction and final activity realization.
- `src/zerohat/cli.py`: complete training and generation workflow.
- `configs/`: normal training and tiny CPU-example settings.
- `tests/`: data-interface and runtime checks, run with `python -m unittest discover -s tests`.

The release preserves the archived implementation's staged generation and weighted-fusion realization; it does not introduce a new end-to-end PoE implementation. The archived encoder uses `gru_fallback`, explicitly set in the configs. A Mamba backend is available through `model.backbone_backend: mamba_ssm`, requires a compatible `mamba-ssm` installation and CUDA environment, and must be trained separately. Checkpoint loading preserves the recorded backend. See [Reproducibility Notes](docs/REPRODUCIBILITY.md).

## Citation

If you use ZeroHAT in your research, please cite:

```bibtex
@misc{xu2026zerohat,
  title         = {{ZeroHAT}: Behavior-Conditioned Zero-Shot Human Activity Trace Generation},
  author        = {Rongchao Xu and Dahai Yu and Lin Jiang and Guang Wang},
  year          = {2026},
  eprint        = {2609.20310},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.20310}
}
```

## License

Code and fictional examples are released under the [MIT License](LICENSE). This does not grant rights to the original experimental data or any third-party data/dependencies.

# Reproducibility Notes

This is a source-code release of the final archived training/generation pipeline. The licensed experimental data and all learned checkpoints are excluded. The fictional example verifies execution, not the paper's numerical results.

## Runtime Mapping

The public command trains the consistency model and six-action behavioral policy on source HATs, and saves source-only activity/category/time/length priors. Generation samples base traces autoregressively, applies the learned behavioral policy, checks transition consistency across the final realization heads, and combines their outputs by the archived weighted-fusion rule. These heads are internal parts of the complete method, not separate released ablation studies.

The code does not replace this staged pipeline with a new jointly trained PoE architecture. The archived experiment encoder is GRU-backed (`gru_fallback`); the backend is explicit, saved in checkpoints and restored on loading. Mamba support exists in the sequence encoder, but using it requires installing compatible dependencies and retraining. Installing Mamba alone must not change a GRU checkpoint's architecture. CPU checks cover GRU only; CUDA/Mamba is not validated by the CPU example.

## Data and Context

`configs/default.yaml` retains the archived encoder budget (three epochs, up to 240,000 events per source) and behavioral training budget (16 epochs). The data adapter uses a documented, simple 15-minute time/gap encoding for custom data; it is not a reconstruction of every original preprocessing detail. Training uses source validation splits for selection. The quick-start config reduces model size/epochs solely for a runnable CPU demonstration.

The original experiment support environments were precomputed; the public adapter does not distribute them or assert that they came from independent public sources. In particular, provenance audits found target training-split aggregates in the archived support-building workflow. For a strictly independent-context deployment, supply authorized POI catalogs and independent aggregate OD/popularity, document their origins, and do not derive them from held-out target individual traces. The absence of target HAT reads inside generation does not establish independence of upstream context.

Both training and generation seed Python, NumPy and PyTorch. Results can still vary across devices and library versions. Model bundles and intermediate outputs are local artifacts and are ignored by Git. No pretrained weights, numerical reproduction guarantee or privacy guarantee is implied.

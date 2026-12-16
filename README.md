# treesample

Sample text from open language models, parse it with benepar, and analyze the resulting trees.

## Configuration and runs

Scripts use `configs/config.yaml` (local compute) by default. Select cluster behavior explicitly
with `--config configs/config_cluster.yaml`; Euler output paths use `$SCRATCH`. Both modes accept
the existing `key=value` overrides:

```bash
# Local: one revision from the selected model config
python scripts/01_sample.py model=olmo2_1b backend=hf device=cpu
python scripts/02_parse.py
python scripts/03_analyze.py

# Euler: print the paths for all configured revisions without loading models/parser dependencies
python scripts/01_sample.py --config configs/config_cluster.yaml --print-config
python scripts/02_parse.py --config configs/config_cluster.yaml --print-config
python scripts/03_analyze.py --config configs/config_cluster.yaml --print-config
```

`revisions` is the canonical sweep key. If it is absent, the configured `model.revision` is used.
The `experiment=olmo2_1b_ckpts` group still works through its `sweep.revisions` alias.

On Euler, submit the cluster sampling config as an sbatch argument; the parse job selects it in
`slurm/parse.sbatch`:

```bash
sbatch slurm/sample.sbatch --config configs/config_cluster.yaml
sbatch slurm/parse.sbatch
```

The pipeline is intended to run on Euler. See [CODEBASE_MAP.md](./CODEBASE_MAP.md) for setup,
environment, data layout, and the cluster verification plan.

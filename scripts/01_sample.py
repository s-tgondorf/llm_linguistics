"""Entry point: sample strings from the model chosen in configs/ and save them as JSONL."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from treesample.config import iter_configs, load_config, parse_config_args


def main(args: list[str] | None = None) -> None:
    config_path, overrides, print_config = parse_config_args(
        sys.argv[1:] if args is None else args,
        ROOT / "configs" / "config.yaml",
    )
    cfg = load_config(config_path, overrides, resolve_runtime=not print_config)
    run_configs = list(iter_configs(cfg))
    if print_config:
        print(
            [
                (run_cfg.run_name, run_cfg.paths.samples, run_cfg.paths.parses)
                for run_cfg in run_configs
            ]
        )
        return

    from treesample.sampling.sampler import run_sampling

    for run_cfg in run_configs:
        run_sampling(run_cfg)


if __name__ == "__main__":
    main()

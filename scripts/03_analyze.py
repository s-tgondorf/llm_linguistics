"""Entry point: analyze parsed trees for each configured model revision."""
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

    from treesample.analysis.trees import ParseTree
    from treesample.io import jsonl

    for run_cfg in run_configs:
        parsed_generation = jsonl.read_jsonl(run_cfg.paths.parses)
        for generation in parsed_generation:
            for parsed_lines in generation["parsed"]:
                for parsed_line in parsed_lines:
                    parse_tree = ParseTree(parsed_line)
                    print(parse_tree.text + ":")
                    print(parse_tree.count_label("NP"))
                    print(parse_tree.count_spacy_tag("NNS"))
                    print(parse_tree.count_spacy_pos("NOUN"))
                    print()


if __name__ == "__main__":
    main()

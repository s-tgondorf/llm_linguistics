"""Load project and group configs with OmegaConf, without requiring Hydra."""
from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _load_group(conf_dir: Path, group: str, name: str) -> DictConfig:
    path = conf_dir / group / f"{name}.yaml"
    if not path.exists():
        options = sorted(p.stem for p in (conf_dir / group).glob("*.yaml"))
        raise FileNotFoundError(f"No config '{group}={name}'. Available: {options}")
    sub = OmegaConf.load(path)
    head = "\n".join(path.read_text().splitlines()[:3])
    is_global = "@package _global_" in head
    return sub if is_global else OmegaConf.create({group: sub})


def parse_config_args(
    args: Sequence[str], default_config: str | Path
) -> tuple[Path, list[str], bool]:
    """Extract optional config/dry-run flags and leave key=value overrides intact."""
    config_path = Path(default_config)
    overrides: list[str] = []
    print_config = False
    i = 0

    while i < len(args):
        arg = args[i]
        if arg == "--config":
            i += 1
            if i == len(args) or args[i].startswith("--"):
                raise ValueError("--config requires a YAML file path")
            config_path = Path(args[i])
        elif arg.startswith("--config="):
            config_value = arg.partition("=")[2]
            if not config_value:
                raise ValueError("--config requires a YAML file path")
            config_path = Path(config_value)
        elif arg == "--print-config":
            print_config = True
        elif arg.startswith("--"):
            raise ValueError(f"Unknown option '{arg}'")
        else:
            overrides.append(arg)
        i += 1

    return config_path, overrides, print_config


def load_config(
    config_path: str | Path,
    overrides: list[str] | None = None,
    *,
    resolve_runtime: bool = True,
) -> DictConfig:
    """Load exactly ``config_path``, its groups, and any Hydra-style overrides."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    conf_dir = config_path.parent
    root = conf_dir.parent
    base = OmegaConf.load(config_path)

    defaults = OmegaConf.to_container(base.pop("defaults", [])) or []
    groups: dict[str, str] = {}
    for item in defaults:
        if item == "_self_":
            continue
        ((group, name),) = item.items()
        groups[group] = name

    dotlist = []
    for override in overrides or []:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got '{override}'")
        if "." not in key and (conf_dir / key).is_dir():
            groups[key] = value
        else:
            dotlist.append(override)

    parts = [_load_group(conf_dir, group, name) for group, name in groups.items()]
    cfg = OmegaConf.merge(*parts, base, OmegaConf.from_dotlist(dotlist))

    if resolve_runtime:
        if cfg.device == "auto":
            cfg.device = "cuda" if _cuda_available() else "cpu"
        if cfg.backend == "auto":
            has_vllm = importlib.util.find_spec("vllm") is not None
            cfg.backend = "vllm" if (cfg.device == "cuda" and has_vllm) else "hf"
        if cfg.model.dtype == "auto":
            cfg.model.dtype = "bfloat16" if cfg.device == "cuda" else "float32"

    raw_paths = OmegaConf.to_container(cfg, resolve=False)["paths"]
    for key in ("samples", "parses", "results"):
        path_value = raw_paths[key]
        if not Path(str(path_value)).is_absolute():
            cfg.paths[key] = str(root / str(path_value))
    prompt_file = Path(str(cfg.sampling.prompt_file))
    if not prompt_file.is_absolute():
        cfg.sampling.prompt_file = str(root / prompt_file)

    return cfg


def _get_revisions(cfg: DictConfig) -> list[str]:
    revisions = OmegaConf.select(cfg, "revisions")
    if revisions is None:
        revisions = OmegaConf.select(cfg, "sweep.revisions")
    if revisions is None:
        revisions = [cfg.model.revision]
    if isinstance(revisions, str) or not isinstance(revisions, (list, tuple, ListConfig)):
        raise TypeError("Config 'revisions' must be a list of revision names")
    if not revisions:
        raise ValueError("Config 'revisions' must contain at least one revision")
    return [str(revision) for revision in revisions]


def iter_configs(cfg: DictConfig):
    """Yield one config per revision, with paths based on its final run name."""
    for revision in _get_revisions(cfg):
        run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        run_cfg.model.revision = revision
        run_cfg.run_name = f"{run_cfg.model.name}__{revision}"

        if run_cfg.compute == "euler":
            scratch_root = str(run_cfg.paths.scratch_root).strip()
            if not scratch_root:
                raise RuntimeError(
                    "compute=euler requires a scratch root. Export SCRATCH or set "
                    "paths.scratch_root in the config."
                )
            scratch = Path(scratch_root).expanduser()
            run_cfg.paths.samples = str(
                scratch / "data" / "samples" / f"{run_cfg.run_name}.jsonl"
            )
            run_cfg.paths.parses = str(
                scratch / "data" / "parses" / f"{run_cfg.run_name}.jsonl"
            )
            run_cfg.paths.results = str(scratch / "results" / run_cfg.run_name)
        elif run_cfg.compute == "local":
            run_cfg.paths.samples = str(
                Path(run_cfg.paths.samples).with_name(f"{run_cfg.run_name}.jsonl")
            )
            run_cfg.paths.parses = str(
                Path(run_cfg.paths.parses).with_name(f"{run_cfg.run_name}.jsonl")
            )
            run_cfg.paths.results = str(
                Path(run_cfg.paths.results).with_name(str(run_cfg.run_name))
            )
        else:
            raise ValueError(
                f"Unsupported compute setting '{run_cfg.compute}'; expected 'local' or 'euler'"
            )

        yield run_cfg

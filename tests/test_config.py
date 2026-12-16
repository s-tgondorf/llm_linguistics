from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from treesample.config import iter_configs, load_config, parse_config_args


def test_loads_local_and_cluster_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRATCH", "/x")
    configs_dir = ROOT / "configs"

    local = load_config(configs_dir / "config.yaml", resolve_runtime=False)
    cluster = load_config(configs_dir / "config_cluster.yaml", resolve_runtime=False)

    assert local.compute == "local"
    local_runs = list(iter_configs(local))
    assert len(local_runs) == 1
    assert local_runs[0].model.revision == local.model.revision

    assert cluster.compute == "euler"
    assert list(cluster.revisions) == [
        "main",
        "step4000",
        "step8000",
        "step12000",
        "step16000",
        "step20000",
        "step24000",
        "step28000",
        "step32000",
        "step36000",
        "step40000",
    ]

    runs = list(iter_configs(cluster))
    assert len(runs) == 11
    for run in runs:
        expected_name = f"{cluster.model.name}__{run.model.revision}"
        assert run.run_name == expected_name
        assert run.paths.samples == f"/x/data/samples/{expected_name}.jsonl"
        assert run.paths.parses == f"/x/data/parses/{expected_name}.jsonl"
        assert run.paths.results == f"/x/results/{expected_name}"


def test_sweep_revisions_alias() -> None:
    cfg = load_config(
        ROOT / "configs" / "config.yaml",
        ["experiment=olmo2_1b_ckpts"],
        resolve_runtime=False,
    )

    assert [run.model.revision for run in iter_configs(cfg)] == [
        "stage1-step10000-tokens42B",
        "stage1-step100000-tokens420B",
        "main",
    ]


def test_euler_requires_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRATCH", raising=False)
    cfg = load_config(ROOT / "configs" / "config_cluster.yaml", resolve_runtime=False)

    with pytest.raises(RuntimeError, match="requires a scratch root"):
        list(iter_configs(cfg))


def test_config_cli_args_keep_key_value_overrides() -> None:
    config_path, overrides, print_config = parse_config_args(
        ["backend=vllm", "--config", "configs/config_cluster.yaml", "--print-config"],
        ROOT / "configs" / "config.yaml",
    )

    assert config_path == Path("configs/config_cluster.yaml")
    assert overrides == ["backend=vllm"]
    assert print_config

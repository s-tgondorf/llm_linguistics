"""Entry point: parse generated JSONL samples into constituency trees."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from treesample.config import (  # noqa: E402
    DictConfig,
    iter_configs,
    load_config,
    parse_config_args,
)


def _read_completed_ids(path: Path) -> set[str]:
    """Read finished records and discard only a truncated final JSONL line."""
    if not path.exists():
        return set()

    sample_ids: set[str] = set()
    with path.open("rb+") as output:
        output.seek(0, os.SEEK_END)
        file_size = output.tell()
        output.seek(0)
        line_number = 0

        while True:
            line_start = output.tell()
            line = output.readline()
            if not line:
                break
            line_number += 1
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if not line.endswith(b"\n") and output.tell() == file_size:
                    output.truncate(line_start)
                    print(f"Discarded incomplete final JSONL line in {path}")
                    break
                raise ValueError(
                    f"Invalid JSON in existing parse file {path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict) or not isinstance(record.get("sample_id"), str):
                raise ValueError(
                    f"Expected a string sample_id in {path}, line {line_number}"
                )
            sample_ids.add(record["sample_id"])

        output.seek(0, os.SEEK_END)
        if output.tell():
            output.seek(-1, os.SEEK_END)
            if output.read(1) != b"\n":
                output.seek(0, os.SEEK_END)
                output.write(b"\n")
                output.flush()

    return sample_ids


def _parse_revision(run_cfg: DictConfig, parser: Any | None) -> Any | None:
    from treesample.io import jsonl

    samples_path = Path(run_cfg.paths.samples)
    parses_path = Path(run_cfg.paths.parses)
    if not samples_path.is_file():
        raise FileNotFoundError(f"Sample file not found: {samples_path}")

    records = list(jsonl.read_jsonl(samples_path))
    for line_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object in {samples_path}, line {line_number}")
        if not isinstance(record.get("sample_id"), str):
            raise ValueError(
                f"Expected a string sample_id in {samples_path}, line {line_number}"
            )
        if not isinstance(record.get("full_text"), str):
            raise ValueError(
                f"Expected string full_text in {samples_path}, line {line_number}"
            )

    completed_ids = _read_completed_ids(parses_path)
    pending = []
    for record in records:
        if record["sample_id"] not in completed_ids:
            pending.append(record)
            completed_ids.add(record["sample_id"])
    skipped = len(records) - len(pending)
    if not pending:
        print(
            f"Parse complete revision={run_cfg.model.revision} "
            f"ok=0 failed=0 skipped={skipped} total={len(records)}",
            flush=True,
        )
        return parser

    try:
        progress_every = int(run_cfg.parser.get("progress_every", 50))
        batch_size = int(run_cfg.parser.batch_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("parser.progress_every and parser.batch_size must be integers") from exc
    if progress_every < 1:
        raise ValueError("parser.progress_every must be a positive integer")
    if batch_size < 1:
        raise ValueError("parser.batch_size must be a positive integer")
    split_sentences = run_cfg.parser.split_sentences
    if not isinstance(split_sentences, bool):
        raise ValueError("parser.split_sentences must be a boolean")

    if parser is None:
        from treesample.parsing.benepar_parser import BeneparParser

        parser = BeneparParser(
            benepar_model=run_cfg.parser.benepar_model,
            spacy_model=run_cfg.parser.spacy_model,
            batch_size=batch_size,
            split_sentences=split_sentences,
        )

    parses_path.parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    failed = 0
    processed = 0

    with parses_path.open("a", encoding="utf-8") as output:
        for record in pending:
            try:
                sentences = parser.parse_only_sentences(
                    parser.clean_text(record["full_text"])
                )
                record["parsed"] = [parser.sent_list_to_dict(sentences)]
                record.pop("parse_error", None)
            except Exception as exc:
                record["parsed"] = []
                record["parse_error"] = f"{type(exc).__name__}: {exc}"
                failed += 1
                print(f"Parse failed sample_id={record['sample_id']}: {record['parse_error']}")
            else:
                ok += 1

            json.dump(record, output, ensure_ascii=False)
            output.write("\n")
            output.flush()
            processed += 1
            if processed % progress_every == 0:
                print(
                    f"Parse progress revision={run_cfg.model.revision} "
                    f"processed={processed}/{len(pending)} ok={ok} failed={failed}",
                    flush=True,
                )

    print(
        f"Parse complete revision={run_cfg.model.revision} "
        f"ok={ok} failed={failed} skipped={skipped} total={len(records)}",
        flush=True,
    )
    return parser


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

    if "SLURM_ARRAY_TASK_ID" in os.environ:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
        num_of_tasks = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
        print(f"Running SLURM_ARRAY_TASK_ID={task_id} of {num_of_tasks}")
    else:
        task_id = 0
        num_of_tasks = 1
        print("Running without SLURM_ARRAY_TASK_ID, using task_id=0")

    if num_of_tasks < 1 or not 0 <= task_id < num_of_tasks:
        raise ValueError(
            f"Invalid Slurm array coordinates: task_id={task_id}, task_count={num_of_tasks}"
        )

    assigned_configs = [
        run_cfg
        for index, run_cfg in enumerate(run_configs)
        if index % num_of_tasks == task_id
    ]
    if not assigned_configs:
        print(f"No revisions assigned to array task {task_id}/{num_of_tasks}")
        return

    parser = None
    for run_cfg in assigned_configs:
        parser = _parse_revision(run_cfg, parser)


if __name__ == "__main__":
    main()

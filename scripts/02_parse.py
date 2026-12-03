"""Entry point: 02_parse (reads configs/ + CLI overrides)."""
import sys
from pathlib import Path
from tqdm import tqdm
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from treesample.config import load_config, iter_configs # noqa: E402
from treesample.parsing.benepar_parser import BeneparParser  # noqa: E402
from treesample.parsing.parse_tree import ParseTree  # noqa: E402
import treesample.io.jsonl as jsonl  # noqa: E402

if __name__ == "__main__":
    cfg = load_config(ROOT / "configs" / "config_cluster.yaml", sys.argv[1:])
    parser = BeneparParser()
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
        num_of_tasks = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
        print(f"Running SLURM_ARRAY_TASK_ID={task_id} of {num_of_tasks}")
    else:
        task_id = 0
        num_of_tasks = 1
        print("Running without SLURM_ARRAY_TASK_ID, using task_id=0")
    x = 0
    for run_cfg in iter_configs(cfg):
        if x % num_of_tasks == task_id:
            generated = jsonl.read_jsonl(run_cfg.paths.samples)
            generated = [rec for rec in generated if "parsed" not in rec]  # skip already parsed
            for rec in tqdm(generated, desc="Parsing samples"):
                #rec["text"] = "The quick brown foxes jump over the lazy dog."
                parsed_lines = []
                text = parser.clean_text(rec["full_text"])
                parsed = parser.parse_only_sentences(text)
                parsed_dict = parser.sent_list_to_dict(parsed)
                parsed_lines.append(parsed_dict)
                rec["parsed"] = parsed_lines
            jsonl.write_jsonl(run_cfg.paths.parses, generated)
        x += 1


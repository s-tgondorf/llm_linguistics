# CODEBASE_MAP.md — `treesample`

> **Read this file first.** It is written so an agent can navigate the project without opening every file.
> Snapshot basis: project zip as uploaded on 2026-12-10 (package `treesample` v0.1.0, ~950 lines of code outside `data/`).
> If you change the structure, data formats, configs or Slurm files, **update this file in the same change** (see §12).

---

## 0. Execution environment — READ BEFORE TOUCHING ANYTHING

**This code is meant to run on the ETH _Euler_ cluster (Slurm).** It cannot be run or tested on a local machine / in your sandbox:

| Why it cannot run locally | Detail |
|---|---|
| GPU + vLLM | Sampling uses `vllm` (Linux + NVIDIA GPU). `requirements-gpu.txt` installs it. Sbatch requests 1 GPU with ≥23 GB GPU memory. |
| Model weights | OLMo / OLMo-3 checkpoints (HF Hub revisions) live in the HF cache on cluster scratch (`$SCRATCH/huggingface`). Compute jobs run with `HF_HUB_OFFLINE=1`, so they cannot download anything. |
| Parser models | `benepar_en3` + spaCy `en_core_web_sm` must be installed in the cluster `.venv` (see `scripts/setup_env.sh`). |
| Data | The real outputs are on cluster scratch (`$SCRATCH/data/{samples,parses}`, `$SCRATCH/results`). The `data/` folder in the repo is only a tiny local snapshot (see §6). |
| Environment | Slurm modules (`module load stack/2024-06 python cuda`), project venv at `<project>/.venv` (Python 3.12), project path on the cluster: `/cluster/home/tgondorf/master_project/llm_linguistics`. |

Consequences for anyone (human or agent) editing this repo:
1. **Never claim something "works" because you ran it locally** — you could not. Reason carefully, keep changes small, and give a *cluster verification plan* (exact `sbatch`/shell commands + the log lines that prove success).
2. Allowed locally: reading code, `python -m py_compile`, `ruff`, and (best effort, not proof) tests of pure-Python logic that import no cluster-only package.
3. Code must degrade gracefully and fail loudly with a useful message (missing model, missing scratch dir, offline HF, etc.), because debugging costs a queue wait.
4. Do not hardcode new absolute paths; use config / `$SCRATCH` (existing hardcoded ones are listed in §10).
5. Compute nodes are offline by convention here (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`): anything that needs the internet (model download, `spacy download`, `benepar.download`) is a **login-node** step.

---

## 1. What the project does (one paragraph)

`treesample` studies how the *syntactic* properties of text produced by open language models (OLMo-2, OLMo-3-7B-Think-SFT) change across **training checkpoints**. It (1) prompts a model at many checkpoints (HF revisions), (2) splits the generated text into sentences, parses them into constituency trees with **benepar** (on top of spaCy), and (3) analyses the trees (depth, constituent counts, POS counts, …) and compares checkpoints.

---

## 2. Architecture (high level)

Three-stage, file-based batch pipeline. Stages communicate **only through JSONL files** (no database, no shared in-memory state). Each stage is a thin script in `scripts/` that loads a config, then calls library code in `src/treesample/`.

```
                         configs/*.yaml  (OmegaConf, merged by src/treesample/config.py)
                                   │
 data/prompts/formatted_prompts.jsonl                       (prompts: {"prompt": "..."} per line)
          │
          ▼
 ┌─────────────────────┐   GPU job (slurm/sample.sbatch)
 │ 01_sample.py        │   sampling/sampler.py → models/registry.py → models/vllm_backend.py (cluster)
 │  STAGE 1: SAMPLE    │                                             └ models/hf_backend.py   (fallback/CPU)
 └─────────┬───────────┘
           ▼  one JSONL per (model, revision):  <samples>/<model.name>__<revision>.jsonl
 ┌─────────────────────┐   CPU job array (slurm/parse.sbatch, 1 array task ≈ 1 revision)
 │ 02_parse.py         │   parsing/benepar_parser.py (spaCy + benepar) → nested dict trees
 │  STAGE 2: PARSE     │
 └─────────┬───────────┘
           ▼  same records + "parsed" field:  <parses>/<model.name>__<revision>.jsonl
 ┌─────────────────────┐   (no sbatch yet; CPU)
 │ 03_analyze.py       │   analysis/trees.py (dict-based ParseTree) ; compare.py / plots.py are EMPTY stubs
 │  STAGE 3: ANALYZE   │
 └─────────┬───────────┘
           ▼  intended: results/<run_name>/ (tables, figures)   — currently only prints counts
```

Key architectural ideas:
- **Config-driven sweep over checkpoints.** `iter_configs(cfg)` yields one resolved config per HF revision (`cfg.revisions`); `run_name = <model.name>__<revision>` names every artifact of that run.
- **Backend abstraction.** `models/base.py::TextGenerator` is the interface; `models/registry.py::build_generator(cfg)` returns `VLLMGenerator` (GPU, cluster) or `HFGenerator` (transformers; CPU-friendly). Both return the same record dicts.
- **Parallelism = Slurm.** Stage 2 parallelises over revisions using `SLURM_ARRAY_TASK_ID` / `SLURM_ARRAY_TASK_COUNT` (round-robin over the revision list). Stage 1 loops over all revisions sequentially inside **one** GPU job.
- **Schema-through-pipeline.** Stage 2 *copies* every sample record and adds `parsed`; Stage 3 reads only the parse files.

---

## 3. Directory tree (with status)

Status legend: ✅ implemented & used · 🟡 implemented but stale/buggy (see §10) · ⚪ empty stub · 🗑 junk/generated

```
.
├── README.md                    ✅ documents local/cluster config selection, dry runs, and sbatch usage
├── pyproject.toml               ✅ package `treesample` (src layout, setuptools), ruff line-length 100
├── requirements.txt             ✅ CPU/core deps (numpy, pandas, torch, transformers, benepar, spacy, nltk, omegaconf, …)
├── requirements-gpu.txt         ✅ `-r requirements.txt` + `vllm>=0.6` (install ONLY on cluster GPU setup)
├── .gitignore                   ✅ ignores data/samples, data/parses, results/, .venv, hf_cache
│
├── configs/                     OmegaConf YAML (see §5)
│   ├── config.yaml              ✅ LOCAL base config (compute: local; no `revisions`; falls back to model revision)
│   ├── config_cluster.yaml      ✅ CLUSTER base config (compute: euler; 11 revisions; scratch root from `$SCRATCH`)
│   ├── model/{olmo2_1b,olmo2_7b,olmo3_7b_think_sft}.yaml   ✅ name, hf_id, revision, dtype, trust_remote_code
│   ├── sampling/default.yaml    ✅ num_samples=5, max_new_tokens=500, temperature=1.0, top_p=1.0, top_k=-1, batch_size, prompt_file, print_samples
│   ├── parser/benepar_en3.yaml  ✅ Benepar/spaCy models, parser batch size, sentence splitting, and log interval
│   └── experiment/olmo2_1b_ckpts.yaml  ✅ `sweep.revisions` accepted as an alias for `revisions`
│
├── src/treesample/              the library (installed with `pip install -e .`)
│   ├── config.py                ✅ load_config(), iter_configs()  ← central; used by all 3 scripts
│   ├── io/jsonl.py              ✅ read_jsonl() (generator), write_jsonl(path, records, append=False)
│   ├── models/
│   │   ├── base.py              ✅ TextGenerator ABC: generate(prompts, n, **sampling) -> list[dict], close()
│   │   ├── registry.py          ✅ build_generator(cfg) → HFGenerator | VLLMGenerator (lazy imports)
│   │   ├── vllm_backend.py      ✅ VLLMGenerator (cluster path; max_model_len hard-coded 10000)
│   │   └── hf_backend.py        ✅ HFGenerator (transformers, supports revision=, empty-prompt = BOS start)
│   ├── sampling/sampler.py      ✅ read_prompts(), run_sampling(cfg) → writes samples JSONL
│   ├── parsing/
│   │   ├── benepar_parser.py    ✅ config-driven BeneparParser: clean_text, parse_only_sentences, sent_list_to_dict (→ JSON trees)
│   │   └── parse_tree.py        🟡 ParseTree wrapper around live benepar spans (currently unused)
│   ├── analysis/
│   │   ├── trees.py             🟡 dict-based ParseTree (depth, count_label, count_spacy_tag, count_spacy_pos); docstring is stale/duplicated
│   │   ├── compare.py           ⚪ docstring only
│   │   └── plots.py             ⚪ docstring only
│   ├── hacky_prompt_gen.py      🟡 one-off script: raw_prompts.txt → formatted_prompts.jsonl (applies OLMo-3 chat template)
│   └── cli.py                   ⚪ docstring only (planned `treesample sample|parse|analyze`)
│
├── scripts/                     entry points (each inserts `<root>/src` into sys.path)
│   ├── 01_sample.py             ✅ stage 1; local config by default, accepts `--config` and `--print-config`
│   ├── 02_parse.py              ✅ stage 2; Slurm-array aware
│   ├── 03_analyze.py            ✅ stage 3; iterates configured revisions, currently only prints counts
│   ├── run_sweep.py             ⚪ docstring only
│   ├── setup_env.sh             ✅ venv + pip install (+ spaCy en_core_web_sm + benepar_en3); arg `cpu|gpu`
│   └── download_models.sh       🟡 `hf download` loop over 9 checkpoint revisions (step8000…step40000)
│
├── slurm/
│   ├── sample.sbatch            ✅ 1 GPU, 8 CPUs, 8G/CPU, 3 h, gpumem:23G; runs `python scripts/01_sample.py backend=vllm "$@"`
│   ├── parse.sbatch             ✅ CPU array 0-10, 11 CPUs, 4G/CPU, 1 h; selects config_cluster.yaml and forwards overrides
│   └── logs/*.out               🗑→ useful history of 3 sampling jobs (see §9); `slurm/logs/` must exist before `sbatch`
│
├── data/                        local snapshot only (gitignored: samples/, parses/) — see §6
│   ├── prompts/                 raw_prompts.txt, formatted_prompts.jsonl, prompts.txt (stale), all_prompts.jsonl (empty)
│   ├── samples/                 olmo2_1b__main.jsonl (50 rec), olmo2_1b__stage1-step110000-tokens231B.jsonl (1 rec)
│   └── parses/                  olmo2_1b__main.jsonl (50), olmo2_1b__main_old.jsonl (50, older parser), …step110000… (1)
├── results/                     (empty, .gitkeep) intended output of stage 3
├── tests/test_trees.py          ⚪ placeholder `assert True`
└── src/treesample.egg-info/, **/__pycache__/   🗑 generated, ignore
```

---

## 4. Module reference (what lives where)

### 4.1 `src/treesample/config.py` — configuration engine (most central file)
- `load_config(config_path, overrides, resolve_runtime=True) -> DictConfig`
  - Emulates Hydra with plain OmegaConf. `defaults:` list in the base YAML selects one file per *config group* (`model/`, `sampling/`, `parser/`, `experiment/`).
  - CLI overrides: `group=name` swaps a group file (only if `configs/<group>/` is a directory and key has no dot); `a.b.c=value` is an OmegaConf dotlist override. A group file whose first 3 lines contain `# @package _global_` merges at the root, otherwise under its group key.
  - Loads exactly the supplied YAML file. `parse_config_args()` handles `--config`, `--print-config`, and leaves existing `key=value` overrides intact.
  - Resolves `device=auto → cuda|cpu`, `backend=auto → vllm if cuda+vllm importable else hf`, and `model.dtype=auto → bfloat16 (cuda) | float32 (cpu)`. `resolve_runtime=False` skips hardware/backend probes for config-only dry runs.
  - Makes path templates absolute relative to the project root without resolving `${run_name}` early; `sampling.prompt_file` is also made absolute.
- `iter_configs(cfg)` — generator; uses canonical `revisions`, accepts `sweep.revisions` as an alias, or falls back to `[model.revision]`. It sets the final model revision and run name before deriving paths. Euler paths use `paths.scratch_root` (default from `$SCRATCH`) and raise a clear error if it is empty; local paths resolve from project-relative templates.

### 4.2 `src/treesample/io/jsonl.py`
`write_jsonl(path, records, append=False) -> int` (creates parent dirs, UTF-8, `ensure_ascii=False`) and `read_jsonl(path)` (lazy generator, skips blank lines). Used by sampler, hacky_prompt_gen, 02_parse, 03_analyze.

### 4.3 `src/treesample/models/*` — text generation
- `base.TextGenerator.generate(prompts, n, **sampling)` → list of records (see §7.2).
- `registry.build_generator(cfg)` reads `cfg.backend`, `cfg.model.{hf_id,revision,dtype,trust_remote_code}`, `cfg.device`, `cfg.seed`.
- `vllm_backend.VLLMGenerator`: `vllm.LLM(model=hf_id, revision, tokenizer_revision, dtype, seed, max_model_len=10000)`; empty prompt → `prompt_token_ids=[BOS]`; `hit_eos = finish_reason == "stop"`. Imports `vllm` lazily (ImportError message points to `requirements-gpu.txt`).
- `hf_backend.HFGenerator`: transformers `generate`, per-prompt loop, chunks of `batch_size` via `num_return_sequences`; strips text after first EOS.

### 4.4 `src/treesample/sampling/sampler.py`
- `read_prompts(path)` → **JSONL only** (`[rec["prompt"] for rec in read_jsonl(path)]`); the docstring still says "one prompt per line / empty line = unconditional" (stale).
- `run_sampling(cfg)` → builds generator, calls `generate(...)` with `cfg.sampling.*` and `cfg.seed`, adds metadata (`model, hf_id, revision, backend, seed, temperature, top_p, top_k, max_new_tokens`) and `full_text = prompt + text` to every record, writes `cfg.paths.samples`, prints first `print_samples`.
- Note: the generator is built **per revision** (model reloaded for every checkpoint).

### 4.5 `src/treesample/parsing/benepar_parser.py` — `BeneparParser`
- `__init__(benepar_model="benepar_en3", spacy_model="en_core_web_sm", batch_size=64, split_sentences=True)`: model names and parser options come from `configs/parser/*.yaml`. Missing dependencies/models report that `bash scripts/setup_env.sh` should be run on the login node.
- `clean_text(text)`: whitespace/zero-width-char normalisation, collapses ≥3 newlines.
- `parse_only_sentences(text)`: by default sentence-splits with spaCy (benepar disabled), then splits each sentence on `\n` and re-runs the full pipeline in configured batches; keeps only "complete sentences" (`is_complete_sentence`: top label ∈ {S, SBAR, SQ, SINV} **and** contains VERB/AUX). Returns a list of spaCy `Span`s. The second pass is retained to preserve sentence output pending equivalence checks.
- `sent_list_to_dict(sents)` / `span_to_dict(span)`: recursive conversion to JSON-serialisable nested dicts (schema in §7.3).
- `is_complete_sentence` treats missing/empty benepar labels as incomplete.

### 4.6 `src/treesample/parsing/parse_tree.py` — `ParseTree` (live-span version)
Wraps a benepar span (`sent._.labels`, `sent._.children`). Currently unused. Contains a bug: `self.parent` attribute shadows the `parent()` method.

### 4.7 `src/treesample/analysis/trees.py` — `ParseTree` (dict version, used by 03_analyze)
Wraps the *serialised* tree dict from §7.3. Methods: `depth()`, `count_label(label)`, `count_spacy_tag(tag)`, `count_spacy_pos(pos)`, `__str__`. Constructor attrs: `node`, `text`, `parent`, `children`.
⚠ **Two different classes are both called `ParseTree`** (this one and `parsing/parse_tree.py`); do not confuse them. The module docstring is duplicated and describes the *other* class / nltk, which is not used.

### 4.8 `src/treesample/hacky_prompt_gen.py` — prompt builder (run manually, needs HF tokenizer)
Reads `data/prompts/raw_prompts.txt`; keeps the first 50 lines as-is (continuation / "unconditional-style" prompts) and wraps the rest with `AutoTokenizer("allenai/OLMo-3-7B-Think-SFT").apply_chat_template(..., add_generation_prompt=True)`, then drops the first two lines of the rendered template (the system turn) via `split("\n")[2:]`. Writes `data/prompts/formatted_prompts.jsonl`. Contains a latent bug (`f.read()` called twice in the list comprehension) that happens to work. Needs the tokenizer from HF → run where the HF cache exists.

---

## 5. Config system (how settings flow)

```
configs/config.yaml (local default) or --config configs/config_cluster.yaml ──defaults──▶ model/<name>.yaml
                                            sampling/<name>.yaml
                                            parser/<name>.yaml
CLI overrides  (e.g. `backend=vllm model=olmo2_7b sampling.num_samples=3`) ──▶ OmegaConf.merge
```

Important keys: `compute` (`local`|`euler`), `backend`, `device`, `seed`, `revisions` (canonical; optional), `sweep.revisions` (compatibility alias), `run_name`, `paths.{scratch_root,samples,parses,results}`, `model.*`, `sampling.*`.

| Key | Consumed by |
|---|---|
| `model.hf_id`, `model.revision`, `model.dtype`, `model.trust_remote_code` | `models/registry.py` → backends |
| `sampling.*` (`num_samples`, `max_new_tokens`, `temperature`, `top_p`, `top_k`, `batch_size`, `print_samples`, `prompt_file`) | `sampling/sampler.py` |
| `backend`, `device`, `seed` | `config.py` (auto-resolve), `registry.py` |
| `revisions` / `sweep.revisions`, `compute` | `config.py::iter_configs` |
| `paths.scratch_root` | Euler path root; defaults to `$SCRATCH`, required when `compute=euler` |
| `paths.samples` / `paths.parses` | `01_sample.py` (write), `02_parse.py` (read samples, write parses), `03_analyze.py` (read parses); final paths include `<run_name>` |
| `paths.results` | nobody yet |
| `parser.{benepar_model,spacy_model,batch_size,split_sentences,progress_every}` | `02_parse.py` / `BeneparParser`; progress interval defaults to 50 records |
| `sweep.revisions` (experiment group) | compatibility alias read by `config.py::iter_configs` |

---

## 6. Data layout & what is where

| Location | Content | Notes |
|---|---|---|
| `data/prompts/raw_prompts.txt` | 100 lines (99 + trailing newline). Lines 1–50: plain continuation prompts (“The city was unusually quiet that morning, although”). Lines 51–99: instruction-style prompts (“Describe a city street just after a summer storm.”) | source of truth for prompt text |
| `data/prompts/formatted_prompts.jsonl` | 50 lines `{"prompt": ...}`; 25 contain OLMo chat tokens (`<\|im_start\|>user … <\|im_start\|>assistant\n<think>`) | **out of sync** with raw_prompts.txt (logs show runs with 100 and 50 prompts). Default `sampling.prompt_file` |
| `data/prompts/prompts.txt`, `all_prompts.jsonl` | 1 stale line / empty file | unused |
| `data/samples/*.jsonl`, `data/parses/*.jsonl` | small **local OLMo-2-1B** snapshots (50 records each, `max_new_tokens=4000`, 5 unique prompts) | gitignored. `*_main_old.jsonl` = older parser output (31 vs 29 sentences in record 0) |
| `$SCRATCH/data/samples/`, `$SCRATCH/data/parses/`, `$SCRATCH/results/` | **the real data** for OLMo-3-7B-Think-SFT: 11 revisions × 250 samples (50 prompts × 5) | on Euler scratch, NOT in the zip; scratch may be purged — check Euler policy |

**File naming:** `<model.name>__<revision>.jsonl`, e.g. `olmo3_7b_think_sft__step40000.jsonl`.

**Do not `cat`/read parse files in full** (13 MB for 50 records — trees are deeply nested). Inspect cheaply:
```bash
wc -l data/parses/olmo2_1b__main.jsonl
head -n1 data/samples/olmo2_1b__main.jsonl | python -c "import sys,json; r=json.loads(sys.stdin.read()); print({k:str(v)[:80] for k,v in r.items()})"
python - <<'EOF'
import json; r=json.loads(open("data/parses/olmo2_1b__main.jsonl").readline())
print(r.keys(), len(r["parsed"]), len(r["parsed"][0]))   # → 1, n_sentences
EOF
```

---

## 7. Data formats

### 7.1 Prompt file (`formatted_prompts.jsonl`)
`{"prompt": "<string>"}` per line. Empty string ⇒ unconditional generation from BOS. For OLMo-3 *Think* the chat-formatted prompts end with `<think>` (the model's reasoning section is generated and also ends up in `text`).

### 7.2 Sample record (stage 1 output)
```json
{"prompt_id": 0, "sample_id": "0-0", "prompt": "…", "text": "<generated continuation>",
 "num_new_tokens": 547, "hit_eos": true,
 "model": "olmo2_1b", "hf_id": "allenai/OLMo-2-0425-1B", "revision": "main", "backend": "vllm",
 "seed": 0, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": 4000,
 "full_text": "<prompt + text>"}
```
Types verified on local data: `prompt_id` int, `sample_id` str `"<prompt_id>-<k>"`, `hit_eos` bool.

### 7.3 Parse record (stage 2 output) = sample record + `parsed`
```
parsed : list                      # successful parses keep this legacy outer-list shape
  └─ [0] : list[sentence_tree]     # one entry per kept sentence ("complete sentences" only)
parse_error : str                  # optional; "<exception type>: <message>" when parsing failed
                                    # failed records have parsed: [] and retain all sample fields
sentence_tree / node = {
  "text": str,                     # surface text of the span
  "labels": [str, ...],            # benepar constituent label(s); unary chains give several, e.g. ["S","VP"]
  "start": int, "end": int,        # token offsets RELATIVE TO THE PER-LINE spaCy Doc, not the whole text
  "children": [node, ...],         # [] for leaves
  "token": {                       # present ONLY on leaves (single-token spans)
      "text", "benepar_pos": [..], # NOTE: holds the single-token span's constituent labels (e.g. ["ADVP"]), not a POS tag
      "spacy_pos": "ADV", "spacy_tag": "RB", "lemma": "once"}
}
```
Access pattern used by stage 3: `for rec in read_jsonl(p): for sent in rec["parsed"][0]: ParseTree(sent)`. (`03_analyze.py` iterates `rec["parsed"]` → `parsed_lines` → `parsed_line`, which is the same thing.)
`full_text` (prompt + generation) is what is parsed, so prompt sentences are parsed too; there is no field marking which sentences stem from the prompt.

---

## 8. Dependency graph

### 8.1 Python imports (internal)
```
scripts/01_sample.py  ──▶ treesample.config (load_config, iter_configs, CLI args)
                      ──▶ treesample.sampling.sampler (run_sampling; imported after dry-run check)
                              ├─▶ treesample.io.jsonl
                              └─▶ treesample.models.registry (build_generator)
                                      ├─▶ models.base            (TextGenerator)
                                      ├─▶ models.vllm_backend    (lazy; needs `vllm`)
                                      └─▶ models.hf_backend      (lazy; needs torch, transformers)
scripts/02_parse.py   ──▶ treesample.config
                      ──▶ treesample.parsing.benepar_parser (BeneparParser; imported after dry-run check)
                      ──▶ treesample.io.jsonl (imported after dry-run check)
scripts/03_analyze.py ──▶ treesample.config
                      ──▶ treesample.io.jsonl, treesample.analysis.trees (imported after dry-run check)
treesample/hacky_prompt_gen.py ──▶ treesample.io.jsonl, transformers.AutoTokenizer   (standalone, manual)
treesample.config     ──▶ omegaconf; runtime resolution optionally probes torch and `vllm`
```
No circular imports. `analysis/compare.py`, `analysis/plots.py`, `cli.py`, `scripts/run_sweep.py` import nothing (stubs).

### 8.2 Artifact (data) dependencies — what must exist before each step
```
formatted_prompts.jsonl ─▶ 01_sample ─▶ samples/<run>.jsonl ─▶ 02_parse ─▶ parses/<run>.jsonl ─▶ 03_analyze ─▶ results/<run>/
        ▲                      ▲                                    ▲
 hacky_prompt_gen.py     HF cache with that revision        spaCy en_core_web_sm + benepar_en3
 (needs HF tokenizer)    (download_models.sh, login node)   (setup_env.sh, login node)
```

### 8.3 Third-party dependencies by stage
| Stage | Hard requirements | Where |
|---|---|---|
| config | `omegaconf`, `pyyaml` | everywhere |
| 01 sample (cluster) | `vllm` (+ torch CUDA), `transformers`, HF cache | GPU node |
| 01 sample (fallback) | `torch`, `transformers` | any |
| 02 parse | `spacy` + `en_core_web_sm`, `benepar` + `benepar_en3`, `nltk`, `torch`, `torch-struct` | CPU node |
| 03 analyze | stdlib only today; planned `pandas`, `matplotlib`, `seaborn`, `scipy`, `networkx` | any |
| unlisted but needed | `jinja2>=3.1.6` (vLLM chat-template warm-up failed with 3.1.5 in all three logs; non-fatal but noisy) | add to `requirements.txt` |

---

## 9. Cluster (Euler / Slurm) details

| | `slurm/sample.sbatch` | `slurm/parse.sbatch` |
|---|---|---|
| Resources | `--gpus=1 --gres=gpumem:23G --cpus-per-task=8 --mem-per-cpu=8G --time=03:00:00` | `--cpus-per-task=11 --mem-per-cpu=4G --time=01:00:00 --array=0-10` |
| Modules | `module load stack/2024-06` + `stack/2024-06 python` + `cuda` | same, **no** `cuda` (commented out) |
| Env | `source .venv/bin/activate`, `HF_HOME=$SCRATCH/huggingface`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` | same |
| Command | `python scripts/01_sample.py backend=vllm "$@"` (wrapped in `/usr/bin/time -v`) | `python scripts/02_parse.py --config configs/config_cluster.yaml "$@"` (wrapped in `/usr/bin/time -v`) |
| Log | `slurm/logs/%x-%j.out` | `slurm/logs/%x-%j_%a.out` |
| Parallelism | 1 job loops over all revisions | array of 11 tasks; task *t* handles revisions whose index `x % N == t` |

Notes
- Submit from the project root: `sbatch slurm/sample.sbatch --config configs/config_cluster.yaml [overrides]`, `sbatch slurm/parse.sbatch`. `slurm/logs/` must already exist.
- Config-only login-node dry run (requires `$SCRATCH` for the Euler config): `.venv/bin/python scripts/01_sample.py --config configs/config_cluster.yaml --print-config`; stages 2 and 3 support the same flag. It prints `(run_name, paths.samples, paths.parses)` without importing vLLM, spaCy, benepar, or torch.
- The submitted array currently has 11 tasks (`0-10`), matching the 11 configured revisions. `02_parse.py` assigns configured revisions round-robin using the actual Slurm task count; if the config has a different number of revisions, tasks remain balanced and some may be idle.
- `02_parse.py` appends and flushes each record, skips existing `sample_id`s, and prints progress every `parser.progress_every` records (default 50) plus per-revision `ok`/`failed` totals.
- 11 CPUs are requested for parsing, but the code has no explicit multiprocessing (it parses records sequentially), so most of them are probably unused beyond torch/spaCy internal threading.
- Setup (login node): `bash scripts/setup_env.sh gpu` (venv + `pip install -r requirements-gpu.txt`, `-e .`, spaCy model, benepar model). Model download: `bash scripts/download_models.sh` — it calls `hf download` **without setting `HF_HOME`**, so unless the env var is set in the shell it fills `~/.cache/huggingface`, not `$SCRATCH/huggingface`, which is where jobs look.

### Run history recovered from `slurm/logs/` (3 sampling jobs, OLMo-3-7B-Think-SFT, vLLM 0.34, fp16)
| Job | Config | Outcome |
|---|---|---|
| 23237504 | 1 prompt × 100 samples, 400 tok, revisions main/step22000/step40000, writes `data/samples/` (relative) | finished, 10 min |
| 23262129 | 100 prompts × 10 samples, 1000 tok, 11 revisions, writes scratch | **did not finish**: log shows 2 revisions done (main, step4000) and ends while sampling step8000 (the early progress bar estimated ~2 h 45 min for that revision). Most likely killed by the 3 h limit — not confirmed by the log. |
| 23304565 | 50 prompts × 5 samples, 500 tok, 11 revisions, writes scratch | finished all 11 revisions in 1 h 16 min (≈ 7 min/revision) |
Budget hint: the heavier workload (100×10×1000) is ~4× the samples and 2× the length of the finished one, so it will not fit 11 revisions into one 3 h job; scale `num_samples`/`max_new_tokens` with care or split revisions across jobs (e.g. one revision per job).

---

## 10. Known issues / inconsistencies (remaining)

1. `benepar_parser.py` parses each sentence twice (once for splitting, once for parsing), which is slow; sentences from the *prompt* are parsed too.
2. Two classes named `ParseTree`; `parsing/parse_tree.py::ParseTree.parent` attribute shadows method; `analysis/trees.py` docstring wrong/duplicated and has unused imports (`nltk.tree`, `spacy`).
3. Prompt files out of sync (`raw_prompts.txt` 99 prompts vs `formatted_prompts.jsonl` 50; `prompts.txt` stale; `all_prompts.jsonl` empty). `hacky_prompt_gen.py` is order/format-fragile (`split("\n")[2:]`).
4. `download_models.sh` fetches step8000…step40000 only (not `main` or `step4000`, both used in `config_cluster.yaml`) and doesn't set `HF_HOME`.
5. `requirements.txt` misses `jinja2>=3.1.6`; `vllm` max_model_len is hard-coded (`vllm_backend.py:32`, tab-indented line); `sample.sbatch` contains commented-out alternatives.
6. `tests/test_trees.py` is still a placeholder; no smoke-test job exists for the cluster; `analysis/compare.py` & `plots.py` are empty stubs.
7. Sampling is not resumable: a timeout loses the revision in progress and nothing is written until `generate()` returns (all samples of a revision are held in memory).

---

## 11. Quick navigation — "if you need to … look at …"

| Task | Files |
|---|---|
| Change sampling parameters / add a model or checkpoint | `configs/sampling/default.yaml`, `configs/model/*.yaml`, `configs/config_cluster.yaml` (`revisions`), keep `slurm/parse.sbatch --array` consistent |
| Add a new generation backend | `models/base.py`, new `models/<x>_backend.py`, `models/registry.py` |
| Change what text is parsed / sentence filtering | `parsing/benepar_parser.py` (`clean_text`, `parse_only_sentences`, `is_complete_sentence`), call-site `scripts/02_parse.py` |
| Change the stored tree format | `parsing/benepar_parser.py::span_to_dict` **and** `analysis/trees.py` (consumer) **and** §7.3 of this file |
| Add a linguistic metric | `analysis/trees.py` (per-tree), `analysis/compare.py` (across runs), `analysis/plots.py`, driver `scripts/03_analyze.py` |
| Change output locations / run naming | `config.py::iter_configs`, `configs/config*.yaml::paths`, `run_name` |
| Change Slurm resources / env | `slurm/*.sbatch`, `scripts/setup_env.sh` |
| Prompts | `data/prompts/*`, `hacky_prompt_gen.py`, `configs/sampling/default.yaml::prompt_file` |
| Dependencies | `requirements.txt`, `requirements-gpu.txt`, `pyproject.toml` |

---

## 12. Conventions & maintenance

- Python ≥3.10 (cluster venv is 3.12), `from __future__ import annotations`, ruff line length 100, src layout (`pip install -e .`).
- Scripts are numbered by stage (`01_`, `02_`, `03_`) and must stay thin: parse config → loop `iter_configs` → call library function. `--print-config` is a lightweight path preview and must not import stage-specific heavy dependencies.
- Every artifact is named by `run_name = <model.name>__<revision>`.
- Records are append-compatible JSONL; **never change a field's meaning silently** — add new fields, and bump/mention it in §7.
- Keep **§3 (tree), §7 (formats), §10 (issues)** of this file current when you change code. When you fix an item in §10, delete it here in the same change.

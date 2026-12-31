# Golden files

Outputs recorded from the scripts as they were before the move into `src/llm_lab` (commit `3ee48d0`).
The tests run the package on the same inputs and compare, which shows that the restructuring did not
change what the commands compute.

| File | Recorded from | How |
|---|---|---|
| `vram_cases.json` | `tools/vram_estimator.py` | stdout for twelve argument lists |
| `subset/` | `train/make_subset.py` | stdout and written files for `train/data/sample.jsonl`, stratified and plain |
| `compare/` | `train/compare_runs.py` | stdout for the hand-written `results.jsonl` next to it |
| `train_runs.json` | `train/train_lora_hf.py`, `train/train_lora_unsloth.py` | every call made into torch, transformers, peft, trl, datasets and unsloth, with those libraries replaced by the recording fakes in `tests/fake_ml.py`; plus stdout and `results.jsonl` |
| `bench.json` | `serve/bench.py` | prompts for seed 0, percentile values, and a full run against the fake server in `tests/fake_openai.py` with a fake clock |
| `naive_server.json` | `serve/naive_server.py` | HTTP responses with the fake model in `tests/fake_generation.py` |

Progress lines that the scripts printed (`loaded ...`, `wrote ...`, `precision=...`, the benchmark header,
`first error`, `appended to ...` in the benchmark) are now log records. The tests check those lines against
the log and the remaining lines against stdout.

These files are measurements of past behaviour. Do not edit them to make a test pass.

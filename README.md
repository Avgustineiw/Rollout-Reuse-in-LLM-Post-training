# Rollout Reuse in LLM Post-Training

[Report](report.pdf)

## Reproduce the reported numbers on CPU

Use Python 3.12. Run these commands from this folder.

```bash
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows PowerShell
# Activate with source .venv/bin/activate on Linux or macOS
python -m pip install -r requirements.txt
python code/analyze.py
```

This recomputes both tables and the paired intervals from saved scores
and timings.

## Rerun training and evaluation on GPU

Use a CUDA GPU with a CUDA 12.8-compatible driver. Allow more time on different hardware, since generation speed can differ.

```bash
python -m pip install -r requirements-training.txt
python code/prepare.py --download
python code/sweep.py --prefix paper --gpu-seconds 18000
python code/analyze.py --prefix paper
```

Each bank holds four tasks with four answers each. Within each seed, all methods share the same shuffled training order.

| Method | Tasks | Updates |
|---|---:|---:|
| *Fresh* | 64 | 16 |
| *Reuse*, equal updates | 16 | 16 |
| *Reuse*, equal tasks | 64 | 64 |
| *Momentum* | 16 | 16 |

Each final model samples two answers per test problem. The 64 training tasks and 32 test problems come from separate subsets of the GSM8K training split. The analysis reports time and pass@1 as mean ± sample SD and gives paired accuracy intervals.

For *Momentum*, each bank gets one fresh GRPO update and three zero-gradient AdamW steps. Downloads and runs go in `workspace/`.



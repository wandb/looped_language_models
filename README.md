# Pruning Looped Language Models

This repository contains research code for reproducing the experiments in *The Cost of Pruning Looped Language Models* by Aakash Kumar Nain, Ayush Thakur, and Anmol Sharma, all affiliated with CoreWeave.

`looped_suite.py` covers the Ouro and Qwen-3 models, and `huginn_suite.py` covers Huginn.

## Set up

We use `uv` to manage the virtual environment. To install `uv` and create the environment:

```shell
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create a new venv and activate it
uv venv --python=3.13
source .venv/bin/activate

# 3. Install dependencies from the requirements file
uv pip install -r requirements.txt --excludes uv-excludes.txt
```

The setup excludes `sqlitedict`, which `lm-eval` uses only for its optional on-disk response cache. Both benchmark scripts score directly and save their results as JSON. Use a fresh virtual environment if you installed the previous requirements.


## Reproducing the results

All experiments ran on a single node with 8 NVIDIA RTX PRO 6000 Blackwell GPUs (96 GB each). Both scripts can run
a quick smoke test on a small subset to check that everything works (`--smoke` for `huginn_suite.py`;
`--subset 8 --cal-size 8 --cal-len 256` for `looped_suite.py`). The `--resume` option continues an interrupted run
from where it stopped. Each run writes its results and report to its `--out` folder. 

*Note: The full Huginn run takes about 12 hours.*

```shell
# ---------------------------------------------------------------------------
# looped_suite.py: Ouro, looped Qwen3, standard Qwen3. 8 GPUs, one process per GPU.
# ---------------------------------------------------------------------------

# Smoke tests (8 items per benchmark, small calibration set; use their own --out)
accelerate launch --num_processes 8 looped_suite.py --model ouro-1.4b --out runs/smoke-ouro-1.4b --subset 8 --cal-size 8 --cal-len 256
accelerate launch --num_processes 8 looped_suite.py --model qwen3-4b-loop --out runs/smoke-qwen3-4b-loop --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 --subset 8 --cal-size 8 --cal-len 256
accelerate launch --num_processes 8 looped_suite.py --model qwen3-4b-dense --out runs/smoke-qwen3-4b-dense --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 --subset 8 --cal-size 8 --cal-len 256


# Ouro-1.4B
accelerate launch --num_processes 8 looped_suite.py --model ouro-1.4b --out runs/looped-ouro-1.4b

# Ouro-2.6B
accelerate launch --num_processes 8 looped_suite.py --model ouro-2.6b --out runs/looped-ouro-2.6b --revision 1ed04250da1a9936042725d302e81c8fa2ab5abd

# Looped Qwen3-4B and Qwen3-8B (added loop: layers 16-19, 8 damped steps)
accelerate launch --num_processes 8 looped_suite.py --model qwen3-4b-loop --out runs/looped-qwen3-4b-loop --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539

accelerate launch --num_processes 8 looped_suite.py --model qwen3-8b-loop --out runs/looped-qwen3-8b-loop --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4


# Standard Qwen3-4B and Qwen3-8B (BI, PPL, Taylor+; budgets matched to the looped twin)
accelerate launch --num_processes 8 looped_suite.py --model qwen3-4b-dense --out runs/looped-qwen3-4b-dense --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539

accelerate launch --num_processes 8 looped_suite.py --model qwen3-8b-dense --out runs/looped-qwen3-8b-dense --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4


# Continue an interrupted run: same command plus --resume
accelerate launch --num_processes 8 looped_suite.py --model ouro-1.4b --out runs/looped-ouro-1.4b --resume



# ---------------------------------------------------------------------------
# huginn_suite.py: Huginn-0125 (revision pinned in the script). Needs looped_suite.py in the same folder.
# ---------------------------------------------------------------------------

# Smoke test (8 items per benchmark, 8 x 256-token calibration)
accelerate launch --num_processes 8 huginn_suite.py --out runs/huginn-smoke --bos on --smoke

# Full run: scoring, then all units on all benchmarks
accelerate launch --num_processes 8 huginn_suite.py --out runs/huginn-bos-on --bos on

# Continue an interrupted run: same command plus --resume
accelerate launch --num_processes 8 huginn_suite.py --out runs/huginn-bos-on --bos on --resume
```

**Note:** If you run out of GPU memory in the Taylor+ pass, add `--taylor-device cpu` to the command.

## Citation

If you use this code in your research, please cite the accompanying manuscript.

```bibtex
@unpublished{nain2026cost,
  author = {Nain, Aakash Kumar and Thakur, Ayush and Sharma, Anmol},
  title  = {The Cost of Pruning Looped Language Models},
  year   = {2026},
  note   = {Manuscript}
}
```

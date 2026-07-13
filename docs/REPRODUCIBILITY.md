# Reproducibility Guide

This document describes how to reproduce the reduced RepuNet experiment used in the course paper.

## Scope

The reproduction reruns the three scenarios from the original RepuNet paper:

- Prisoner's Dilemma (PD)
- Voluntary Participation / sign-up (VP)
- Trading Investment (TI)

For each scenario, the artifact supports the full RepuNet condition and the no-RepuNet baseline used in the reproduced comparison. The without-gossip and without-reputation ablations are present in the codebase but were not executed in the reduced reproduction because of LLM API cost constraints.

## Requirements

- Python 3.13+
- `uv` or `pip`
- An OpenAI-compatible LLM endpoint
- API quota sufficient for multi-agent simulations

The tested dependency list is in `pyproject.toml` and mirrored in `requirements.txt`.

## Setup

From the repository root:

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

On Windows PowerShell:

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -e .
```

If `uv` is unavailable:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## LLM Configuration

Copy the example configuration and keep the real file local:

```bash
cp utils.example.py utils.py
```

On Windows PowerShell:

```powershell
Copy-Item utils.example.py utils.py
```

Then configure the provider with environment variables or by editing the local `utils.py` file. Real API keys must never be committed. The reproduction used OpenAI-compatible free-quota providers, including Groq and Google AI Studio models, but any compatible provider can be used if model behavior is documented.

Minimum environment variables:

```bash
export OPENAI_API_KEY="..."
export LLM_MODEL="gpt-4o-mini"
export LLM_API_BASE="https://api.openai.com/v1"
export REPUNET_FS_STORAGE="./sim_storage"
```

## Smoke Test

Run a one-step baseline PD simulation:

```bash
python scripts/run_simulation.py --scenario pd --steps 1 --reputation n --gossip n --sim-name smoke_pd_no_repunet
```

Inspect the generated folder under `sim_storage/smoke_pd_no_repunet/` and the terminal/log output before running the full experiment.

## Full Reduced Reproduction

The article results were produced from the following six conditions:

```bash
python scripts/run_simulation.py --scenario pd --steps 60 --reputation y --gossip y --sim-name paper_pd_with_repunet_run1
python scripts/run_simulation.py --scenario pd --steps 60 --reputation n --gossip n --sim-name paper_pd_without_repunet_run1

python scripts/run_simulation.py --scenario sign --steps 40 --reputation y --gossip y --sim-name paper_sign_with_repunet_run1
python scripts/run_simulation.py --scenario sign --steps 40 --reputation n --gossip n --sim-name paper_sign_without_repunet_run1

python scripts/run_simulation.py --scenario invest --steps 100 --reputation y --gossip y --sim-name paper_investment_with_repunet_run1
python scripts/run_simulation.py --scenario invest --steps 100 --reputation n --gossip n --sim-name paper_investment_without_repunet_run1
```

For long runs, capture logs under `outputs/`:

```bash
python scripts/run_simulation.py --scenario pd --steps 60 --reputation y --gossip y --sim-name paper_pd_with_repunet_run1 > outputs/paper_pd_with_repunet_run1.log 2>&1
```

## Analysis

After the six runs are available, rebuild the tables and plots:

```bash
python scripts/analyze_etapa2_results.py
```

The analysis script writes generated outputs to `outputs/analysis_etapa2/`. The compact article-facing summaries are versioned under `results/` so that readers can inspect the reported values without downloading the full generated run state.

## Expected Summary

The central expected pattern is directional agreement with the original paper: each with-RepuNet condition should remain much higher than the corresponding without-RepuNet baseline. Exact values can vary because LLM outputs depend on provider, model version, API behavior, and quota-driven execution constraints.

## What Is Not Versioned

The repository intentionally excludes:

- real API keys and `utils.py`
- generated `outputs/`
- full generated run folders under `sim_storage/`
- local virtual environments and cache directories

The committed seeds under `sim_storage/*_seed/step_0` are preserved so that new executions can begin from the same initial state.

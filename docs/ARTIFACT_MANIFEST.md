# Artifact Manifest

This manifest maps the Stage 3 reproducibility requirements to concrete files in the repository.

## Source Code

| Path | Purpose |
| --- | --- |
| `start.py` | Interactive execution entrypoint. |
| `auto_run.py` | Non-interactive runner for existing simulation folders. |
| `scripts/run_simulation.py` | Main reproducible runner used by the reduced experiment. |
| `prompt_interface.py` | OpenAI-compatible LLM interface and provider rotation support. |
| `persona/` | Agent memory and persona structures. |
| `reputation/` | RepuNet reputation, gossip, and network mechanisms. |
| `without_reputation/` | Baseline support without reputation-driven mechanisms. |
| `task/` | Scenario implementations and prompt templates. |

## Seeds and Data

| Path | Purpose |
| --- | --- |
| `sim_storage/invest_seed/step_0/` | Initial seed state for Trading Investment. |
| `sim_storage/pd_game_seed/step_0/` | Initial seed state for Prisoner's Dilemma. |
| `sim_storage/sign_seed/step_0/` | Initial seed state for Voluntary Participation. |
| `sim_storage/profiles.json` | Optional reusable persona profile source. |

Generated run folders under `sim_storage/` are not versioned because they are large and provider-dependent.

## Scripts

| Path | Purpose |
| --- | --- |
| `scripts/batch_run.sh` | Batch execution template. |
| `scripts/analyze_etapa2_results.py` | Rebuilds reproduced rates, tests, secondary metrics, and plots from logs/state. |
| `scripts/check_reproduction_kit.py` | Checks whether the public artifact has the required files and no obvious local-only files tracked. |
| `scripts/package_reproduction_artifact.py` | Builds a ZIP package from tracked files for OSF/Zenodo/Figshare upload. |
| `scripts/reproduce_stage3.sh` | POSIX command template for the six reproduced conditions. |
| `scripts/reproduce_stage3.ps1` | PowerShell command template for the six reproduced conditions. |

## Environment

| Path | Purpose |
| --- | --- |
| `pyproject.toml` | Python project metadata and dependency declaration. |
| `requirements.txt` | Plain pip-compatible dependency list. |
| `utils.example.py` | Safe local configuration template without real keys. |

## Results

| Path | Purpose |
| --- | --- |
| `results/primary_rates.csv` | Article-facing final-five-round rates and confidence intervals. |
| `results/treatment_gaps.csv` | With-RepuNet versus without-RepuNet gaps and exploratory tests. |
| `results/variability_normality.csv` | Per-step variability and Shapiro-Wilk normality checks. |
| `results/secondary_metrics.csv` | Secondary mechanistic indicators from saved artifacts. |
| `results/figures/` | Article-facing trend figures. |

Full logs and generated analysis folders are excluded from Git. They can be regenerated with `scripts/analyze_etapa2_results.py` after the simulations are executed.

## Open Publication

| Path | Purpose |
| --- | --- |
| `CITATION.cff` | Citation metadata for GitHub and archival platforms. |
| `.zenodo.json` | Zenodo metadata template for DOI generation. |
| `docs/OPEN_SCIENCE_ARCHIVING.md` | Publication details for GitHub and Zenodo/OSF/Figshare. |

The Stage 3 release is archived on Zenodo:

- Record: <https://zenodo.org/records/21339618>
- Version DOI: <https://doi.org/10.5281/zenodo.21339618>
- Concept DOI: <https://doi.org/10.5281/zenodo.21339617>

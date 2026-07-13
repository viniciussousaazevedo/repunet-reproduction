# Results

This directory contains compact, versionable summaries of the reproduced experiment. The full raw logs and generated simulation states are intentionally excluded from Git because they are large and depend on local LLM execution.

## Files

| File | Description |
| --- | --- |
| `primary_rates.csv` | Final-five-round rates, original article values, reproduced values, and Wilson 95% confidence intervals. |
| `treatment_gaps.csv` | With-RepuNet versus without-RepuNet gaps, original gaps, gap changes, and exploratory two-proportion tests. |
| `variability_normality.csv` | Per-step descriptive variability and Shapiro-Wilk normality checks. |
| `secondary_metrics.csv` | Secondary mechanistic indicators extracted from saved artifacts. |
| `figures/` | Trend plots used by the article. |

To regenerate full analysis outputs after executing the simulations, run:

```bash
python scripts/analyze_etapa2_results.py
```

Generated files will be written under `outputs/analysis_etapa2/`.

"""Validate that the public reproduction kit contains the expected files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "requirements.txt",
    "utils.example.py",
    "CITATION.cff",
    ".zenodo.json",
    "docs/REPRODUCIBILITY.md",
    "docs/ARTIFACT_MANIFEST.md",
    "docs/OPEN_SCIENCE_ARCHIVING.md",
    "docs/ETAPA3_CHECKLIST.md",
    "scripts/run_simulation.py",
    "scripts/analyze_etapa2_results.py",
    "scripts/reproduce_stage3.sh",
    "scripts/reproduce_stage3.ps1",
    "scripts/package_reproduction_artifact.py",
    "sim_storage/invest_seed/step_0/reverie/meta.json",
    "sim_storage/pd_game_seed/step_0/reverie/meta.json",
    "sim_storage/sign_seed/step_0/reverie/meta.json",
    "results/README.md",
    "results/primary_rates.csv",
    "results/treatment_gaps.csv",
    "results/variability_normality.csv",
    "results/secondary_metrics.csv",
    "results/figures/rate_trend_prisoners_dilemma.png",
    "results/figures/rate_trend_voluntary_participation.png",
    "results/figures/rate_trend_trading_investment.png",
]

MUST_NOT_BE_TRACKED = [
    "utils.py",
]


def git_tracked_files() -> set[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[warn] could not list tracked files with git: {exc}")
        return set()
    return set(result.stdout.splitlines())


def main() -> int:
    missing = [path for path in REQUIRED_PATHS if not (ROOT / path).exists()]
    tracked = git_tracked_files()
    forbidden = [path for path in MUST_NOT_BE_TRACKED if path in tracked]

    if missing:
        print("[fail] missing required artifact files:")
        for path in missing:
            print(f"  - {path}")

    if forbidden:
        print("[fail] local-only files are tracked:")
        for path in forbidden:
            print(f"  - {path}")

    if missing or forbidden:
        return 1

    print("[ok] reproduction kit contains the expected public artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

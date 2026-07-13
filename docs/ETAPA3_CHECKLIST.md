# Stage 3 Checklist

This checklist maps the course Stage 3 requirements to the prepared artifact.

| Requirement | Status | Where |
| --- | --- | --- |
| Organize source code | Done | `persona/`, `reputation/`, `without_reputation/`, `task/`, `scripts/` |
| Preserve data/seeds | Done | `sim_storage/*_seed/step_0`, `sim_storage/profiles.json` |
| Provide execution scripts | Done | `scripts/run_simulation.py`, `scripts/reproduce_stage3.sh`, `scripts/reproduce_stage3.ps1` |
| Provide analysis scripts | Done | `scripts/analyze_etapa2_results.py` |
| Provide result summaries | Done | `results/*.csv`, `results/figures/` |
| Document environment | Done | `pyproject.toml`, `requirements.txt`, `utils.example.py` |
| Document how to reproduce | Done | `docs/REPRODUCIBILITY.md` |
| Document artifact contents | Done | `docs/ARTIFACT_MANIFEST.md` |
| Prepare open-publication metadata | Done | `CITATION.cff`, `.zenodo.json`, `docs/OPEN_SCIENCE_ARCHIVING.md` |
| Publish code on GitHub | Done if latest commit is pushed | `https://github.com/viniciussousaazevedo/repunet-reproduction` |
| Publish data/project on OSF/Zenodo/Figshare | Pending user account/action | Use `scripts/package_reproduction_artifact.py` and `docs/OPEN_SCIENCE_ARCHIVING.md` |
| Generate DOI | Pending archival platform | Add DOI to article after archive is public |
| Final article with reproducibility section | Done in course article draft | Attach final article in the course form |

## Submission Links To Provide

- GitHub: `https://github.com/viniciussousaazevedo/repunet-reproduction`
- Archive/DOI: add after publishing on Zenodo, OSF, Figshare, or equivalent.
- Final article: attach the final PDF/LaTeX requested by the course form.

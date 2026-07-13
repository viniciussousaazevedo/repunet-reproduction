# Open Science Archiving

The public GitHub repository is the primary code artifact:

https://github.com/viniciussousaazevedo/repunet-reproduction

The Stage 3 release is archived on Zenodo:

- Record: https://zenodo.org/records/21339618
- Version DOI: https://doi.org/10.5281/zenodo.21339618
- Concept DOI: https://doi.org/10.5281/zenodo.21339617

For future releases, the recommended archival flow is:

1. Confirm the repository is clean and pushed.
2. Run `python scripts/check_reproduction_kit.py`.
3. Build an archival ZIP with `python scripts/package_reproduction_artifact.py`.
4. Upload the ZIP or connect the GitHub repository to Zenodo, OSF, Figshare, or an equivalent open platform.
5. If the platform supports DOI generation, create a DOI and add it to the final article and submission form.

## Zenodo

The repository includes `.zenodo.json`, which pre-fills metadata when GitHub-Zenodo integration is enabled. A typical workflow is:

1. Log in to Zenodo.
2. Link the GitHub repository.
3. Create a GitHub release for the submitted version.
4. Let Zenodo archive the release and mint the DOI.
5. Update the article and the course form with the DOI.

## OSF or Figshare

If using OSF or Figshare instead:

1. Run `python scripts/package_reproduction_artifact.py`.
2. Upload the generated ZIP from `dist/`.
3. Add the GitHub repository link and the original RepuNet paper DOI in the metadata.
4. Make the project public.

## Suggested Metadata

Title: RepuNet Reproduction Artifact

Description: Reproduction artifact for the paper "Reputation as a Solution to Cooperation Collapse in LLM-based MASs". The artifact contains the adapted execution harness, seeds, scenario code, analysis scripts, documentation, and compact reproduced results used in a master's course reproduction study.

Keywords: multi-agent systems; large language models; reputation; reproducibility; cooperation collapse.

License: MIT.

Related work: https://doi.org/10.48550/arXiv.2505.05029

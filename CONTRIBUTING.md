# Contributing to OpenXAM

## Before you start

Open an issue for anything larger than a small fix, so we can agree on the approach first. The multi-tower core runs the five EasyWAM structures; a new tower or information source should start with an issue that describes its config.

This repository is public, and so is every branch and fork of it. Keep unpublished ideas, configs and results in a private repository that installs OpenXAM, and open a pull request here once they are published.

## Pull requests

- Keep each change focused, and work on a branch rather than on `main`.
- Write documentation in English, and update it in the same pull request when user-facing behavior changes.
- Do not commit datasets, checkpoints, generated outputs, credentials or machine-specific paths.
- Say in the pull request what you changed, how you checked it, and what you did not check.

Before submitting, run:

```bash
python -m pytest tests/test_core_spec.py tests/test_core_plan.py tests/test_hydra_configs.py
python -m pytest tests/test_parity_mot.py tests/test_parity_structures.py
python -m pytest tests/test_signals.py tests/test_vlm_tower.py tests/test_video_augmentation.py
python -m pytest tests/test_trainer_smoke.py tests/test_package_imports.py
git diff --check
```

## Running experiments

Follow the [experiment plan](docs/experiments.md): open an issue with the Experiment form before a run, keep your cell in the README status table current, and add final numbers to the plan's results table.

## Reporting results

Differences between training runs of the same recipe can be as large as differences between methods, so:

- Use at least two training seeds, and compare methods on the same evaluation episodes.
- State the commit, config, simulator version and number of episodes.
- Keep simulator versions fixed within a comparison. LIBERO success rates depend on the MuJoCo version.

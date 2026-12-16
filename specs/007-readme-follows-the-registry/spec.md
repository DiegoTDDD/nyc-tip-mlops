# 007: The README follows the registry

## Problem

The Results table named the champion (v3, trained on August 2026) and its AUC by hand. The monthly
retrain commits a new decision on the 20th of every month, so the README would state an old champion
the first time a challenger is promoted, or an old comparison the first time one is rejected.

## Tasks

- [x] T1 `training/readme_registry.py` renders the champion and the last decision from
      `serving_model/registry_history.json` into a `REGISTRY` block of the README.
- [x] T2 `retrain.yml` runs it after the decision and commits the README with the histories.
- [x] T3 Tests: rendering for a promoted and a rejected challenger, block replacement, and that the
      committed README matches the committed history.

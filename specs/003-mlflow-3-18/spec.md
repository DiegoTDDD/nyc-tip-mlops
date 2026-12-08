# Spec 003: mlflow 3.18.0 (CVE-2026-53995)

## Problem
The weekly audit (run 47914646809) failed: mlflow 3.17.2 has CVE-2026-53995, fixed in 3.18.0.

## Requirements
- R1 mlflow 3.18.0 in every requirements file, the logged model's requirements/conda env and the
  docker-compose MLflow server. MLmodel keeps the version that saved the model.

## Acceptance
- 42 tests pass; the audit passes.

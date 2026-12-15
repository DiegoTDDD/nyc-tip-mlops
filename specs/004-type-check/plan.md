# Plan
- `[tool.mypy]` in pyproject.toml (or mypy.ini): files, `ignore_missing_imports` for libraries without
  stubs, `check_untyped_defs`, `warn_unused_ignores`, `warn_redundant_casts`.
- `mypy==2.3.1` pinned in the dev requirements; a "Type check" step after lint.
- Fix what it finds in the code rather than silencing it: Every MLflow run id and model source is checked before use with a named error, the promotion metrics are logged only when present, and the dashboard payload and history rows are typed.

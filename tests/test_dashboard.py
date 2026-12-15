"""The dashboard renders from the committed registry, performance and drift files."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app_dashboard.py"


def test_dashboard_renders_with_readable_tables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the MLflow fallback creates mlflow.db in the working directory
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["NYC Taxi High-Tip Classifier"]
    for table in at.dataframe:
        columns = [str(c) for c in table.value.columns]
        assert all("_" not in c and c[:1].isupper() for c in columns), columns

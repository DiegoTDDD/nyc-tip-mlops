"""The batch entry points: feature table, monitoring snapshot and the deploy bundle."""

import json
import os
from pathlib import Path

import pandas as pd
from test_features import SAT, WED, raw_trips

import build_features
import build_monitoring_snapshot
import export_for_deploy

ROWS = [
    # payment, fare, tip, miles, minutes, passengers, pu, do, pickup
    (1, 20.0, 5.0, 3.0, 15, 1, 161, 237, WED),  # card, high tip
    (1, 20.0, 1.0, 3.0, 15, 2, 161, 237, SAT),  # card, low tip
    (2, 15.0, 0.0, 2.0, 10, 1, 132, 48, WED),  # cash: out of the training table, kept for drift
    (1, 0.0, 0.0, 1.0, 5, 1, 161, 237, WED),  # no fare: dropped everywhere
    (1, 30.0, 6.0, 150.0, 30, 1, 161, 237, WED),  # 150 miles: dropped as implausible
]


def test_the_feature_table_keeps_card_trips_with_a_fare(tmp_path):
    raw = tmp_path / "raw.parquet"
    raw_trips(ROWS).to_parquet(raw)
    build_features.build(str(raw), str(tmp_path / "features.parquet"))
    out = pd.read_parquet(tmp_path / "features.parquet")
    assert out["high_tip"].tolist() == [1, 0]
    assert "payment_type" not in out.columns and "tip_amount" not in out.columns


def test_the_monitoring_snapshot_keeps_every_payment_type(tmp_path):
    raw = tmp_path / "raw.parquet"
    raw_trips(ROWS).to_parquet(raw)
    build_monitoring_snapshot.build(str(raw), str(tmp_path / "snapshot.parquet"))
    out = pd.read_parquet(tmp_path / "snapshot.parquet")
    assert list(out.columns) == build_monitoring_snapshot.MONITOR_COLS
    assert sorted(out["payment_type"].tolist()) == [1, 1, 2]
    assert out["pickup_dayofweek"].tolist() == [2, 5, 2]


def test_the_deploy_bundle_holds_the_champion_and_every_version(registry, tmp_path, monkeypatch):
    out = tmp_path / "serving_model"
    monkeypatch.setattr(export_for_deploy, "TRACKING_URI", registry["uri"])
    monkeypatch.setattr(export_for_deploy, "OUT_DIR", str(out))
    previous = Path.cwd()
    os.chdir(registry["folder"])  # the store's artifacts live under ./mlruns
    try:
        export_for_deploy.main()
    finally:
        os.chdir(previous)
    champion = json.loads((out / "champion.json").read_text())["version"]
    history = json.loads((out / "registry_history.json").read_text())
    assert [row["version"] for row in history] == sorted(row["version"] for row in history)
    assert [row["version"] for row in history if row["is_champion"]] == [champion]
    assert (out / "model" / "MLmodel").exists() and (out / "zone_encodings.json").exists()

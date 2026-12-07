import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from src.modeling.continuous_train import (
    build_combined_training_set,
    check_retrain_preconditions,
    run_continuous_training,
    split_live_chronologically,
)


def _synthetic_flight_row(idx: int, rng: np.random.Generator) -> tuple[dict, str]:
    """Generate a learnable flight record where departure hour & carrier strongly separate classes."""
    day = 1 + (idx % 28)
    month = 1 + ((idx // 28) % 3)
    label_id = idx % 3
    if label_id == 0:
        label = "on_time"
        dep_time = 700 + int(rng.integers(0, 45))
        carrier = "DL"
        origin = "ATL"
        dest = "JFK"
        distance = 760.0
    elif label_id == 1:
        label = "moderate_delay"
        dep_time = 1400 + int(rng.integers(0, 45))
        carrier = "AA"
        origin = "ORD"
        dest = "LAX"
        distance = 1745.0
    else:
        label = "severe_delay"
        dep_time = 2100 + int(rng.integers(0, 45))
        carrier = "B6"
        origin = "JFK"
        dest = "SFO"
        distance = 2586.0

    arr_time = (dep_time + 200) % 2400
    features = {
        "FL_DATE": f"2026-{month:02d}-{day:02d}",
        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": origin,
        "DEST": dest,
        "ORIGIN_STATE_NM": "New York",
        "DEST_STATE_NM": "California",
        "DEP_TIME_BLK": f"{dep_time // 100:02d}00-{dep_time // 100:02d}59",
        "CRS_DEP_TIME": dep_time,
        "CRS_ARR_TIME": arr_time,
        "CRS_ELAPSED_TIME": 180.0,
        "DISTANCE": distance,
    }
    return features, label


def _write_synthetic_environment(tmp_path: Path, n_hist: int = 180, n_live: int = 180) -> dict[str, Path]:
    rng = np.random.default_rng(7)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    work_dir = tmp_path / "ct_work"
    hist_path = tmp_path / "historical.parquet"

    # Historical Parquet
    hist_rows = []
    for i in range(n_hist):
        feats, lbl = _synthetic_flight_row(i, rng)
        feats["FL_DATE"] = f"2023-12-{1 + (i % 28):02d}"
        feats["DELAY_SEVERITY"] = lbl
        hist_rows.append(feats)
    pd.DataFrame(hist_rows).to_parquet(hist_path, index=False)

    # Live JSONL logs (split across 3 batches)
    req_lines = []
    gt_lines = []
    batch_size = n_live // 3
    for b in range(3):
        bid = f"batch-{b}"
        batch_labels = []
        for r in range(batch_size):
            idx = b * batch_size + r
            feats, lbl = _synthetic_flight_row(idx, rng)
            batch_labels.append(lbl)
            req_lines.append(
                json.dumps(
                    {
                        "batch_id": bid,
                        "record_index": r,
                        "mode": "live",
                        "timestamp": f"2026-04-0{b + 1}T10:00:00Z",
                        "features": feats,
                    }
                )
            )
        gt_lines.append(
            json.dumps(
                {
                    "mode": "live",
                    "timestamp": f"2026-04-0{b + 1}T12:00:00Z",
                    "payload": {"request_id": bid, "labels": batch_labels},
                }
            )
        )

    (logs_dir / "inference_requests.jsonl").write_text("\n".join(req_lines) + "\n", encoding="utf-8")
    (logs_dir / "ground_truth_labels.jsonl").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    ct_cfg = {
        "data": {
            "historical_path": str(hist_path),
            "logs_dir": str(logs_dir),
            "requests_file": "inference_requests.jsonl",
            "labels_file": "ground_truth_labels.jsonl",
            "work_dir": str(work_dir),
            "target": "DELAY_SEVERITY",
            "labels": ["on_time", "moderate_delay", "severe_delay"],
            "exclude_sandbox": True,
            "min_live_samples": 100,
            "min_new_samples": 50,
            "max_historical_rows": 120,
            "historical_recent_only": True,
            "live_sample_weight": 3.0,
            "live_val_fraction": 0.20,
            "live_test_fraction": 0.25,
        },
        "training": {"base_config": "configs/train.yaml"},
        "validation_gate": {
            "min_macro_f1": 0.70,
            "min_macro_f1_delta": 0.05,
            "max_subgroup_f1_drop": 0.05,
            "max_fairness_gap": 0.30,
            "subgroup_columns": ["OP_UNIQUE_CARRIER", "ORIGIN"],
            "min_subgroup_size": 10,
            "promote_if_no_champion": True,
        },
        "mlflow": {
            "tracking_uri": "http://localhost:5050",
            "experiment_name": "test-ct",
            "registered_model_name": "flight-delay-model",
            "champion_alias": "staging",
            "promote_alias": "staging",
            "challenger_alias": "challenger",
        },
        "trigger": {"cooldown_minutes": 60},
    }
    cfg_path = tmp_path / "ct.yaml"
    cfg_path.write_text(yaml.safe_dump(ct_cfg), encoding="utf-8")

    return {"cfg": cfg_path, "logs_dir": logs_dir, "work_dir": work_dir, "hist": hist_path}


def test_preconditions_and_cooldown():
    now = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    data_cfg = {"min_live_samples": 500, "min_new_samples": 200}
    trigger_cfg = {"cooldown_minutes": 60}

    ok, reason = check_retrain_preconditions(
        {"matched_rows": 300, "dataset_sha256": "aaa"}, {}, data_cfg, trigger_cfg, now=now
    )
    assert ok is False and "below_min_live_samples" in reason

    # Force bypasses threshold checks
    ok, reason = check_retrain_preconditions(
        {"matched_rows": 300, "dataset_sha256": "aaa"}, {}, data_cfg, trigger_cfg, force=True, now=now
    )
    assert ok is True and reason is None

    # Active cooldown blocks retrain
    recent_state = {
        "last_trained_at": (now - timedelta(minutes=20)).isoformat(),
        "last_matched_rows": 500,
        "last_dataset_sha256": "aaa",
    }
    ok, reason = check_retrain_preconditions(
        {"matched_rows": 900, "dataset_sha256": "bbb"}, recent_state, data_cfg, trigger_cfg, now=now
    )
    assert ok is False and "cooldown_active" in reason

    # Cooldown expired, but insufficient new samples
    old_state = {
        "last_trained_at": (now - timedelta(minutes=120)).isoformat(),
        "last_matched_rows": 600,
        "last_dataset_sha256": "aaa",
    }
    ok, reason = check_retrain_preconditions(
        {"matched_rows": 700, "dataset_sha256": "bbb"}, old_state, data_cfg, trigger_cfg, now=now
    )
    assert ok is False and "below_min_new_samples" in reason


def test_chronological_split_and_sample_weights():
    df = pd.DataFrame(
        {
            "FL_DATE": [f"2026-01-{i:02d}" for i in range(1, 21)],
            "OP_UNIQUE_CARRIER": ["AA"] * 20,
            "DELAY_SEVERITY": ["on_time", "moderate_delay", "severe_delay"] * 6 + ["on_time", "moderate_delay"],
        }
    )
    tr, va, te = split_live_chronologically(df, val_fraction=0.2, test_fraction=0.25)
    assert len(tr) + len(va) + len(te) == 20
    assert tr["FL_DATE"].max() < va["FL_DATE"].min() < te["FL_DATE"].min()

    _, _, weights, _ = build_combined_training_set(
        df.iloc[:6],
        tr,
        target="DELAY_SEVERITY",
        labels=["on_time", "moderate_delay", "severe_delay"],
        live_sample_weight=3.0,
        class_weight_power=0.0,
    )
    assert np.allclose(weights[:6], 1.0)
    assert np.allclose(weights[6:], 3.0)


def test_end_to_end_continuous_training_promotion_and_rejection(tmp_path):
    env = _write_synthetic_environment(tmp_path)
    fast_params = {"n_estimators": 30, "min_child_samples": 5, "num_leaves": 15, "verbose": -1}

    # 1. Weak Champion (always predicts "on_time") -> Challenger should beat it and be promoted
    weak_champ = DummyClassifier(strategy="constant", constant="on_time")
    weak_champ.fit(np.zeros((3, 1)), ["on_time", "moderate_delay", "severe_delay"])
    champ_path = tmp_path / "weak_champion.joblib"
    joblib.dump(weak_champ, champ_path)

    report = run_continuous_training(
        ct_config_path=env["cfg"],
        champion_path=champ_path,
        trigger_reason="drift_detected",
        enable_mlflow=False,
        model_param_overrides=fast_params,
    )
    assert report["status"] == "promoted"
    assert report["validation_gate"]["approved"] is True
    assert report["metrics"]["challenger_test"]["macro_f1"] > 0.90
    assert report["metrics"]["champion_test"]["macro_f1"] < 0.30
    assert (env["work_dir"] / "latest_promoted" / "model.joblib").exists()
    assert (env["work_dir"] / "ct_state.json").exists()

    # 2. Immediate second run without --force should be skipped (cooldown)
    skipped = run_continuous_training(
        ct_config_path=env["cfg"],
        enable_mlflow=False,
        model_param_overrides=fast_params,
    )
    assert skipped["status"] == "skipped"
    assert "cooldown_active" in skipped["skip_reason"]

    # 3. Impossible gate floor (1.01) with --force -> Challenger rejected
    cfg_data = yaml.safe_load(env["cfg"].read_text(encoding="utf-8"))
    cfg_data["validation_gate"]["min_macro_f1"] = 1.01
    strict_cfg = tmp_path / "ct_strict.yaml"
    strict_cfg.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    rejected = run_continuous_training(
        ct_config_path=strict_cfg,
        champion_path=champ_path,
        trigger_reason="manual_test",
        force=True,
        enable_mlflow=False,
        model_param_overrides=fast_params,
    )
    assert rejected["status"] == "rejected"
    assert rejected["validation_gate"]["approved"] is False
    assert rejected["artifacts"]["promoted_model_path"] is None

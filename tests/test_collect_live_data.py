import json
from pathlib import Path

import pandas as pd

from src.data.collect_live_data import collect_live_dataset, hhmm_to_min
from src.features.build_features import build_preprocessor


def _write_jsonl(path: Path, records: list[dict | str]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            if isinstance(rec, str):
                fh.write(rec + "\n")
            else:
                fh.write(json.dumps(rec) + "\n")


def _sample_features(
    fl_date: str,
    carrier: str,
    origin: str,
    dest: str,
    dep: int,
    arr: int,
) -> dict:
    return {
        "FL_DATE": fl_date,
        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": origin,
        "DEST": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "CRS_ELAPSED_TIME": 180.0,
        "DISTANCE": 1100.0,
    }


def test_hhmm_to_min_edge_cases():
    assert hhmm_to_min(0) == 0
    assert hhmm_to_min(2400) == 0
    assert hhmm_to_min(1730) == 17 * 60 + 30
    assert hhmm_to_min("805.0") == 8 * 60 + 5
    assert hhmm_to_min(2599) is None
    assert hhmm_to_min(None) is None


def test_direct_id_and_fingerprint_join_with_midnight_wrap(tmp_path: Path):
    req_path = tmp_path / "inference_requests.jsonl"
    gt_path = tmp_path / "ground_truth_labels.jsonl"
    out_path = tmp_path / "live.parquet"
    summary_path = tmp_path / "summary.json"

    # Batch 1: matched via direct batch_id
    # Batch 2: matched via fingerprint (including midnight rollover: CRS_DEP=2350, DEP_DELAY=+20 -> DEP_TIME=0010)
    # Batch 3: sandbox traffic (should be excluded)
    inf_records = [
        {
            "batch_id": "batch-direct",
            "record_index": 0,
            "mode": "live",
            "predicted_severity": "on_time",
            "features": _sample_features("2026-10-02", "AA", "JFK", "LAX", 900, 1230),
        },
        {
            "batch_id": "batch-direct",
            "record_index": 1,
            "mode": "live",
            "predicted_severity": "severe_delay",
            "features": _sample_features("2026-10-02", "DL", "ATL", "ORD", 1400, 1600),
        },
        {
            "batch_id": "batch-fp",
            "record_index": 0,
            "mode": "live",
            "predicted_severity": "moderate_delay",
            "features": _sample_features("2026-10-01", "UA", "SFO", "DEN", 2350, 310),
        },
        {
            "batch_id": "batch-fp",
            "record_index": 1,
            "mode": "live",
            "predicted_severity": "on_time",
            "features": _sample_features("2026-10-01", "WN", "DAL", "HOU", 1100, 1215),
        },
        {
            "batch_id": "batch-sandbox",
            "record_index": 0,
            "mode": "sandbox",
            "predicted_severity": "on_time",
            "features": _sample_features("2026-10-03", "AA", "JFK", "MIA", 800, 1100),
        },
        "NOT VALID JSON LINE",
    ]

    gt_records = [
        {
            "timestamp": "2026-10-02T18:00:00Z",
            "payload": {
                "batch_id": "batch-direct",
                "labels": ["on_time", "severe_delay"],
            },
        },
        {
            "timestamp": "2026-10-01T20:00:00Z",
            "payload": {
                "request_id": "unknown-external-id",
                "labels": ["moderate_delay", "on_time"],
                "outcomes": [
                    {"DEP_TIME": 10, "DEP_DELAY": 20, "ARR_TIME": 325, "ARR_DELAY": 15},
                    {"DEP_TIME": 1105, "DEP_DELAY": 5, "ARR_TIME": 1215, "ARR_DELAY": 0},
                ],
            },
        },
        {
            "payload": {
                "batch_id": "batch-sandbox",
                "mode": "sandbox",
                "labels": ["on_time"],
            }
        },
    ]

    _write_jsonl(req_path, inf_records)
    _write_jsonl(gt_path, gt_records)

    df, summary = collect_live_dataset(
        requests_path=req_path,
        labels_path=gt_path,
        output_path=out_path,
        summary_path=summary_path,
    )

    assert len(df) == 4
    assert summary["matched_batches_by_id"] == 1
    assert summary["matched_batches_by_fingerprint"] == 1
    assert summary["reader_stats"]["inf_sandbox_skipped"] == 1
    assert summary["reader_stats"]["inf_malformed_lines"] == 1
    assert summary["date_min"] == "2026-10-01"
    assert summary["date_max"] == "2026-10-02"
    # Chronological order: 2026-10-01 rows precede 2026-10-02 rows
    assert list(df["FL_DATE"]) == ["2026-10-01", "2026-10-01", "2026-10-02", "2026-10-02"]
    assert out_path.exists()
    assert summary_path.exists()

    # Verify full compatibility with the training preprocessor
    reloaded = pd.read_parquet(out_path)
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(reloaded)
    assert X.shape[0] == 4
    assert X.shape[1] > 0


def test_invalid_labels_and_missing_files_handled_gracefully(tmp_path: Path):
    df, summary = collect_live_dataset(
        requests_path=tmp_path / "missing_req.jsonl",
        labels_path=tmp_path / "missing_gt.jsonl",
    )
    assert df.empty
    assert summary["matched_rows"] == 0

    req_path = tmp_path / "req.jsonl"
    gt_path = tmp_path / "gt.jsonl"
    _write_jsonl(
        req_path,
        [
            {
                "batch_id": "b1",
                "record_index": 0,
                "features": _sample_features("2026-10-05", "AA", "JFK", "LAX", 800, 1130),
            },
            {
                "batch_id": "b1",
                "record_index": 1,
                "features": _sample_features("2026-10-05", "DL", "JFK", "ATL", 900, 1130),
            },
        ],
    )
    _write_jsonl(
        gt_path,
        [
            {
                "payload": {
                    "batch_id": "b1",
                    "labels": ["on_time", "cancelled_unknown_class"],
                }
            }
        ],
    )

    df2, summary2 = collect_live_dataset(requests_path=req_path, labels_path=gt_path)
    assert len(df2) == 1
    assert df2.iloc[0]["DELAY_SEVERITY"] == "on_time"
    assert summary2["invalid_label_rows_dropped"] == 1

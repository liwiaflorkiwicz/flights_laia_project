"""Collect and join live inference requests with ground-truth labels.

Reads ``inference_requests.jsonl`` and ``ground_truth_labels.jsonl`` from the
shared inference log volume, matches batches by direct ID or schedule-time
fingerprint (mirroring ``monitoring/drift_worker/monitor.py``), filters out
sandbox traffic and invalid labels, and outputs a chronologically sorted
Parquet dataset ready for continuous training.

Usage:
    python -m src.data.collect_live_data --config configs/continuous_training.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.dates import parse_flight_dates

DEFAULT_LABELS = ("on_time", "moderate_delay", "severe_delay")

CORE_FEATURE_COLUMNS = (
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
)

OPTIONAL_FEATURE_COLUMNS = (
    "YEAR",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "ORIGIN_STATE_NM",
    "DEST_STATE_NM",
    "DEP_TIME_BLK",
)

NUMERIC_COLUMNS = (
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "YEAR",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
)

STRING_COLUMNS = (
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "ORIGIN_STATE_NM",
    "DEST_STATE_NM",
    "DEP_TIME_BLK",
)

FINGERPRINT_PROBE_LIMIT = 20
FINGERPRINT_MAX_PROBES = 10


def hhmm_to_min(val: Any) -> int | None:
    """Convert BTS HHMM integer/float (e.g. 1730, 2400) to minutes since midnight."""
    if val is None:
        return None
    try:
        iv = int(round(float(val)))
    except (ValueError, TypeError):
        return None
    if iv == 2400:
        return 0
    h, m = divmod(iv, 100)
    if not (0 <= h <= 24 and 0 <= m < 60):
        return None
    return (h * 60 + m) % 1440


def _extract_feature_map(row: dict[str, Any]) -> dict[str, Any]:
    features = row.get("features")
    if isinstance(features, dict) and features:
        return features
    return row


def _is_sandbox(record: dict[str, Any]) -> bool:
    mode = record.get("mode")
    if mode is None and isinstance(record.get("payload"), dict):
        mode = record["payload"].get("mode")
    return isinstance(mode, str) and mode.strip().lower() == "sandbox"


def load_ground_truth_batches(
    path: Path, *, exclude_sandbox: bool = True
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse ground_truth_labels.jsonl into structured batch records."""
    batches: list[dict[str, Any]] = []
    stats = {
        "gt_lines_read": 0,
        "gt_malformed_lines": 0,
        "gt_sandbox_skipped": 0,
        "gt_batches_loaded": 0,
    }
    if not path.exists():
        return batches, stats

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["gt_lines_read"] += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats["gt_malformed_lines"] += 1
                continue

            if not isinstance(rec, dict):
                stats["gt_malformed_lines"] += 1
                continue

            if exclude_sandbox and _is_sandbox(rec):
                stats["gt_sandbox_skipped"] += 1
                continue

            payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
            req_id = payload.get("request_id") or payload.get("batch_id") or rec.get("batch_id")
            labels = payload.get("labels")
            if not isinstance(labels, list) or not labels:
                continue

            probes: list[tuple[int, int, int]] = []
            outcomes = payload.get("outcomes")
            if isinstance(outcomes, list):
                limit = min(len(outcomes), FINGERPRINT_PROBE_LIMIT)
                for idx in range(limit):
                    out = outcomes[idx]
                    if not isinstance(out, dict):
                        continue
                    dep_min = hhmm_to_min(out.get("DEP_TIME"))
                    arr_min = hhmm_to_min(out.get("ARR_TIME"))
                    dep_delay = out.get("DEP_DELAY")
                    arr_delay = out.get("ARR_DELAY")
                    if (
                        dep_min is not None
                        and arr_min is not None
                        and dep_delay is not None
                        and arr_delay is not None
                    ):
                        try:
                            crs_dep = (dep_min - int(round(float(dep_delay)))) % 1440
                            crs_arr = (arr_min - int(round(float(arr_delay)))) % 1440
                        except (ValueError, TypeError):
                            continue
                        probes.append((idx, crs_dep, crs_arr))
                        if len(probes) >= FINGERPRINT_MAX_PROBES:
                            break

            batches.append(
                {
                    "req_id": str(req_id) if req_id is not None else "",
                    "labels": [str(lbl).strip() for lbl in labels],
                    "probes": probes,
                    "timestamp": rec.get("timestamp") or payload.get("timestamp"),
                }
            )
            stats["gt_batches_loaded"] += 1

    return batches, stats


def load_inference_batches(
    path: Path, *, exclude_sandbox: bool = True
) -> tuple[
    dict[str, dict[int, dict[str, Any]]],
    dict[tuple[int, int, int], set[str]],
    dict[str, int],
]:
    """Parse inference_requests.jsonl indexed by batch_id and record_index."""
    batches: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    probe_index: dict[tuple[int, int, int], set[str]] = defaultdict(set)
    stats = {
        "inf_lines_read": 0,
        "inf_malformed_lines": 0,
        "inf_sandbox_skipped": 0,
        "inf_rows_indexed": 0,
        "inf_batches_seen": 0,
    }
    if not path.exists():
        return batches, probe_index, stats

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["inf_lines_read"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["inf_malformed_lines"] += 1
                continue

            if not isinstance(row, dict):
                stats["inf_malformed_lines"] += 1
                continue

            if exclude_sandbox and _is_sandbox(row):
                stats["inf_sandbox_skipped"] += 1
                continue

            batch_id = row.get("batch_id") or row.get("request_id")
            rec_idx = row.get("record_index")
            if batch_id is None or not isinstance(rec_idx, int) or rec_idx < 0:
                continue

            bid = str(batch_id)
            features = _extract_feature_map(row)
            batches[bid][rec_idx] = {
                "features": features,
                "timestamp": row.get("timestamp"),
                "predicted_severity": row.get("predicted_severity"),
            }
            stats["inf_rows_indexed"] += 1

            if rec_idx < FINGERPRINT_PROBE_LIMIT:
                crs_dep = hhmm_to_min(features.get("CRS_DEP_TIME"))
                crs_arr = hhmm_to_min(features.get("CRS_ARR_TIME"))
                if crs_dep is not None and crs_arr is not None:
                    probe_index[(rec_idx, crs_dep, crs_arr)].add(bid)

    stats["inf_batches_seen"] = len(batches)
    return batches, probe_index, stats


def _match_gt_to_batch_id(
    gt_batch: dict[str, Any],
    inf_batches: dict[str, dict[int, dict[str, Any]]],
    probe_index: dict[tuple[int, int, int], set[str]],
    already_matched: set[str],
) -> tuple[str | None, str]:
    """Resolve a ground-truth batch to an inference batch_id."""
    req_id = gt_batch["req_id"]
    if req_id and req_id in inf_batches:
        return req_id, "id"

    probes = gt_batch["probes"]
    if not probes:
        return None, "unmatched"

    votes: Counter[str] = Counter()
    for probe in probes:
        for candidate_bid in probe_index.get(probe, ()):
            if candidate_bid not in already_matched:
                votes[candidate_bid] += 1

    if not votes:
        return None, "unmatched"

    min_required_votes = 2 if len(probes) >= 2 else 1
    expected_len = len(gt_batch["labels"])

    # Prefer highest vote count, then exact batch length match.
    ranked = sorted(
        votes.items(),
        key=lambda item: (item[1], len(inf_batches[item[0]]) == expected_len),
        reverse=True,
    )
    best_bid, best_votes = ranked[0]
    if best_votes < min_required_votes:
        return None, "unmatched"
    return best_bid, "fingerprint"


def _empty_live_dataframe(target_col: str) -> pd.DataFrame:
    columns = (
        list(CORE_FEATURE_COLUMNS)
        + list(OPTIONAL_FEATURE_COLUMNS)
        + [target_col, "_batch_id", "_record_index", "_event_ts"]
    )
    return pd.DataFrame(columns=columns)


def _normalize_dataframe(
    rows: list[dict[str, Any]], target_col: str
) -> pd.DataFrame:
    if not rows:
        return _empty_live_dataframe(target_col)

    df = pd.DataFrame(rows)
    for col in CORE_FEATURE_COLUMNS + OPTIONAL_FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = None

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in STRING_COLUMNS:
        df[col] = df[col].where(df[col].notna(), None)
        df[col] = df[col].map(lambda v: str(v) if v is not None else None)

    df[target_col] = df[target_col].astype(str)
    df["_record_index"] = df["_record_index"].astype(int)

    # Deduplicate keeping the latest matched label per (batch_id, record_index).
    df = df.drop_duplicates(subset=["_batch_id", "_record_index"], keep="last")

    # Sort chronologically by flight date (fallback to event timestamp).
    parsed_dates = parse_flight_dates(df["FL_DATE"])
    parsed_ts = pd.to_datetime(df["_event_ts"], errors="coerce", utc=True).dt.tz_localize(None)
    df["_sort_time"] = parsed_dates.fillna(parsed_ts)
    df = (
        df.sort_values(
            by=["_sort_time", "_batch_id", "_record_index"],
            kind="mergesort",
            na_position="first",
        )
        .drop(columns=["_sort_time"])
        .reset_index(drop=True)
    )

    ordered_cols = (
        list(CORE_FEATURE_COLUMNS)
        + list(OPTIONAL_FEATURE_COLUMNS)
        + [target_col, "_batch_id", "_record_index", "_event_ts"]
    )
    return df[ordered_cols]


def _compute_dataset_hash(df: pd.DataFrame, target_col: str) -> str:
    hasher = hashlib.sha256()
    if df.empty:
        return hasher.hexdigest()
    for bid, idx, lbl in zip(df["_batch_id"], df["_record_index"], df[target_col]):
        hasher.update(f"{bid}:{idx}:{lbl}\n".encode("utf-8"))
    return hasher.hexdigest()


def collect_live_dataset(
    requests_path: Path,
    labels_path: Path,
    output_path: Path | None = None,
    summary_path: Path | None = None,
    *,
    target_col: str = "DELAY_SEVERITY",
    valid_labels: Sequence[str] = DEFAULT_LABELS,
    exclude_sandbox: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a labeled live DataFrame from inference and ground-truth JSONL logs."""
    valid_set = set(valid_labels)

    gt_batches, gt_stats = load_ground_truth_batches(
        labels_path, exclude_sandbox=exclude_sandbox
    )
    inf_batches, probe_index, inf_stats = load_inference_batches(
        requests_path, exclude_sandbox=exclude_sandbox
    )

    matched_by_id = 0
    matched_by_fingerprint = 0
    unmatched_gt_batches = 0
    invalid_label_rows = 0
    missing_core_rows = 0

    matched_batch_ids: set[str] = set()
    joined_rows: list[dict[str, Any]] = []

    for gt_batch in gt_batches:
        bid, match_type = _match_gt_to_batch_id(
            gt_batch, inf_batches, probe_index, matched_batch_ids
        )
        if bid is None:
            unmatched_gt_batches += 1
            continue

        matched_batch_ids.add(bid)
        if match_type == "id":
            matched_by_id += 1
        else:
            matched_by_fingerprint += 1

        records = inf_batches[bid]
        labels = gt_batch["labels"]

        for rec_idx, rec in records.items():
            if rec_idx >= len(labels):
                continue
            label = labels[rec_idx]
            if label not in valid_set:
                invalid_label_rows += 1
                continue

            features = rec["features"]
            if not features.get("FL_DATE") or not features.get("OP_UNIQUE_CARRIER"):
                missing_core_rows += 1
                continue

            row_out: dict[str, Any] = {}
            for col in CORE_FEATURE_COLUMNS + OPTIONAL_FEATURE_COLUMNS:
                row_out[col] = features.get(col)
            row_out[target_col] = label
            row_out["_batch_id"] = bid
            row_out["_record_index"] = rec_idx
            row_out["_event_ts"] = rec.get("timestamp") or gt_batch.get("timestamp")
            joined_rows.append(row_out)

    df = _normalize_dataframe(joined_rows, target_col=target_col)

    parsed_dates = parse_flight_dates(df["FL_DATE"]) if not df.empty else pd.Series(dtype="datetime64[ns]")
    valid_dates = parsed_dates.dropna()
    date_min = str(valid_dates.min().date()) if not valid_dates.empty else None
    date_max = str(valid_dates.max().date()) if not valid_dates.empty else None

    class_counts = {lbl: 0 for lbl in valid_labels}
    if not df.empty:
        for lbl, count in df[target_col].value_counts().items():
            class_counts[str(lbl)] = int(count)

    total_rows = int(len(df))
    summary: dict[str, Any] = {
        "requests_path": str(requests_path),
        "labels_path": str(labels_path),
        "exclude_sandbox": exclude_sandbox,
        "matched_rows": total_rows,
        "matched_batches": len(matched_batch_ids),
        "matched_batches_by_id": matched_by_id,
        "matched_batches_by_fingerprint": matched_by_fingerprint,
        "unmatched_gt_batches": unmatched_gt_batches,
        "invalid_label_rows_dropped": invalid_label_rows,
        "missing_core_rows_dropped": missing_core_rows,
        "date_min": date_min,
        "date_max": date_max,
        "class_counts": class_counts,
        "class_share": {
            lbl: round(count / max(total_rows, 1), 6)
            for lbl, count in class_counts.items()
        },
        "dataset_sha256": _compute_dataset_hash(df, target_col),
        "reader_stats": {**inf_stats, **gt_stats},
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        summary["output_path"] = str(output_path)

    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/continuous_training.yaml")
    parser.add_argument("--logs-dir", default=None, help="Override data.logs_dir")
    parser.add_argument("--output", default=None, help="Override output Parquet path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    logs_dir = Path(args.logs_dir) if args.logs_dir else Path(data_cfg["logs_dir"])
    requests_path = logs_dir / data_cfg.get("requests_file", "inference_requests.jsonl")
    labels_path = logs_dir / data_cfg.get("labels_file", "ground_truth_labels.jsonl")

    work_dir = resolve_path(data_cfg.get("work_dir", "data/ct"))
    output_path = Path(args.output) if args.output else work_dir / "live_labeled.parquet"
    summary_path = output_path.parent / "live_collection_summary.json"

    _, summary = collect_live_dataset(
        requests_path=requests_path,
        labels_path=labels_path,
        output_path=output_path,
        summary_path=summary_path,
        target_col=data_cfg.get("target", "DELAY_SEVERITY"),
        valid_labels=data_cfg.get("labels", DEFAULT_LABELS),
        exclude_sandbox=bool(data_cfg.get("exclude_sandbox", True)),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

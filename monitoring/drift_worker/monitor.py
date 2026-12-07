import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from prometheus_client import Gauge, start_http_server
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score
from ct_trigger import CTTriggerController

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("flight-drift-monitor")

# Percorsi file
LOG_DIR = Path(os.getenv("INFERENCE_LOG_DIR", "/app/logs"))
INFERENCE_FILE = LOG_DIR / os.getenv("INFERENCE_FILENAME", "inference_requests.jsonl")
GT_FILE = LOG_DIR / os.getenv("GT_FILENAME", "ground_truth_labels.jsonl")
REFERENCE_DATA_PATH = os.getenv("REFERENCE_DATA_PATH", "").strip()

# Feature e sottogruppi monitorati
NUMERICAL_FEATURES = [
    c.strip()
    for c in os.getenv(
        "NUMERICAL_FEATURES",
        "DISTANCE,CRS_ELAPSED_TIME,CRS_DEP_TIME,CRS_ARR_TIME,MONTH,DAY_OF_WEEK",
    ).split(",")
    if c.strip()
]
CATEGORICAL_FEATURES = [
    c.strip()
    for c in os.getenv(
        "CATEGORICAL_FEATURES",
        "OP_UNIQUE_CARRIER,ORIGIN,DEST,DEP_TIME_BLK,ARR_TIME_BLK",
    ).split(",")
    if c.strip()
]
SUBGROUP_COLS = [
    c.strip()
    for c in os.getenv("SUBGROUP_COLS", "carrier,origin").split(",")
    if c.strip()
]

# Finestre e soglie
EVAL_WINDOW_SIZE = int(os.getenv("EVAL_WINDOW_SIZE", "100000"))
EVAL_BUFFER_MARGIN = int(os.getenv("EVAL_BUFFER_MARGIN", "50000"))
DRIFT_WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "50000"))
MIN_SUBGROUP_SIZE = int(os.getenv("MIN_SUBGROUP_SIZE", "100"))
TOP_N_SUBGROUPS = int(os.getenv("TOP_N_SUBGROUPS", "20"))
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.25"))
KS_ALPHA = float(os.getenv("KS_ALPHA", "0.05"))
F1_AVERAGE = os.getenv("F1_AVERAGE", "macro")
CHECK_INTERVAL_SEC = int(os.getenv("CHECK_INTERVAL_SEC", "60"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "8002"))

FINGERPRINT_PROBE_LIMIT = 20
FINGERPRINT_MAX_PROBES = 10
ALL_DRIFT_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Metriche Prometheus
G_MACRO_F1 = Gauge("flight_model_macro_f1", "Overall Macro F1 score on matched production labels")
G_ACCURACY = Gauge("flight_model_accuracy", "Overall accuracy on matched production labels")
G_EVAL_SAMPLES = Gauge(
    "flight_model_evaluated_samples", "Matched prediction/ground-truth samples in eval window"
)

G_SUBGROUP_F1 = Gauge(
    "flight_subgroup_f1",
    "F1 score per subgroup",
    ["subgroup_type", "subgroup_value"],
)
G_SUBGROUP_SUPPORT = Gauge(
    "flight_subgroup_support",
    "Sample count per subgroup",
    ["subgroup_type", "subgroup_value"],
)
G_SUBGROUP_F1_GAP = Gauge(
    "flight_subgroup_f1_gap",
    "Max minus Min F1 across eligible subgroups",
    ["subgroup_type"],
)

G_PSI = Gauge("flight_feature_drift_psi", "Population Stability Index per feature", ["feature"])
G_KS_PVALUE = Gauge(
    "flight_feature_drift_ks_pvalue", "KS test p-value per numerical feature", ["feature"]
)
G_DRIFT_FLAG = Gauge(
    "flight_feature_drift_detected", "1 if PSI >= threshold else 0", ["feature"]
)
G_LAST_RUN = Gauge(
    "flight_monitor_last_run_timestamp", "Unix timestamp of last completed monitoring cycle"
)


def hhmm_to_min(val: Any) -> int | None:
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


def extract_feature(row: dict[str, Any], feat: str) -> Any:
    features = row.get("features") or {}
    if feat in features:
        return features[feat]
    if feat in row:
        return row[feat]
    lower = feat.lower()
    if lower in row:
        return row[lower]
    return None


def load_external_reference(path_str: str) -> pd.DataFrame | None:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists():
        logger.warning("REFERENCE_DATA_PATH=%s non trovato: uso self-baseline dai log.", path)
        return None

    try:
        if path.is_dir():
            dataset = ds.dataset(str(path), format="parquet")
            available = [c for c in ALL_DRIFT_FEATURES if c in dataset.schema.names]
            table = dataset.to_table(columns=available)
            df = table.to_pandas()
        elif path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
            available = [c for c in ALL_DRIFT_FEATURES if c in df.columns]
            df = df[available]
        else:
            df = pd.read_csv(path)
            available = [c for c in ALL_DRIFT_FEATURES if c in df.columns]
            df = df[available]

        if len(df) > DRIFT_WINDOW_SIZE:
            df = df.sample(n=DRIFT_WINDOW_SIZE, random_state=42)
        logger.info("Caricata baseline esterna da %s (%d righe).", path, len(df))
        return df
    except Exception:
        logger.exception("Errore nel caricamento di %s: fallback su self-baseline.", path)
        return None


def load_ground_truth_batches(path: Path) -> list[dict[str, Any]]:
    gt_batches: list[dict[str, Any]] = []
    if not path.exists():
        logger.warning("File ground truth non trovato: %s", path)
        return gt_batches

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            payload = rec.get("payload") or {}
            req_id = payload.get("request_id") or payload.get("batch_id")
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
                        crs_dep = (dep_min - int(round(float(dep_delay)))) % 1440
                        crs_arr = (arr_min - int(round(float(arr_delay)))) % 1440
                        probes.append((idx, crs_dep, crs_arr))
                        if len(probes) >= FINGERPRINT_MAX_PROBES:
                            break

            gt_batches.append(
                {
                    "req_id": str(req_id) if req_id is not None else "",
                    "labels": [sys.intern(str(lbl)) for lbl in labels],
                    "probes": probes,
                }
            )

    return gt_batches


def stream_and_match(
    path: Path, gt_batches: list[dict[str, Any]], need_self_baseline: bool
) -> tuple[list[tuple], pd.DataFrame | None, pd.DataFrame]:
    raw_cap = (EVAL_WINDOW_SIZE + EVAL_BUFFER_MARGIN) if EVAL_WINDOW_SIZE > 0 else None
    raw_eval: deque[tuple] = deque(maxlen=raw_cap)

    ref_rows: list[dict[str, Any]] = []
    curr_rows: deque[dict[str, Any]] = deque(maxlen=DRIFT_WINDOW_SIZE)

    probe_index: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    seen_batches: set[str] = set()
    total_lines = 0

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            total_lines += 1

            # 1) Feature per data drift
            feat_rec = {f: extract_feature(row, f) for f in ALL_DRIFT_FEATURES}
            if need_self_baseline and len(ref_rows) < DRIFT_WINDOW_SIZE:
                ref_rows.append(feat_rec)
            curr_rows.append(feat_rec)

            # 2) Buffer leggero per join successivo con GT
            batch_id = row.get("batch_id")
            rec_idx = row.get("record_index")
            y_pred = row.get("predicted_severity")
            if batch_id is not None and isinstance(rec_idx, int) and y_pred is not None:
                bid = sys.intern(str(batch_id))
                seen_batches.add(bid)

                if rec_idx < FINGERPRINT_PROBE_LIMIT:
                    features = row.get("features") or {}
                    crs_dep = hhmm_to_min(features.get("CRS_DEP_TIME"))
                    crs_arr = hhmm_to_min(features.get("CRS_ARR_TIME"))
                    if crs_dep is not None and crs_arr is not None:
                        probe_index[(rec_idx, crs_dep, crs_arr)].append(bid)

                subgroups = tuple(
                    sys.intern(str(row.get(col) or extract_feature(row, col) or "UNKNOWN"))
                    for col in SUBGROUP_COLS
                )
                raw_eval.append((bid, rec_idx, sys.intern(str(y_pred)), *subgroups))

    # Risoluzione batch_id -> labels (1. ID diretto, 2. fingerprint oraria)
    resolved_gt: dict[str, list[str]] = {}
    matched_by_id = 0
    matched_by_fp = 0

    for gt in gt_batches:
        req_id = gt["req_id"]
        if req_id and req_id in seen_batches:
            resolved_gt[req_id] = gt["labels"]
            matched_by_id += 1
            continue

        probes = gt["probes"]
        if not probes:
            continue

        votes: Counter[str] = Counter()
        for key in probes:
            for cand_bid in probe_index.get(key, ()):
                votes[cand_bid] += 1

        if not votes:
            continue

        best_bid, best_votes = votes.most_common(1)[0]
        min_required = max(2, len(probes) // 2) if len(probes) >= 2 else 1
        if best_votes >= min_required and best_bid not in resolved_gt:
            resolved_gt[best_bid] = gt["labels"]
            matched_by_fp += 1

    # Costruzione finestra finale di valutazione
    eval_rows: list[tuple] = []
    for rec in raw_eval:
        bid, rec_idx, y_pred = rec[0], rec[1], rec[2]
        labels = resolved_gt.get(bid)
        if labels is not None and 0 <= rec_idx < len(labels):
            eval_rows.append((labels[rec_idx], y_pred, *rec[3:]))

    if EVAL_WINDOW_SIZE > 0 and len(eval_rows) > EVAL_WINDOW_SIZE:
        eval_rows = eval_rows[-EVAL_WINDOW_SIZE:]

    logger.info(
        "Letti %d record di inferenza | %d batch GT (%d match ID, %d match fingerprint) | %d record valutati",
        total_lines,
        len(gt_batches),
        matched_by_id,
        matched_by_fp,
        len(eval_rows),
    )

    if need_self_baseline:
        if total_lines < 2 * DRIFT_WINDOW_SIZE:
            all_rows = list(curr_rows)
            mid = len(all_rows) // 2
            ref_df = pd.DataFrame(all_rows[:mid]) if mid > 0 else None
            curr_df = pd.DataFrame(all_rows[mid:])
        else:
            ref_df = pd.DataFrame(ref_rows)
            curr_df = pd.DataFrame(list(curr_rows))
    else:
        ref_df = None
        curr_df = pd.DataFrame(list(curr_rows))

    return eval_rows, ref_df, curr_df


def psi_numerical(ref: pd.Series, curr: pd.Series, bins: int = 10) -> float:
    ref_vals = pd.to_numeric(ref, errors="coerce").dropna().to_numpy()
    curr_vals = pd.to_numeric(curr, errors="coerce").dropna().to_numpy()
    if len(ref_vals) == 0 or len(curr_vals) == 0:
        return float("nan")

    edges = np.unique(np.quantile(ref_vals, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.all(curr_vals == ref_vals[0]) else 1.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    curr_counts, _ = np.histogram(curr_vals, bins=edges)

    eps = 1e-6
    r = np.where(ref_counts == 0, eps, ref_counts / len(ref_vals))
    c = np.where(curr_counts == 0, eps, curr_counts / len(curr_vals))
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, curr: pd.Series) -> float:
    ref_dist = ref.dropna().astype(str).value_counts(normalize=True)
    curr_dist = curr.dropna().astype(str).value_counts(normalize=True)
    cats = ref_dist.index.union(curr_dist.index)
    if len(cats) == 0:
        return float("nan")

    eps = 1e-6
    r = np.array([max(float(ref_dist.get(k, 0.0)), eps) for k in cats])
    c = np.array([max(float(curr_dist.get(k, 0.0)), eps) for k in cats])
    return float(np.sum((c - r) * np.log(c / r)))


def compute_and_publish_drift(ref_df: pd.DataFrame | None, curr_df: pd.DataFrame) -> dict:
    if ref_df is None or ref_df.empty or curr_df.empty:
        logger.warning("Dati insufficienti per il calcolo del drift.")
        return {}

    psi_vals: dict[str, float] = {}
    ks_vals: dict[str, float] = {}
    flags: dict[str, int] = {}
    report: dict[str, Any] = {}

    for col in NUMERICAL_FEATURES:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        psi_val = psi_numerical(ref_df[col], curr_df[col])
        ref_num = pd.to_numeric(ref_df[col], errors="coerce").dropna()
        curr_num = pd.to_numeric(curr_df[col], errors="coerce").dropna()
        p_val = float(ks_2samp(ref_num, curr_num).pvalue) if len(ref_num) and len(curr_num) else 1.0
        drifted = int(not np.isnan(psi_val) and psi_val >= PSI_THRESHOLD)

        if not np.isnan(psi_val):
            psi_vals[col] = psi_val
        ks_vals[col] = p_val
        flags[col] = drifted
        report[col] = {
            "psi": round(psi_val, 5) if not np.isnan(psi_val) else None,
            "ks_pvalue": round(p_val, 5),
            "drift": bool(drifted),
        }

    for col in CATEGORICAL_FEATURES:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        psi_val = psi_categorical(ref_df[col], curr_df[col])
        drifted = int(not np.isnan(psi_val) and psi_val >= PSI_THRESHOLD)

        if not np.isnan(psi_val):
            psi_vals[col] = psi_val
        flags[col] = drifted
        report[col] = {
            "psi": round(psi_val, 5) if not np.isnan(psi_val) else None,
            "drift": bool(drifted),
        }

    G_PSI.clear()
    G_KS_PVALUE.clear()
    G_DRIFT_FLAG.clear()
    for feat, val in psi_vals.items():
        G_PSI.labels(feature=feat).set(val)
    for feat, val in ks_vals.items():
        G_KS_PVALUE.labels(feature=feat).set(val)
    for feat, val in flags.items():
        G_DRIFT_FLAG.labels(feature=feat).set(val)

    return report


def compute_and_publish_performance(eval_rows: list[tuple]) -> dict:
    if not eval_rows:
        logger.warning("Nessuna coppia (predizione, ground_truth) matchata.")
        return {}

    y_true = [r[0] for r in eval_rows]
    y_pred = [r[1] for r in eval_rows]

    macro_f1 = float(f1_score(y_true, y_pred, average=F1_AVERAGE, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    subgroup_f1_out: dict[tuple[str, str], float] = {}
    subgroup_sup_out: dict[tuple[str, str], int] = {}
    subgroup_gap_out: dict[str, float] = {}
    report: dict[str, Any] = {
        "samples": len(eval_rows),
        "macro_f1": round(macro_f1, 5),
        "accuracy": round(acc, 5),
        "subgroups": {},
    }

    for idx, col in enumerate(SUBGROUP_COLS, start=2):
        counts = Counter(r[idx] for r in eval_rows)
        eligible = [
            (val, cnt) for val, cnt in counts.most_common() if cnt >= MIN_SUBGROUP_SIZE
        ][:TOP_N_SUBGROUPS]
        eligible_set = {val for val, _ in eligible}

        buckets_true: dict[str, list[str]] = {val: [] for val in eligible_set}
        buckets_pred: dict[str, list[str]] = {val: [] for val in eligible_set}
        for r in eval_rows:
            gval = r[idx]
            if gval in eligible_set:
                buckets_true[gval].append(r[0])
                buckets_pred[gval].append(r[1])

        col_scores: dict[str, dict[str, Any]] = {}
        for gval, cnt in eligible:
            score = float(
                f1_score(buckets_true[gval], buckets_pred[gval], average=F1_AVERAGE, zero_division=0)
            )
            subgroup_f1_out[(col, gval)] = score
            subgroup_sup_out[(col, gval)] = cnt
            col_scores[gval] = {"f1": round(score, 5), "support": cnt}

        if len(col_scores) >= 2:
            vals = [v["f1"] for v in col_scores.values()]
            gap = round(max(vals) - min(vals), 5)
        else:
            gap = 0.0

        subgroup_gap_out[col] = gap
        report["subgroups"][col] = {"gap": gap, "groups": col_scores}

    G_MACRO_F1.set(macro_f1)
    G_ACCURACY.set(acc)
    G_EVAL_SAMPLES.set(len(eval_rows))

    G_SUBGROUP_F1.clear()
    G_SUBGROUP_SUPPORT.clear()
    G_SUBGROUP_F1_GAP.clear()
    for (col, gval), score in subgroup_f1_out.items():
        G_SUBGROUP_F1.labels(subgroup_type=col, subgroup_value=gval).set(score)
    for (col, gval), cnt in subgroup_sup_out.items():
        G_SUBGROUP_SUPPORT.labels(subgroup_type=col, subgroup_value=gval).set(cnt)
    for col, gap in subgroup_gap_out.items():
        G_SUBGROUP_F1_GAP.labels(subgroup_type=col).set(gap)

    return report


def file_signature(path: Path) -> tuple[int, int]:
    if not path.exists():
        return (0, 0)
    st = path.stat()
    return (st.st_size, st.st_mtime_ns)


def main() -> None:
    start_http_server(METRICS_PORT)
    logger.info("Drift & Subgroup F1 Exporter avviato su :%d/metrics", METRICS_PORT)

    external_ref = load_external_reference(REFERENCE_DATA_PATH)
    last_sig: tuple[tuple[int, int], tuple[int, int]] | None = None
    ct_trigger = CTTriggerController.from_env()

    while True:
        try:
            sig = (file_signature(INFERENCE_FILE), file_signature(GT_FILE))
            if not INFERENCE_FILE.exists():
                logger.warning("In attesa di %s...", INFERENCE_FILE)
            elif sig == last_sig:
                logger.debug("Nessuna modifica ai file di log, salto il ricalcolo.")
            else:
                t0 = time.perf_counter()
                gt_batches = load_ground_truth_batches(GT_FILE)
                eval_rows, self_ref_df, curr_df = stream_and_match(
                    INFERENCE_FILE, gt_batches, need_self_baseline=(external_ref is None)
                )
                ref_df = external_ref if external_ref is not None else self_ref_df

                drift_report = compute_and_publish_drift(ref_df, curr_df)
                perf_report = compute_and_publish_performance(eval_rows)
                G_LAST_RUN.set(time.time())
                ct_event = ct_trigger.evaluate_and_trigger(drift_report, perf_report)
                last_sig = sig

                logger.info(
                    "Ciclo completato in %.2fs | %s",
                    time.perf_counter() - t0,
                    json.dumps({"performance": perf_report, "drift": drift_report, "ct_event": ct_event}),
                )
        except Exception:
            logger.exception("Errore durante il ciclo di monitoraggio")

        time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    main()
"""Continuous training orchestrator with Champion vs Challenger validation gate.

Pipeline steps:
1. Collect live labeled flight records from inference and ground-truth logs.
2. Check volume and cooldown preconditions (bypassable via ``--force``).
3. Split live records chronologically into train / val / test.
4. Combine recent historical flights with ``live_train`` using higher sample
   weights for recent live records.
5. Train a LightGBM Challenger pipeline with early stopping on ``live_val``.
6. Evaluate both Challenger and current Champion on the same ``live_test``.
7. Run the validation gate; promote ``promote_alias`` in MLflow only if passed.

Usage:
    python -m src.modeling.continuous_train --config configs/continuous_training.yaml
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.data.collect_live_data import (
    CORE_FEATURE_COLUMNS,
    DEFAULT_LABELS,
    OPTIONAL_FEATURE_COLUMNS,
    collect_live_dataset,
)
from src.features.build_features import build_preprocessor
from src.modeling.class_weights import inverse_frequency_weights
from src.modeling.evaluate import (
    classification_metrics,
    report_text,
    save_confusion_matrix,
    subgroup_metrics,
)
from src.modeling.train import (
    flatten_params,
    git_commit,
    macro_f1_eval,
    transform_in_chunks,
)
from src.modeling.validation_gate import GateConfig, GateDecision, evaluate_validation_gate
from src.utils.config import load_config, resolve_path
from src.utils.dates import parse_flight_dates


# ---------------------------------------------------------------------------
# State & preconditions
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_ct_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_ct_state(state_path: Path, state: Mapping[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")


def check_retrain_preconditions(
    live_summary: Mapping[str, Any],
    state: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    trigger_cfg: Mapping[str, Any],
    *,
    force: bool = False,
    now: datetime | None = None,
) -> tuple[bool, str | None]:
    """Decide whether continuous training should proceed."""
    matched_rows = int(live_summary.get("matched_rows", 0))
    if matched_rows < 3:
        return False, f"insufficient_total_live_rows ({matched_rows} < 3 required for train/val/test)"

    if force:
        return True, None

    now = now or _utc_now()

    cooldown_minutes = float(trigger_cfg.get("cooldown_minutes", 60))
    last_train_at = state.get("last_trained_at")
    if cooldown_minutes > 0 and last_train_at:
        try:
            prev_dt = datetime.fromisoformat(str(last_train_at))
            if prev_dt.tzinfo is None:
                prev_dt = prev_dt.replace(tzinfo=timezone.utc)
            elapsed_min = (now - prev_dt).total_seconds() / 60.0
            if elapsed_min < cooldown_minutes:
                return (
                    False,
                    f"cooldown_active ({elapsed_min:.1f}m < {cooldown_minutes:.1f}m)",
                )
        except ValueError:
            pass

    min_live_samples = int(data_cfg.get("min_live_samples", 500))
    if matched_rows < min_live_samples:
        return (
            False,
            f"below_min_live_samples ({matched_rows} < {min_live_samples})",
        )

    min_new_samples = int(data_cfg.get("min_new_samples", 200))
    if state.get("last_trained_at"):
        prev_rows = int(state.get("last_matched_rows", 0))
        prev_hash = state.get("last_dataset_sha256")
        cur_hash = live_summary.get("dataset_sha256")
        new_rows = matched_rows - prev_rows
        if cur_hash == prev_hash and new_rows < min_new_samples:
            return False, "no_new_live_data (dataset unchanged since last run)"
        if new_rows < min_new_samples:
            return (
                False,
                f"below_min_new_samples (new={new_rows} < {min_new_samples})",
            )

    return True, None


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------


def _feature_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c != target and not c.startswith("_")]
    return df[cols]


def split_live_chronologically(
    live_df: pd.DataFrame,
    *,
    val_fraction: float = 0.20,
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered live DataFrame into train / val / test."""
    n = len(live_df)
    if n < 3:
        raise ValueError(f"Need at least 3 live rows to split into train/val/test, got {n}")
    if not (0.0 < val_fraction < 1.0 and 0.0 < test_fraction < 1.0):
        raise ValueError("val_fraction and test_fraction must be in (0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be strictly less than 1.0")

    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round(n * val_fraction)))
    if n_val + n_test >= n:
        n_test = max(1, min(n_test, n - 2))
        n_val = max(1, min(n_val, n - 1 - n_test))
    n_train = n - n_val - n_test

    live_train = live_df.iloc[:n_train].reset_index(drop=True)
    live_val = live_df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    live_test = live_df.iloc[n_train + n_val :].reset_index(drop=True)
    return live_train, live_val, live_test


def load_historical_window(
    historical_path: Path | None,
    *,
    target: str,
    valid_labels: Sequence[str],
    max_rows: int | None = 1_500_000,
    recent_only: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load a memory-bounded historical flight window from Parquet."""
    if historical_path is None or (max_rows is not None and max_rows <= 0):
        return pd.DataFrame()
    if not historical_path.exists():
        raise FileNotFoundError(f"Historical dataset not found: {historical_path}")

    pq_file = pq.ParquetFile(historical_path)
    available = set(pq_file.schema_arrow.names)
    desired = list(CORE_FEATURE_COLUMNS) + list(OPTIONAL_FEATURE_COLUMNS) + [target]
    columns = [c for c in desired if c in available]
    if target not in columns:
        raise KeyError(f"Target column {target!r} missing from {historical_path}")

    total_rows = pq_file.metadata.num_rows
    num_row_groups = pq_file.num_row_groups
    valid_set = set(valid_labels)

    if max_rows is None or total_rows <= max_rows:
        frame = pq_file.read(columns=columns).to_pandas()
    elif recent_only:
        # Read from the newest row groups backwards to avoid loading 13M+ rows into RAM.
        chunks: list[pd.DataFrame] = []
        collected = 0
        # Buffer slightly above max_rows so final date sort + tail is exact.
        target_buffer = int(max_rows * 1.1)
        for rg_idx in range(num_row_groups - 1, -1, -1):
            table = pq_file.read_row_group(rg_idx, columns=columns)
            chunk = table.to_pandas()
            chunks.append(chunk)
            collected += len(chunk)
            if collected >= target_buffer:
                break
        chunks.reverse()
        frame = pd.concat(chunks, ignore_index=True)
        del chunks
        if "FL_DATE" in frame.columns and len(frame) > max_rows:
            sort_dates = parse_flight_dates(frame["FL_DATE"])
            order = np.argsort(sort_dates.to_numpy(na_value=np.datetime64("1970-01-01")), kind="mergesort")
            frame = frame.iloc[order[-max_rows:]].reset_index(drop=True)
        elif len(frame) > max_rows:
            frame = frame.iloc[-max_rows:].reset_index(drop=True)
    else:
        rng = np.random.default_rng(random_state)
        fraction = min(1.0, (max_rows * 1.05) / max(total_rows, 1))
        chunks = []
        for rg_idx in range(num_row_groups):
            chunk = pq_file.read_row_group(rg_idx, columns=columns).to_pandas()
            mask = rng.random(len(chunk)) < fraction
            if mask.any():
                chunks.append(chunk.loc[mask])
        frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=columns)
        if len(frame) > max_rows:
            frame = frame.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    frame[target] = frame[target].astype(str)
    frame = frame.loc[frame[target].isin(valid_set)].reset_index(drop=True)
    return frame


def build_combined_training_set(
    hist_df: pd.DataFrame,
    live_train_df: pd.DataFrame,
    *,
    target: str,
    labels: Sequence[str],
    live_sample_weight: float = 3.0,
    class_weight_power: float = 0.75,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float] | None]:
    """Merge historical + live training splits and compute combined sample weights."""
    live_clean = _feature_frame(live_train_df, target).copy()
    y_live = live_train_df[target].astype(str).to_numpy()
    w_live = np.full(len(live_clean), float(live_sample_weight), dtype=np.float32)

    if hist_df.empty:
        train_df = live_clean.reset_index(drop=True)
        y_train = y_live
        source_weights = w_live
    else:
        hist_clean = _feature_frame(hist_df, target).copy()
        y_hist = hist_df[target].astype(str).to_numpy()
        w_hist = np.ones(len(hist_clean), dtype=np.float32)

        all_cols = list(dict.fromkeys(list(hist_clean.columns) + list(live_clean.columns)))
        for col in all_cols:
            if col not in hist_clean.columns:
                hist_clean[col] = None
            if col not in live_clean.columns:
                live_clean[col] = None

        train_df = pd.concat(
            [hist_clean[all_cols], live_clean[all_cols]],
            ignore_index=True,
        )
        y_train = np.concatenate([y_hist, y_live])
        source_weights = np.concatenate([w_hist, w_live])

    class_weights = inverse_frequency_weights(y_train, labels, float(class_weight_power or 0.0))
    if class_weights:
        cw_vec = np.array([class_weights.get(lbl, 1.0) for lbl in y_train], dtype=np.float32)
        sample_weights = (source_weights * cw_vec).astype(np.float32)
    else:
        sample_weights = source_weights

    return train_df, y_train, sample_weights, class_weights


# ---------------------------------------------------------------------------
# Training & Evaluation
# ---------------------------------------------------------------------------


def train_challenger_pipeline(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    *,
    base_cfg: Mapping[str, Any],
    n_live_train: int,
    random_state: int = 42,
    model_param_overrides: Mapping[str, Any] | None = None,
) -> tuple[Pipeline, int, float]:
    """Fit preprocessor + LightGBM Challenger with early stopping on live_val."""
    data_cfg = base_cfg.get("data", {})
    feat_cfg = base_cfg.get("features", {})
    model_cfg = base_cfg.get("model", {})

    chunk_size = int(data_cfg.get("chunk_size", 200_000))
    fit_sample_rows = int(data_cfg.get("fit_sample_rows", 1_000_000))

    preprocessor = build_preprocessor(
        categorical=feat_cfg.get("categorical"),
        frequency=feat_cfg.get("frequency"),
        numeric=feat_cfg.get("numeric"),
    )

    started = time.perf_counter()

    # Always include all live_train rows when fitting encoders/frequencies,
    # subsampling only the historical portion when the dataset is very large.
    if len(train_df) > fit_sample_rows:
        n_hist = len(train_df) - n_live_train
        hist_budget = max(1, fit_sample_rows - n_live_train)
        rng = np.random.default_rng(random_state)
        hist_idx = rng.choice(n_hist, size=min(n_hist, hist_budget), replace=False)
        live_idx = np.arange(n_hist, len(train_df))
        fit_idx = np.concatenate([hist_idx, live_idx])
        preprocessor.fit(train_df.iloc[fit_idx])
    else:
        preprocessor.fit(train_df)

    X_train = transform_in_chunks(train_df, preprocessor, chunk_size)
    X_val = transform_in_chunks(val_df, preprocessor, chunk_size)

    model_params = dict(model_cfg.get("params", {}))
    model_params.pop("class_weight", None)  # Already folded into sample_weights
    if model_param_overrides:
        model_params.update(model_param_overrides)

    early_stopping_rounds = int(model_cfg.get("early_stopping_rounds", 100))
    eval_metric = model_cfg.get("eval_metric", "macro_f1")
    if eval_metric == "macro_f1":
        metric_argument = macro_f1_eval
        model_params["metric"] = "None"
    else:
        metric_argument = eval_metric

    classifier = LGBMClassifier(**model_params)
    classifier.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        eval_metric=metric_argument,
        callbacks=[
            lgb.early_stopping(early_stopping_rounds,first_metric_only=True, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )

    training_seconds = time.perf_counter() - started
    best_iteration = int(getattr(classifier, "best_iteration_", classifier.n_estimators) or 0)
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("classifier", classifier)])

    del X_train, X_val
    gc.collect()

    return pipeline, best_iteration, training_seconds


def evaluate_model_on_frame(
    model: Any,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    *,
    target: str,
    labels: Sequence[str],
    subgroup_columns: Sequence[str],
    min_subgroup_size: int,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Score any sklearn-compatible pipeline on a DataFrame split."""
    X_df = _feature_frame(frame, target)
    y_pred = np.asarray(model.predict(X_df)).astype(str)

    y_proba = None
    classes = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = np.asarray(model.predict_proba(X_df))
            classes = list(getattr(model, "classes_", []))
            if not classes and hasattr(model, "named_steps") and "classifier" in model.named_steps:
                classes = list(model.named_steps["classifier"].classes_)
            if len(classes) != y_proba.shape[1]:
                y_proba, classes = None, None
        except Exception:
            y_proba, classes = None, None

    metrics = classification_metrics(
        y_true,
        y_pred,
        y_proba=y_proba,
        labels=labels,
        classes=classes,
    )
    subgroups = subgroup_metrics(
        frame,
        y_true,
        y_pred,
        columns=subgroup_columns,
        labels=labels,
        min_size=min_subgroup_size,
    )
    return metrics, subgroups, y_pred


# ---------------------------------------------------------------------------
# MLflow Registry integration
# ---------------------------------------------------------------------------


def _configure_mlflow(mlflow_cfg: Mapping[str, Any]) -> Any:
    import mlflow

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        str(mlflow_cfg.get("tracking_uri", "http://10.17.0.190:5050")),
    )
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow


def load_champion_model(
    mlflow_cfg: Mapping[str, Any],
    *,
    champion_path: Path | None = None,
    enable_mlflow: bool = True,
) -> tuple[Any | None, dict[str, Any]]:
    """Load the current Champion model from local path or MLflow Registry alias."""
    if champion_path is not None:
        if not champion_path.exists():
            raise FileNotFoundError(f"Champion path does not exist: {champion_path}")
        return joblib.load(champion_path), {
            "source": "local",
            "uri": str(champion_path),
            "version": None,
            "alias": None,
        }

    if not enable_mlflow:
        return None, {"source": "none", "uri": None, "version": None, "alias": None}

    registered_name = str(mlflow_cfg.get("registered_model_name", "flight-delay-model"))
    champion_alias = str(mlflow_cfg.get("champion_alias", "staging"))
    model_uri = f"models:/{registered_name}@{champion_alias}"

    try:
        mlflow = _configure_mlflow(mlflow_cfg)
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        mv = client.get_model_version_by_alias(registered_name, champion_alias)
        model = mlflow.sklearn.load_model(model_uri)
        return model, {
            "source": "mlflow_alias",
            "uri": model_uri,
            "version": str(mv.version),
            "run_id": mv.run_id,
            "alias": champion_alias,
        }
    except Exception as exc:
        print(
            f"INFO: No Champion found at {model_uri} ({exc}). "
            "Proceeding without a Champion baseline."
        )
        return None, {
            "source": "none",
            "uri": model_uri,
            "version": None,
            "alias": champion_alias,
            "lookup_error": str(exc),
        }


def log_and_register_ct_run(
    *,
    ct_cfg: Mapping[str, Any],
    base_cfg: Mapping[str, Any],
    pipeline: Pipeline,
    decision: GateDecision,
    val_metrics: Mapping[str, Any],
    challenger_metrics: Mapping[str, Any],
    champion_metrics: Mapping[str, Any] | None,
    champion_info: Mapping[str, Any],
    dataset_info: Mapping[str, Any],
    artifacts: Sequence[Path],
    input_example: pd.DataFrame,
    trigger_reason: str,
    dry_run: bool,
) -> dict[str, Any]:
    """Log CT run to MLflow, register Challenger, and promote alias if approved."""
    mlflow_cfg = ct_cfg.get("mlflow", {})
    mlflow = _configure_mlflow(mlflow_cfg)
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    experiment_name = str(
        mlflow_cfg.get("experiment_name", "flight-delay-continuous-training")
    )
    registered_name = str(mlflow_cfg.get("registered_model_name", "flight-delay-model"))
    challenger_alias = mlflow_cfg.get("challenger_alias", "challenger")
    promote_alias = mlflow_cfg.get("promote_alias", "staging")

    mlflow.set_experiment(experiment_name)
    run_name = f"ct-{trigger_reason}-{_utc_now().strftime('%Y%m%d-%H%M%S')}"

    result: dict[str, Any] = {
        "experiment_name": experiment_name,
        "run_id": None,
        "challenger_version": None,
        "challenger_alias_set": None,
        "promoted_alias": None,
        "dry_run": dry_run,
    }

    with mlflow.start_run(run_name=run_name) as run:
        result["run_id"] = run.info.run_id

        mlflow.log_params(flatten_params("model_", base_cfg.get("model", {}).get("params", {})))
        mlflow.log_params(
            {
                "trigger_reason": trigger_reason,
                "historical_rows": dataset_info["historical_rows"],
                "live_total_rows": dataset_info["live_total_rows"],
                "live_train_rows": dataset_info["live_train_rows"],
                "live_val_rows": dataset_info["live_val_rows"],
                "live_test_rows": dataset_info["live_test_rows"],
                "live_sample_weight": dataset_info["live_sample_weight"],
                "best_iteration": dataset_info["best_iteration"],
                "champion_version": str(champion_info.get("version") or "none"),
            }
        )

        metrics_to_log: dict[str, float] = {
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "challenger_test_macro_f1": float(challenger_metrics["macro_f1"]),
            "challenger_test_balanced_accuracy": float(challenger_metrics["balanced_accuracy"]),
            "challenger_test_accuracy": float(challenger_metrics["accuracy"]),
            "gate_approved": 1.0 if decision.approved else 0.0,
        }
        if "log_loss" in challenger_metrics:
            metrics_to_log["challenger_test_log_loss"] = float(challenger_metrics["log_loss"])
        if champion_metrics is not None:
            metrics_to_log["champion_test_macro_f1"] = float(champion_metrics["macro_f1"])
            metrics_to_log["champion_test_balanced_accuracy"] = float(
                champion_metrics["balanced_accuracy"]
            )
        if decision.macro_f1_delta is not None:
            metrics_to_log["macro_f1_delta"] = float(decision.macro_f1_delta)

        mlflow.log_metrics(metrics_to_log)

        mlflow.set_tags(
            {
                "pipeline": "continuous_training",
                "trigger_reason": trigger_reason,
                "validation_gate": "approved" if decision.approved else "rejected",
                "git_commit": git_commit() or "unknown",
                "python_version": platform.python_version(),
                "lightgbm_version": lgb.__version__,
                "dry_run": str(dry_run).lower(),
            }
        )

        for artifact in artifacts:
            if artifact.exists():
                mlflow.log_artifact(str(artifact))

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            input_example=input_example,
            registered_model_name=None if dry_run else registered_name,
            serialization_format="cloudpickle",
        )

        if not dry_run:
            client = MlflowClient()
            version = getattr(model_info, "registered_model_version", None)
            if version is None:
                versions = client.search_model_versions(
                    f"name='{registered_name}' and run_id='{run.info.run_id}'"
                )
                if versions:
                    version = versions[0].version

            if version is not None:
                version_str = str(version)
                result["challenger_version"] = version_str
                client.set_model_version_tag(
                    registered_name,
                    version_str,
                    "validation_gate",
                    "approved" if decision.approved else "rejected",
                )
                client.set_model_version_tag(
                    registered_name,
                    version_str,
                    "trigger_reason",
                    trigger_reason,
                )
                client.set_model_version_tag(
                    registered_name,
                    version_str,
                    "test_macro_f1",
                    f"{challenger_metrics['macro_f1']:.6f}",
                )

                if challenger_alias:
                    client.set_registered_model_alias(
                        registered_name, str(challenger_alias), version_str
                    )
                    result["challenger_alias_set"] = str(challenger_alias)

                if decision.approved and promote_alias:
                    client.set_registered_model_alias(
                        registered_name, str(promote_alias), version_str
                    )
                    result["promoted_alias"] = str(promote_alias)

    return result


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------


def run_continuous_training(
    *,
    ct_config_path: str | Path = "configs/continuous_training.yaml",
    logs_dir_override: Path | None = None,
    work_dir_override: Path | None = None,
    historical_path_override: Path | None = None,
    base_config_override: Path | None = None,
    champion_path: Path | None = None,
    trigger_reason: str = "manual",
    force: bool = False,
    dry_run: bool = False,
    enable_mlflow: bool = True,
    max_historical_rows_override: int | None = None,
    model_param_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full continuous training workflow and return a structured summary."""
    ct_cfg = load_config(ct_config_path)
    data_cfg = ct_cfg["data"]
    train_cfg_section = ct_cfg.get("training", {})
    gate_cfg = GateConfig.from_mapping(ct_cfg.get("validation_gate", {}))
    mlflow_cfg = ct_cfg.get("mlflow", {})
    trigger_cfg = ct_cfg.get("trigger", {})

    base_cfg_path = base_config_override or resolve_path(
        train_cfg_section.get("base_config", "configs/train.yaml")
    )
    base_cfg = load_config(base_cfg_path)

    logs_dir = logs_dir_override or Path(data_cfg["logs_dir"])
    requests_path = logs_dir / data_cfg.get("requests_file", "inference_requests.jsonl")
    labels_path = logs_dir / data_cfg.get("labels_file", "ground_truth_labels.jsonl")

    work_dir = work_dir_override or resolve_path(data_cfg.get("work_dir", "data/ct"))
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "ct_state.json"
    report_path = work_dir / "ct_report.json"

    target = str(data_cfg.get("target", "DELAY_SEVERITY"))
    labels = list(data_cfg.get("labels", DEFAULT_LABELS))
    exclude_sandbox = bool(data_cfg.get("exclude_sandbox", True))
    random_state = int(base_cfg.get("data", {}).get("split", {}).get("random_state", 42))

    # 1. Collect live labeled data
    live_df, live_summary = collect_live_dataset(
        requests_path=requests_path,
        labels_path=labels_path,
        output_path=work_dir / "live_labeled.parquet",
        summary_path=work_dir / "live_collection_summary.json",
        target_col=target,
        valid_labels=labels,
        exclude_sandbox=exclude_sandbox,
    )

    state = load_ct_state(state_path)
    should_run, skip_reason = check_retrain_preconditions(
        live_summary,
        state,
        data_cfg,
        trigger_cfg,
        force=force,
    )

    if not should_run:
        skipped_report = {
            "status": "skipped",
            "skip_reason": skip_reason,
            "trigger_reason": trigger_reason,
            "timestamp": _utc_now().isoformat(),
            "live_summary": live_summary,
        }
        report_path.write_text(json.dumps(skipped_report, indent=2), encoding="utf-8")
        return skipped_report

    # 2. Temporal split on live data
    live_train_df, live_val_df, live_test_df = split_live_chronologically(
        live_df,
        val_fraction=float(data_cfg.get("live_val_fraction", 0.20)),
        test_fraction=float(data_cfg.get("live_test_fraction", 0.25)),
    )

    # 3. Load historical window & combine with live_train
    hist_path = (
        historical_path_override
        if historical_path_override is not None
        else resolve_path(data_cfg["historical_path"])
        if data_cfg.get("historical_path")
        else None
    )
    max_hist_rows = (
        max_historical_rows_override
        if max_historical_rows_override is not None
        else data_cfg.get("max_historical_rows", 1_500_000)
    )
    if max_hist_rows is not None:
        max_hist_rows = int(max_hist_rows)

    hist_df = load_historical_window(
        hist_path,
        target=target,
        valid_labels=labels,
        max_rows=max_hist_rows,
        recent_only=bool(data_cfg.get("historical_recent_only", True)),
        random_state=random_state,
    )

    live_weight = float(data_cfg.get("live_sample_weight", 3.0))
    class_weight_power = float(base_cfg.get("model", {}).get("class_weight_power", 0.75) or 0.0)

    train_df, y_train, sample_weights, class_weights = build_combined_training_set(
        hist_df,
        live_train_df,
        target=target,
        labels=labels,
        live_sample_weight=live_weight,
        class_weight_power=class_weight_power,
    )
    n_hist_rows = int(len(hist_df))
    del hist_df
    gc.collect()

    y_val = live_val_df[target].astype(str).to_numpy()
    y_test = live_test_df[target].astype(str).to_numpy()

    # 4. Train Challenger pipeline
    challenger_pipeline, best_iteration, training_seconds = train_challenger_pipeline(
        train_df=train_df,
        y_train=y_train,
        sample_weights=sample_weights,
        val_df=_feature_frame(live_val_df, target),
        y_val=y_val,
        base_cfg=base_cfg,
        n_live_train=len(live_train_df),
        random_state=random_state,
        model_param_overrides=model_param_overrides,
    )
    del train_df
    gc.collect()

    # 5. Evaluate Challenger on live_val and live_test
    val_metrics, val_subgroups, _ = evaluate_model_on_frame(
        challenger_pipeline,
        live_val_df,
        y_val,
        target=target,
        labels=labels,
        subgroup_columns=gate_cfg.subgroup_columns,
        min_subgroup_size=gate_cfg.min_subgroup_size,
    )
    challenger_metrics, challenger_subgroups, challenger_pred_test = evaluate_model_on_frame(
        challenger_pipeline,
        live_test_df,
        y_test,
        target=target,
        labels=labels,
        subgroup_columns=gate_cfg.subgroup_columns,
        min_subgroup_size=gate_cfg.min_subgroup_size,
    )

    # 6. Load and evaluate Champion on the exact same live_test split
    champion_model, champion_info = load_champion_model(
        mlflow_cfg,
        champion_path=champion_path,
        enable_mlflow=enable_mlflow,
    )
    champion_metrics: dict[str, Any] | None = None
    champion_subgroups: dict[str, Any] | None = None
    if champion_model is not None:
        champion_metrics, champion_subgroups, _ = evaluate_model_on_frame(
            champion_model,
            live_test_df,
            y_test,
            target=target,
            labels=labels,
            subgroup_columns=gate_cfg.subgroup_columns,
            min_subgroup_size=gate_cfg.min_subgroup_size,
        )

    # 7. Validation Gate
    pred_arr = np.asarray(challenger_pred_test, dtype=str)
    challenger_pred_shares = {
        lbl: (float(np.mean(pred_arr == lbl)) if len(pred_arr) > 0 else 0.0)
        for lbl in labels
    }
    decision = evaluate_validation_gate(
        challenger_metrics=challenger_metrics,
        challenger_subgroups=challenger_subgroups,
        champion_metrics=champion_metrics,
        champion_subgroups=champion_subgroups,
        challenger_pred_shares=challenger_pred_shares,
        config=gate_cfg,
    )

    # 8. Save local CT artifacts
    challenger_dir = work_dir / "latest_challenger"
    challenger_dir.mkdir(parents=True, exist_ok=True)
    challenger_model_path = challenger_dir / "model.joblib"
    challenger_cm_path = challenger_dir / "confusion_matrix_live_test.png"
    challenger_txt_report_path = challenger_dir / "classification_report_live_test.txt"

    joblib.dump(challenger_pipeline, challenger_model_path)
    save_confusion_matrix(
        y_test,
        challenger_pred_test,
        challenger_cm_path,
        "Challenger confusion matrix (live hold-out test)",
        labels,
    )
    challenger_txt_report_path.write_text(
        report_text(y_test, challenger_pred_test, labels),
        encoding="utf-8",
    )

    promoted_local_path: str | None = None
    if decision.approved and not dry_run:
        promoted_dir = work_dir / "latest_promoted"
        promoted_dir.mkdir(parents=True, exist_ok=True)
        promoted_model_file = promoted_dir / "model.joblib"
        joblib.dump(challenger_pipeline, promoted_model_file)
        promoted_local_path = str(promoted_model_file)

    dataset_info = {
        "historical_rows": n_hist_rows,
        "live_total_rows": int(len(live_df)),
        "live_train_rows": int(len(live_train_df)),
        "live_val_rows": int(len(live_val_df)),
        "live_test_rows": int(len(live_test_df)),
        "live_sample_weight": live_weight,
        "class_weights": class_weights,
        "best_iteration": best_iteration,
        "training_seconds": round(training_seconds, 2),
    }

    ct_report: dict[str, Any] = {
        "status": "promoted" if (decision.approved and not dry_run) else (
            "approved_dry_run" if decision.approved else "rejected"
        ),
        "trigger_reason": trigger_reason,
        "timestamp": _utc_now().isoformat(),
        "dry_run": dry_run,
        "dataset": dataset_info,
        "live_summary": live_summary,
        "champion": champion_info,
        "metrics": {
            "challenger_val": val_metrics,
            "challenger_test": challenger_metrics,
            "champion_test": champion_metrics,
        },
        "subgroups": {
            "challenger_val": val_subgroups,
            "challenger_test": challenger_subgroups,
            "champion_test": champion_subgroups,
        },
        "validation_gate": decision.to_dict(),
        "artifacts": {
            "challenger_model_path": str(challenger_model_path),
            "promoted_model_path": promoted_local_path,
            "confusion_matrix_path": str(challenger_cm_path),
            "classification_report_path": str(challenger_txt_report_path),
        },
        "mlflow": None,
    }
    report_path.write_text(json.dumps(ct_report, indent=2), encoding="utf-8")

    # 9. MLflow logging & Registry alias management
    if enable_mlflow:
        try:
            mlflow_result = log_and_register_ct_run(
                ct_cfg=ct_cfg,
                base_cfg=base_cfg,
                pipeline=challenger_pipeline,
                decision=decision,
                val_metrics=val_metrics,
                challenger_metrics=challenger_metrics,
                champion_metrics=champion_metrics,
                champion_info=champion_info,
                dataset_info=dataset_info,
                artifacts=[report_path, challenger_cm_path, challenger_txt_report_path],
                input_example=_feature_frame(live_val_df.head(3), target),
                trigger_reason=trigger_reason,
                dry_run=dry_run,
            )
            ct_report["mlflow"] = mlflow_result
            report_path.write_text(json.dumps(ct_report, indent=2), encoding="utf-8")
        except Exception as exc:
            ct_report["mlflow"] = {"error": str(exc)}
            report_path.write_text(json.dumps(ct_report, indent=2), encoding="utf-8")
            print(f"WARNING: MLflow logging/registration failed ({exc}). Local artifacts saved.")

    # 10. Update CT state (unless dry-run)
    if not dry_run:
        new_state = {
            "last_trained_at": ct_report["timestamp"],
            "last_status": ct_report["status"],
            "last_trigger_reason": trigger_reason,
            "last_matched_rows": int(live_summary["matched_rows"]),
            "last_dataset_sha256": live_summary.get("dataset_sha256"),
            "last_approved": decision.approved,
            "last_challenger_macro_f1": decision.challenger_macro_f1,
            "last_champion_macro_f1": decision.champion_macro_f1,
            "last_promoted_version": (
                ct_report["mlflow"].get("challenger_version")
                if isinstance(ct_report.get("mlflow"), dict) and decision.approved
                else state.get("last_promoted_version")
            ),
            "last_run_id": (
                ct_report["mlflow"].get("run_id")
                if isinstance(ct_report.get("mlflow"), dict)
                else None
            ),
        }
        save_ct_state(state_path, new_state)

    return ct_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/continuous_training.yaml")
    parser.add_argument("--logs-dir", default=None, help="Override data.logs_dir")
    parser.add_argument("--work-dir", default=None, help="Override data.work_dir")
    parser.add_argument("--historical-path", default=None, help="Override data.historical_path")
    parser.add_argument("--champion-path", default=None, help="Local joblib Champion for offline comparison")
    parser.add_argument("--trigger-reason", default="manual")
    parser.add_argument("--force", action="store_true", help="Bypass sample count and cooldown checks")
    parser.add_argument("--dry-run", action="store_true", help="Train and evaluate without promoting or updating state")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging and Registry calls")
    parser.add_argument("--max-historical-rows", type=int, default=None, help="Override max historical rows (0 = live only)")
    parser.add_argument("--n-estimators", type=int, default=None, help="Override LightGBM n_estimators")
    args = parser.parse_args()

    model_overrides = {"n_estimators": args.n_estimators} if args.n_estimators is not None else None

    report = run_continuous_training(
        ct_config_path=args.config,
        logs_dir_override=Path(args.logs_dir) if args.logs_dir else None,
        work_dir_override=Path(args.work_dir) if args.work_dir else None,
        historical_path_override=Path(args.historical_path) if args.historical_path else None,
        champion_path=Path(args.champion_path) if args.champion_path else None,
        trigger_reason=args.trigger_reason,
        force=args.force,
        dry_run=args.dry_run,
        enable_mlflow=not args.no_mlflow,
        max_historical_rows_override=args.max_historical_rows,
        model_param_overrides=model_overrides,
    )

    summary_out = {
        "status": report["status"],
        "trigger_reason": report["trigger_reason"],
        "skip_reason": report.get("skip_reason"),
        "validation_gate": report.get("validation_gate"),
        "mlflow": report.get("mlflow"),
    }
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()

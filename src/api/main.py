import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse

from src.api.schemas import BatchInferenceRequest, BatchInferenceResponse
from src.monitoring.logger import log_inference_batch, log_labels_payload
import time
from prometheus_fastapi_instrumentator import Instrumentator
from src.monitoring.metrics import (MODEL_LOADED, LABELS_BATCHES_RECEIVED, record_live_predictions,)

# paths and variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_MODEL = PROJECT_ROOT / "models" / "model.joblib"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://10.17.0.190:5050")
MODEL_URI = os.getenv("MODEL_URI", "models:/flight-delay-model/latest")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH")  # only for CI testing

model_pipeline = None
load_error = None
MODEL_LOADED.set(0) # stato iniziale prima del caricamento

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifact into memory on application startup (MLflow Registry or local fallback)."""
    global model_pipeline, load_error

    print(MODEL_URI)
    print(LOCAL_MODEL_PATH)

    try:
        if LOCAL_MODEL_PATH:
            # only ci tests
            model_pipeline = joblib.load(LOCAL_MODEL_PATH)
            print(f"MODEL LOADED LOCALLY (CI MODE): {type(model_pipeline)}")
        else:
            # production flow
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            model_pipeline = mlflow.sklearn.load_model(MODEL_URI)
            print(f"MODEL LOADED FROM MLFLOW ({MODEL_URI}): {type(model_pipeline)}")

        load_error = None
        MODEL_LOADED.set(1)  # modello caricato correttamente
    except Exception as e:
        model_pipeline = None
        load_error = repr(e)
        MODEL_LOADED.set(0)
        print(f"MODEL LOADING FAILED: {load_error}")

    yield

    MODEL_LOADED.set(0)

    # memory cleaning
    model_pipeline = None


app = FastAPI(
    title="BTS Flight Delay Severity Inference API",
    version="0.1.0",
    lifespan=lifespan,
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Check API operational status and model load state."""
    return {
        "status": "ok",
        "model_loaded": str(model_pipeline is not None),
        "debug_error": load_error or "none",
    }


@app.get("/", include_in_schema=False)
def root_redirect():
    """Redirect root path directly to OpenAPI interactive documentation."""
    return RedirectResponse(url="/docs")


@app.post(
    "/classify",
    tags=["Inference"],
    response_model=BatchInferenceResponse,
    status_code=status.HTTP_200_OK,
)
def classify_flights(payload: BatchInferenceRequest) -> BatchInferenceResponse:

    """Predict delay severity classes for a batch of flight records."""
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    if not payload.instances:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="instances cannot be empty",
        )

    try:
        start_time = time.perf_counter()
        df_input = pd.DataFrame(payload.instances)
        raw_predictions = model_pipeline.predict(df_input)
        latency_ms = round ((time.perf_counter() - start_time) * 1000, 2)
        predictions = [str(p) for p in raw_predictions]
        request_mode = (payload.mode or "live").lower()

        # Logging dei metadati isolato e attivo solo in modalita live
        if request_mode == "live":
            try:
                log_inference_batch(payload.instances, predictions, latency_ms = latency_ms)
            except Exception as log_err:
                print(f"WARNING: metadata logging failed: {log_err}")
            try:
                record_live_predictions(payload.instances, predictions)
            except Exception as metric_err:
                print(f"WARNING: prometheus metrics failed: {metric_err}")

        return BatchInferenceResponse(classifications=predictions)

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"data processing error: {str(e)}",
        )


@app.post("/labels", tags=["Monitoring"], status_code=status.HTTP_200_OK)
def receive_labels(payload: Dict[str, Any]) -> Dict[str, str]:
    """Receive ground-truth arrival delay labels from the evaluation server."""
    request_mode = str(payload.get("mode", "live")).lower()

    if request_mode == "live":
        try:
            log_labels_payload(payload)
        except Exception as log_err:
            print(f"WARNING: labels logging failed: {log_err}")

        try:
            LABELS_BATCHES_RECEIVED.inc()
        except Exception as metric_err:
            print(f"WARNING: labels metric failed: {metric_err}")
    else:
        print(
            f"SANDBOX /labels received (ignored by live monitoring). Keys: {list(payload.keys())}"
        )

    return {"status": "received", "mode": request_mode}
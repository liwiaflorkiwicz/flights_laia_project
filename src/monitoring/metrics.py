from typing import Any, Dict, List
from prometheus_client import Counter, Gauge

# Stato modello (1 = caricato, 0 = errore)
MODEL_LOADED = Gauge(
    "flight_model_loaded",
    "Indica se il modello di inferenza e caricato in memoria (1=si, 0=no)",
)

# Metriche live aggiornate a ogni chiamata a /classify in modalita live
PREDICTIONS_TOTAL = Counter(
    "flight_predictions_total",
    "Numero totale di predizioni live per classe di severita",
    ["predicted_class"],
)

PREDICTIONS_BY_CARRIER = Counter(
    "flight_predictions_by_carrier_total",
    "Predizioni live per compagnia aerea (OP_UNIQUE_CARRIER) e classe",
    ["carrier", "predicted_class"],
)

PREDICTIONS_BY_ORIGIN = Counter(
    "flight_predictions_by_origin_total",
    "Predizioni live per aeroporto di origine (ORIGIN) e classe",
    ["origin", "predicted_class"],
)

# Contatore ricezione ground-truth label su /labels
LABELS_BATCHES_RECEIVED = Counter(
    "flight_labels_batches_received_total",
    "Numero di payload ground-truth ricevuti su /labels in modalita live",
)

# Gauge ML per performance ritardate, sottogruppi e drift
# (verranno popolati dallo script di monitoring / valutazione delayed labels)
MODEL_MACRO_F1 = Gauge(
    "flight_model_macro_f1",
    "Macro-F1 globale calcolata sulle ground-truth label",
)

MODEL_ACCURACY = Gauge(
    "flight_model_accuracy",
    "Accuracy globale calcolata sulle ground-truth label",
)

SUBGROUP_F1 = Gauge(
    "flight_subgroup_f1",
    "Macro-F1 per sottogruppo (carrier o origin)",
    ["subgroup_type", "subgroup_value"],
)

FEATURE_DRIFT_PSI = Gauge(
    "flight_feature_drift_psi",
    "Population Stability Index (PSI) per feature di input",
    ["feature_name"],
)


def record_live_predictions(
    instances: List[Dict[str, Any]],
    predictions: List[str],
) -> None:
    """Aggiorna i contatori Prometheus per un batch di predizioni live."""
    for instance, pred in zip(instances, predictions):
        pred_str = str(pred)
        carrier = str(instance.get("OP_UNIQUE_CARRIER") or "UNKNOWN")
        origin = str(instance.get("ORIGIN") or "UNKNOWN")

        PREDICTIONS_TOTAL.labels(predicted_class=pred_str).inc()
        PREDICTIONS_BY_CARRIER.labels(
            carrier=carrier,
            predicted_class=pred_str,
        ).inc()
        PREDICTIONS_BY_ORIGIN.labels(
            origin=origin,
            predicted_class=pred_str,
        ).inc()
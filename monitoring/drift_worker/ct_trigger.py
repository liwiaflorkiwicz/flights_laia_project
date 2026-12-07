import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from prometheus_client import Counter, Gauge

logger = logging.getLogger("flight-drift-monitor")

G_CT_BREACH_STREAK = Gauge(
    "flight_ct_trigger_breach_streak",
    "Consecutive monitoring cycles breaching CT trigger thresholds",
)
G_CT_LAST_TRIGGER_TS = Gauge(
    "flight_ct_last_trigger_timestamp_seconds",
    "Unix timestamp of the last successful CT repository_dispatch",
)
C_CT_TRIGGERS = Counter(
    "flight_ct_triggers_total",
    "Total CT trigger attempts by outcome",
    ["outcome"],
)


@dataclass
class CTTriggerConfig:
    enabled: bool = False
    github_repo: str = ""
    github_token: str = ""
    event_type: str = "ct-drift-trigger"
    f1_threshold: float = 0.30
    subgroup_gap_threshold: float = 0.12
    min_drifted_features: int = 1
    min_eval_samples: int = 500
    consecutive_breaches: int = 3
    cooldown_sec: int = 21600
    request_timeout_sec: int = 10

    @classmethod
    def from_env(cls) -> "CTTriggerConfig":
        return cls(
            enabled=os.getenv("CT_TRIGGER_ENABLED", "false").strip().lower()
            in {"1", "true", "yes", "on"},
            github_repo=os.getenv("CT_GITHUB_REPO", "").strip(),
            github_token=os.getenv("CT_GITHUB_TOKEN", "").strip(),
            event_type=os.getenv("CT_DISPATCH_EVENT_TYPE", "ct-drift-trigger").strip(),
            f1_threshold=float(os.getenv("CT_F1_THRESHOLD", "0.30")),
            subgroup_gap_threshold=float(os.getenv("CT_SUBGROUP_GAP_THRESHOLD", "0.12")),
            min_drifted_features=int(os.getenv("CT_MIN_DRIFTED_FEATURES", "1")),
            min_eval_samples=int(os.getenv("CT_MIN_EVAL_SAMPLES", "500")),
            consecutive_breaches=int(os.getenv("CT_CONSECUTIVE_BREACHES", "3")),
            cooldown_sec=int(os.getenv("CT_COOLDOWN_SEC", "21600")),
            request_timeout_sec=int(os.getenv("CT_REQUEST_TIMEOUT_SEC", "10")),
        )


class CTTriggerController:
    def __init__(self, config: CTTriggerConfig) -> None:
        self.cfg = config
        self.breach_streak: int = 0
        self.last_trigger_ts: float = 0.0

    @classmethod
    def from_env(cls) -> "CTTriggerController":
        return cls(CTTriggerConfig.from_env())

    def detect_breaches(self, drift_report: dict[str, Any], perf_report: dict[str, Any]) -> list[str]:
        reasons: list[str] = []

        # 1. Feature data drift (PSI >= PSI_THRESHOLD)
        drifted_features = [
            feat for feat, info in (drift_report or {}).items() if info.get("drift")
        ]
        if len(drifted_features) >= self.cfg.min_drifted_features:
            reasons.append(f"feature_drift({','.join(sorted(drifted_features))})")

        # 2. Global Macro-F1 degradation
        samples = int((perf_report or {}).get("samples", 0))
        macro_f1 = (perf_report or {}).get("macro_f1")
        if samples >= self.cfg.min_eval_samples and macro_f1 is not None:
            if float(macro_f1) < self.cfg.f1_threshold:
                reasons.append(f"macro_f1_drop({macro_f1:.4f}<{self.cfg.f1_threshold:.2f})")

            # 3. Subgroup fairness gap
            subgroups = (perf_report or {}).get("subgroups", {})
            for col, info in subgroups.items():
                gap = info.get("gap")
                if gap is not None and float(gap) > self.cfg.subgroup_gap_threshold:
                    reasons.append(
                        f"subgroup_gap_{col}({float(gap):.4f}>{self.cfg.subgroup_gap_threshold:.2f})"
                    )

        return reasons

    def _dispatch_github(self, payload: dict[str, Any]) -> bool:
        if not self.cfg.github_repo or not self.cfg.github_token:
            logger.warning(
                "CT trigger attivo ma CT_GITHUB_REPO o CT_GITHUB_TOKEN mancanti: dispatch saltato."
            )
            C_CT_TRIGGERS.labels(outcome="misconfigured").inc()
            return False

        url = f"https://api.github.com/repos/{self.cfg.github_repo}/dispatches"
        body = json.dumps(
            {
                "event_type": self.cfg.event_type,
                "client_payload": payload,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.cfg.github_token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "flight-drift-monitor",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_sec) as resp:
                if 200 <= resp.status < 300:
                    C_CT_TRIGGERS.labels(outcome="sent").inc()
                    return True
                logger.error("GitHub dispatch risposta inattesa: HTTP %s", resp.status)
                C_CT_TRIGGERS.labels(outcome="failed").inc()
                return False
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            logger.error("Errore invio GitHub repository_dispatch: %s", exc)
            C_CT_TRIGGERS.labels(outcome="failed").inc()
            return False

    def evaluate_and_trigger(
        self,
        drift_report: dict[str, Any],
        perf_report: dict[str, Any],
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else now
        reasons = self.detect_breaches(drift_report, perf_report)

        if not reasons:
            self.breach_streak = 0
            G_CT_BREACH_STREAK.set(0)
            return {"triggered": False, "status": "healthy", "reasons": []}

        self.breach_streak += 1
        G_CT_BREACH_STREAK.set(self.breach_streak)

        if self.breach_streak < self.cfg.consecutive_breaches:
            return {
                "triggered": False,
                "status": "pending_confirmation",
                "streak": self.breach_streak,
                "required": self.cfg.consecutive_breaches,
                "reasons": reasons,
            }

        elapsed = ts - self.last_trigger_ts
        if self.last_trigger_ts > 0 and elapsed < self.cfg.cooldown_sec:
            return {
                "triggered": False,
                "status": "cooldown",
                "cooldown_remaining_sec": int(self.cfg.cooldown_sec - elapsed),
                "reasons": reasons,
            }

        reason_str = ";".join(reasons)
        payload = {
            "reason": f"drift_monitor:{reason_str}",
            "reasons": reasons,
            "macro_f1": (perf_report or {}).get("macro_f1"),
            "eval_samples": (perf_report or {}).get("samples", 0),
            "triggered_at": int(ts),
        }

        if not self.cfg.enabled:
            logger.info("CT trigger (dry/disabled) — condizioni soddisfatte: %s", reason_str)
            C_CT_TRIGGERS.labels(outcome="disabled").inc()
            return {"triggered": False, "status": "disabled", "reasons": reasons}

        ok = self._dispatch_github(payload)
        if ok:
            self.last_trigger_ts = ts
            self.breach_streak = 0
            G_CT_BREACH_STREAK.set(0)
            G_CT_LAST_TRIGGER_TS.set(ts)
            logger.warning("CT GitHub repository_dispatch inviato con successo: %s", reason_str)
            return {"triggered": True, "status": "dispatched", "reasons": reasons}

        return {"triggered": False, "status": "dispatch_failed", "reasons": reasons}
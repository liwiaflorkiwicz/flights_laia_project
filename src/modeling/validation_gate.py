"""Champion vs Challenger validation gate for continuous training.

Evaluates a newly trained Challenger against absolute quality thresholds,
subgroup fairness constraints, and (when available) the current Champion model
scored on the exact same temporal hold-out split.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

_EPS = 1e-12


@dataclass(frozen=True)
class GateConfig:
    min_macro_f1: float = 0.45
    min_macro_f1_delta: float = 0.005
    max_subgroup_f1_drop: float = 0.03
    max_fairness_gap: float = 0.25
    subgroup_columns: tuple[str, ...] = ("OP_UNIQUE_CARRIER", "ORIGIN")
    min_subgroup_size: int = 50
    promote_if_no_champion: bool = True

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | "GateConfig") -> "GateConfig":
        if isinstance(cfg, cls):
            return cfg
        return cls(
            min_macro_f1=float(cfg.get("min_macro_f1", cls.min_macro_f1)),
            min_macro_f1_delta=float(cfg.get("min_macro_f1_delta", cls.min_macro_f1_delta)),
            max_subgroup_f1_drop=float(cfg.get("max_subgroup_f1_drop", cls.max_subgroup_f1_drop)),
            max_fairness_gap=float(cfg.get("max_fairness_gap", cls.max_fairness_gap)),
            subgroup_columns=tuple(cfg.get("subgroup_columns", cls.subgroup_columns)),
            min_subgroup_size=int(cfg.get("min_subgroup_size", cls.min_subgroup_size)),
            promote_if_no_champion=bool(
                cfg.get("promote_if_no_champion", cls.promote_if_no_champion)
            ),
        )


@dataclass
class GateDecision:
    approved: bool
    reason: str
    failed_checks: list[str] = field(default_factory=list)
    challenger_macro_f1: float = 0.0
    champion_macro_f1: float | None = None
    macro_f1_delta: float | None = None
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reliable_scores(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    return {
        str(name): float(stats["macro_f1"])
        for name, stats in groups.items()
        if stats.get("reliable", False) and stats.get("macro_f1") is not None
    }


def evaluate_validation_gate(
    challenger_metrics: Mapping[str, Any],
    challenger_subgroups: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    champion_metrics: Mapping[str, Any] | None = None,
    champion_subgroups: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    config: Mapping[str, Any] | GateConfig | None = None,
) -> GateDecision:
    """Run all validation-gate checks and return a structured decision."""
    gate_cfg = GateConfig.from_mapping(config or {})
    failed_checks: list[str] = []
    checks: dict[str, Any] = {}

    challenger_f1 = float(challenger_metrics["macro_f1"])
    champion_f1 = (
        float(champion_metrics["macro_f1"]) if champion_metrics is not None else None
    )
    f1_delta = (challenger_f1 - champion_f1) if champion_f1 is not None else None

    # 1. Absolute performance floor
    floor_ok = challenger_f1 + _EPS >= gate_cfg.min_macro_f1
    checks["min_macro_f1"] = {
        "passed": floor_ok,
        "value": round(challenger_f1, 6),
        "threshold": gate_cfg.min_macro_f1,
    }
    if not floor_ok:
        failed_checks.append(
            f"min_macro_f1 ({challenger_f1:.4f} < {gate_cfg.min_macro_f1:.4f})"
        )

    # 2. Champion comparison
    if champion_f1 is None:
        champ_ok = gate_cfg.promote_if_no_champion
        checks["champion_comparison"] = {
            "passed": champ_ok,
            "has_champion": False,
            "promote_if_no_champion": gate_cfg.promote_if_no_champion,
        }
        if not champ_ok:
            failed_checks.append("champion_comparison (no champion and promote_if_no_champion=false)")
    else:
        assert f1_delta is not None
        champ_ok = f1_delta + _EPS >= gate_cfg.min_macro_f1_delta
        checks["champion_comparison"] = {
            "passed": champ_ok,
            "has_champion": True,
            "challenger_macro_f1": round(challenger_f1, 6),
            "champion_macro_f1": round(champion_f1, 6),
            "delta": round(f1_delta, 6),
            "threshold": gate_cfg.min_macro_f1_delta,
        }
        if not champ_ok:
            failed_checks.append(
                f"min_macro_f1_delta (delta={f1_delta:+.4f} < {gate_cfg.min_macro_f1_delta:+.4f})"
            )

    # 3. Subgroup fairness gap (max - min F1 among reliable subgroups)
    fairness_details: dict[str, Any] = {}
    fairness_ok = True
    for col in gate_cfg.subgroup_columns:
        scores = _reliable_scores(challenger_subgroups.get(col, {}))
        if len(scores) >= 2:
            gap = max(scores.values()) - min(scores.values())
            worst_group = min(scores, key=scores.get)
            best_group = max(scores, key=scores.get)
        else:
            gap = 0.0
            worst_group = next(iter(scores), None)
            best_group = worst_group

        col_ok = gap <= gate_cfg.max_fairness_gap + _EPS
        fairness_details[col] = {
            "passed": col_ok,
            "eligible_subgroups": len(scores),
            "gap": round(gap, 6),
            "threshold": gate_cfg.max_fairness_gap,
            "best_group": best_group,
            "worst_group": worst_group,
        }
        if not col_ok:
            fairness_ok = False
            failed_checks.append(
                f"max_fairness_gap[{col}] ({gap:.4f} > {gate_cfg.max_fairness_gap:.4f})"
            )

    checks["subgroup_fairness_gap"] = {
        "passed": fairness_ok,
        "columns": fairness_details,
    }

    # 4. Subgroup regression check against Champion
    regression_details: dict[str, Any] = {}
    regression_ok = True
    if champion_subgroups is not None:
        for col in gate_cfg.subgroup_columns:
            chal_scores = _reliable_scores(challenger_subgroups.get(col, {}))
            champ_scores = _reliable_scores(champion_subgroups.get(col, {}))
            shared = sorted(set(chal_scores) & set(champ_scores))

            worst_drop = 0.0
            worst_group = None
            violations: list[dict[str, Any]] = []
            for group in shared:
                drop = champ_scores[group] - chal_scores[group]
                if drop > worst_drop:
                    worst_drop = drop
                    worst_group = group
                if drop > gate_cfg.max_subgroup_f1_drop + _EPS:
                    violations.append(
                        {
                            "group": group,
                            "champion_f1": round(champ_scores[group], 6),
                            "challenger_f1": round(chal_scores[group], 6),
                            "drop": round(drop, 6),
                        }
                    )

            col_ok = len(violations) == 0
            regression_details[col] = {
                "passed": col_ok,
                "compared_subgroups": len(shared),
                "max_drop": round(worst_drop, 6),
                "worst_group": worst_group,
                "threshold": gate_cfg.max_subgroup_f1_drop,
                "violations": violations,
            }
            if not col_ok:
                regression_ok = False
                failed_checks.append(
                    f"max_subgroup_f1_drop[{col}] "
                    f"(group={worst_group}, drop={worst_drop:.4f} > {gate_cfg.max_subgroup_f1_drop:.4f})"
                )

    checks["subgroup_regression"] = {
        "passed": regression_ok,
        "evaluated": champion_subgroups is not None,
        "columns": regression_details,
    }

    approved = len(failed_checks) == 0
    reason = (
        "All validation gate checks passed."
        if approved
        else "Rejected: " + "; ".join(failed_checks)
    )

    return GateDecision(
        approved=approved,
        reason=reason,
        failed_checks=failed_checks,
        challenger_macro_f1=round(challenger_f1, 6),
        champion_macro_f1=round(champion_f1, 6) if champion_f1 is not None else None,
        macro_f1_delta=round(f1_delta, 6) if f1_delta is not None else None,
        checks=checks,
    )

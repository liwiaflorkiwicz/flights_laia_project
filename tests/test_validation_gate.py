from src.modeling.validation_gate import GateConfig, evaluate_validation_gate


def _subgroups(aa: float, dl: float, jfk: float, lax: float, tiny_f1: float = 0.05) -> dict:
    return {
        "OP_UNIQUE_CARRIER": {
            "AA": {"macro_f1": aa, "support": 200, "reliable": True},
            "DL": {"macro_f1": dl, "support": 180, "reliable": True},
            "TINY": {"macro_f1": tiny_f1, "support": 5, "reliable": False},
        },
        "ORIGIN": {
            "JFK": {"macro_f1": jfk, "support": 150, "reliable": True},
            "LAX": {"macro_f1": lax, "support": 160, "reliable": True},
        },
    }


def test_gate_approves_strong_challenger():
    cfg = GateConfig(
        min_macro_f1=0.45,
        min_macro_f1_delta=0.005,
        max_subgroup_f1_drop=0.03,
        max_fairness_gap=0.25,
    )
    decision = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.56},
        challenger_subgroups=_subgroups(0.58, 0.52, 0.57, 0.54),
        champion_metrics={"macro_f1": 0.54},
        champion_subgroups=_subgroups(0.56, 0.53, 0.55, 0.54),
        config=cfg,
    )
    assert decision.approved is True
    assert decision.failed_checks == []
    assert decision.macro_f1_delta == 0.02


def test_gate_rejects_below_floor():
    decision = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.42},
        challenger_subgroups=_subgroups(0.43, 0.41, 0.42, 0.42),
        champion_metrics={"macro_f1": 0.40},
        champion_subgroups=_subgroups(0.40, 0.40, 0.40, 0.40),
        config={"min_macro_f1": 0.45, "min_macro_f1_delta": 0.005},
    )
    assert decision.approved is False
    assert any("min_macro_f1" in item for item in decision.failed_checks)


def test_gate_rejects_insufficient_delta():
    decision = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.542},
        challenger_subgroups=_subgroups(0.55, 0.53, 0.54, 0.54),
        champion_metrics={"macro_f1": 0.540},
        champion_subgroups=_subgroups(0.54, 0.54, 0.54, 0.54),
        config={"min_macro_f1": 0.45, "min_macro_f1_delta": 0.005},
    )
    assert decision.approved is False
    assert any("min_macro_f1_delta" in item for item in decision.failed_checks)


def test_gate_rejects_excessive_fairness_gap_while_ignoring_unreliable_groups():
    # TINY has F1=0.05 but reliable=False, so only AA (0.75) vs DL (0.45) counts -> gap 0.30 > 0.25
    decision = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.60},
        challenger_subgroups=_subgroups(0.75, 0.45, 0.60, 0.58),
        champion_metrics={"macro_f1": 0.55},
        champion_subgroups=_subgroups(0.60, 0.50, 0.55, 0.55),
        config={"max_fairness_gap": 0.25, "max_subgroup_f1_drop": 0.10},
    )
    assert decision.approved is False
    assert any("max_fairness_gap[OP_UNIQUE_CARRIER]" in item for item in decision.failed_checks)


def test_gate_rejects_subgroup_regression():
    # Overall macro-F1 improves, but DL drops by 0.06 (> 0.03)
    decision = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.58},
        challenger_subgroups=_subgroups(0.66, 0.48, 0.58, 0.58),
        champion_metrics={"macro_f1": 0.55},
        champion_subgroups=_subgroups(0.56, 0.54, 0.55, 0.55),
        config={"max_subgroup_f1_drop": 0.03, "max_fairness_gap": 0.25},
    )
    assert decision.approved is False
    assert any("max_subgroup_f1_drop[OP_UNIQUE_CARRIER]" in item for item in decision.failed_checks)


def test_gate_no_champion_behavior():
    approved = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.52},
        challenger_subgroups=_subgroups(0.53, 0.51, 0.52, 0.52),
        champion_metrics=None,
        champion_subgroups=None,
        config={"min_macro_f1": 0.45, "promote_if_no_champion": True},
    )
    assert approved.approved is True
    assert approved.champion_macro_f1 is None

    rejected = evaluate_validation_gate(
        challenger_metrics={"macro_f1": 0.52},
        challenger_subgroups=_subgroups(0.53, 0.51, 0.52, 0.52),
        champion_metrics=None,
        champion_subgroups=None,
        config={"min_macro_f1": 0.45, "promote_if_no_champion": False},
    )
    assert rejected.approved is False

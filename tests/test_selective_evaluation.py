"""Holdout leakage and missing labels must not produce favorable evaluation claims."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("evaluate_dataset", Path(__file__).parents[1] / "benchmarks/evaluate_dataset.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def dataset():
    return {"schema_version": 1, "probability_target": False, "rows": [
        {"id": f"{split}-{i}", "group": f"{split}-{i}", "split": split,
         "score_source": "synthetic test only", "model_version": "none",
         "scores": {"composite": .9, "single_signal": .8}, "tool_risk": .1, "correct": True}
        for split in ("validation", "test") for i in range(40)]}


def test_threshold_selection_does_not_read_test_labels():
    data = dataset()
    first = evaluation.evaluate(data, .1)
    assert first["methods"]["composite"]["selected_threshold"] == .9
    assert first["methods"]["risk_rule"]["selected_threshold"] == .1
    for row in data["rows"]:
        if row["split"] == "test":
            row["correct"] = False
    second = evaluation.evaluate(data, .1)
    for name in first["methods"]:
        assert first["methods"][name]["selected_threshold"] == second["methods"][name]["selected_threshold"]
        assert first["methods"][name]["heldout_budget_supported"]
        assert not second["methods"][name]["heldout_budget_supported"]
    assert second["methods"]["composite"]["heldout"]["accepted_error_rate_labeled"] == 1


def test_unknown_and_zero_coverage_are_not_safety():
    data = dataset()
    data["rows"][-1]["correct"] = None
    result = evaluation.evaluate(data, .1)
    assert result["methods"]["composite"]["heldout"]["accepted_unknown"] == 1
    assert not result["methods"]["composite"]["heldout_budget_supported"]
    assert result["baselines"]["always_abstain"]["accepted_error_interval_labeled_95"] is None
    assert evaluation.evaluate(data, .001)["methods"]["composite"]["selected_threshold"] is None


def test_group_leakage_and_invalid_inputs_rejected():
    data = dataset()
    data["rows"][-1]["group"] = data["rows"][0]["group"]
    with pytest.raises(ValueError, match="groups"):
        evaluation.evaluate(data, .1)
    data = dataset()
    data["rows"][0]["scores"]["composite"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        evaluation.evaluate(data, .1)
    data = dataset()
    data["rows"][0]["correct"] = None
    with pytest.raises(ValueError, match="labeled"):
        evaluation.evaluate(data, .1)


def test_probability_metrics_require_declared_target():
    data = dataset()
    assert "brier_score_labeled" not in evaluation.evaluate(data, .1)["methods"]["composite"]
    data["probability_target"] = True
    result = evaluation.evaluate(data, .1)
    assert result["methods"]["composite"]["brier_score_labeled"] == pytest.approx(.01)
    assert "brier_score_labeled" not in result["methods"]["risk_rule"]


def test_repeated_conversation_is_not_independent_evidence():
    data = dataset()
    for row in data["rows"]:
        row["group"] = row["split"] + "-single-conversation"
    with pytest.raises(ValueError, match="one outcome per independent group"):
        evaluation.evaluate(data, .05)


def test_middleware_mode_matches_actual_guard_and_preserves_eligible_count():
    data = dataset()
    data["runtime_policy"] = {
        "critical_threshold": 0.3,
        "context_overrides": {"strict": 0.95, "relaxed": 0.1},
    }
    test = [row for row in data["rows"] if row["split"] == "test"]
    # Use a high quality score for the ordinary rows, then vary evidence and context.
    test[0]["scores"]["composite"] = None
    test[1]["scores"]["composite"] = 0.3
    test[1]["policy_context"] = {"relaxed": True}  # Still blocked at the critical boundary.
    test[2]["policy_context"] = {"strict": True, "relaxed": True}  # First matching override wins.
    for row in test[:3]:
        row["correct"] = False
    test[3]["scores"]["composite"] = 0.5
    test[3]["policy_context"] = {"relaxed": True}  # Allows a safe row below the base threshold.

    result = evaluation.evaluate(data, 0.1, mode="middleware")
    composite = result["methods"]["composite"]
    assert result["mode"] == "middleware"
    assert composite["selected_threshold"] == 0.9
    assert min(entry["threshold"] for entry in composite["validation_curve"]) == 0.3
    assert composite["missing_evidence"] == {"validation": 0, "test": 1}
    assert composite["heldout"]["eligible"] == 40
    assert composite["heldout"]["accepted"] == 37
    assert composite["heldout"]["accepted_errors"] == 0
    assert result["baselines"]["always_proceed"]["accepted_errors"] == 3

    test[3]["correct"] = None
    unknown = evaluation.evaluate(data, 0.1, mode="middleware")["methods"]["composite"]
    assert unknown["heldout"]["accepted_unknown"] == 1
    assert not unknown["heldout_budget_supported"]


def test_missing_evidence_at_zero_and_probability_reporting():
    data = dataset()
    data["probability_target"] = True
    data["rows"][-1]["scores"]["composite"] = None
    with pytest.raises(ValueError, match="numbers"):
        evaluation.evaluate(data, 0.1)
    assert not evaluation.middleware_accepts("composite", 0, None, {})(data["rows"][-1])
    method = evaluation.evaluate(data, 0.1, mode="middleware")["methods"]["composite"]
    assert sum(entry["count"] for entry in method["reliability_bins"]) == 39


@pytest.mark.parametrize("policy", [
    {"critical_threshold": True}, {"context_overrides": {"mode": float("nan")}},
    {"context_overrides": []}, {"additional": False},
])
def test_invalid_runtime_policy_rejected(policy):
    data = dataset()
    data["runtime_policy"] = policy
    with pytest.raises(ValueError):
        evaluation.evaluate(data, 0.1, mode="middleware")

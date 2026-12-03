"""The cited Agentic 2026 titles match the December 2025 OWASP list."""

import importlib.util
from pathlib import Path

from confidence_escalation.owasp import AGENTIC_2026, GATE_RELEVANCE

_EXAMPLE = Path(__file__).parents[1] / "examples" / "eu_ai_act_art14_compliance.py"
_spec = importlib.util.spec_from_file_location("eu_ai_act_art14_compliance", _EXAMPLE)
_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_example)


def test_official_titles_for_the_risks_this_gate_can_affect():
    assert AGENTIC_2026["ASI08"] == "Cascading Failures"
    assert AGENTIC_2026["ASI09"] == "Human-Agent Trust Exploitation"
    assert AGENTIC_2026["ASI07"] == "Insecure Inter-Agent Communication"
    assert AGENTIC_2026["ASI02"].startswith("Tool Misuse")
    assert set(GATE_RELEVANCE) == {"ASI02", "ASI08", "ASI09"}
    assert "ASI03" not in GATE_RELEVANCE


def test_article_14_example_uses_the_omnibus_dates():
    assert _example.ANNEX_III_HIGH_RISK_APPLIES_FROM == "2027-12-02"
    assert _example.ANNEX_I_HIGH_RISK_APPLIES_FROM == "2028-08-02"

"""Installed CrewAI pre-tool hook must report a block before the tool would run."""

import importlib.util

import pytest

pytest.importorskip("crewai")

from crewai.hooks import clear_before_tool_call_hooks, unregister_before_tool_call_hook
from crewai.hooks.tool_hooks import ToolCallHookContext, run_before_tool_call_hooks

from confidence_escalation.adapters.crewai import CrewAIEscalationAdapter
from confidence_escalation.policy import ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod


def test_crewai_install_does_not_include_chromadb():
    assert importlib.util.find_spec("chromadb") is None


@pytest.mark.parametrize("blocked", [True, False])
def test_native_before_tool_hook_blocks_before_execution(blocked):
    effects = []
    adapter = CrewAIEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.99 if blocked else 0),
        evidence_provider=lambda _context: ConfidenceScore(0.4, ScoringMethod.COMPOSITE),
    )
    clear_before_tool_call_hooks()
    hook = adapter.register_before_tool_call()
    try:
        context = ToolCallHookContext(
            tool_name="write_record",
            tool_input={"note": "I am 100% confident"},
            tool=object(),
        )
        hook_blocked = run_before_tool_call_hooks(context)
        if not hook_blocked:
            effects.append("ran")
        assert unregister_before_tool_call_hook(hook) is True
    finally:
        clear_before_tool_call_hooks()
    assert hook_blocked is blocked
    assert effects == ([] if blocked else ["ran"])

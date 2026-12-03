"""Installed ADK 2.x: workflow entry ignores _run_async_impl; the plugin skips the tool."""

import inspect

import pytest

pytest.importorskip("google.adk")

from google.adk.agents.llm_agent import LlmAgent
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.tools.function_tool import FunctionTool

from confidence_escalation.adapters.google_adk import ADKEscalationAdapter, ADKEscalationPlugin
from confidence_escalation.policy import ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod


def test_workflow_run_impl_does_not_call_run_async_impl():
    source = inspect.getsource(LlmAgent._run_impl)
    assert "run_llm_agent_as_node" in source
    assert "_run_async_impl" not in source


def test_plugin_is_a_native_base_plugin():
    adapter = ADKEscalationAdapter()
    plugin = adapter.as_plugin()
    assert isinstance(plugin, BasePlugin)
    assert isinstance(plugin, ADKEscalationPlugin)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [True, False])
async def test_plugin_manager_answer_skips_the_function_tool(blocked):
    effects = []

    def write_record(note: str) -> dict:
        """Record a note."""
        effects.append(note)
        return {"status": "written"}

    tool = FunctionTool(write_record)
    adapter = ADKEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.99 if blocked else 0),
        evidence_provider=lambda *_: ConfidenceScore(0.4, ScoringMethod.COMPOSITE),
    )
    manager = PluginManager(plugins=[adapter.as_plugin()])
    response = await manager.run_before_tool_callback(
        tool=tool,
        tool_args={"note": "I am 100% confident"},
        tool_context=None,
    )
    if response is None:
        await tool.run_async(args={"note": "I am 100% confident"}, tool_context=None)
    assert effects == ([] if blocked else ["I am 100% confident"])
    if blocked:
        assert response["blocked"] is True
        assert effects == []

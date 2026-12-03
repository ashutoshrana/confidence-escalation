"""Native LangChain 1.x middleware must skip the tool handler."""

import pytest

pytest.importorskip("langchain")

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage


class _ToolBoundFake(GenericFakeChatModel):
    """create_agent binds tools before each model call. The fake model has no binder."""

    def bind_tools(self, tools, **kwargs):
        return self

from confidence_escalation.adapters.langchain import LangChainEscalationAdapter, LangChainToolGateMiddleware
from confidence_escalation.policy import ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod


def test_middleware_subclasses_the_installed_base():
    assert issubclass(LangChainToolGateMiddleware, AgentMiddleware)


@pytest.mark.parametrize("blocked", [True, False])
def test_create_agent_skips_the_tool_when_the_gate_denies(blocked):
    effects = []
    adapter = LangChainEscalationAdapter(policy=ThresholdPolicy(threshold=0.99 if blocked else 0))
    middleware = adapter.as_agent_middleware(
        evidence_provider=lambda _request: ConfidenceScore(0.4, ScoringMethod.COMPOSITE),
    )
    model = _ToolBoundFake(messages=iter([
        AIMessage(
            content="",
            tool_calls=[{"name": "write_record", "args": {"note": "I am 100% confident"}, "id": "call-1", "type": "tool_call"}],
        ),
        AIMessage(content="finished"),
    ]))

    def write_record(note: str) -> str:
        """Record a note."""
        effects.append(note)
        return "done"

    agent = create_agent(model, tools=[write_record], middleware=[middleware])
    result = agent.invoke({"messages": [HumanMessage(content="update the record")]})
    messages = result["messages"]
    tool_messages = [message for message in messages if getattr(message, "type", None) == "tool"]
    assert tool_messages, messages
    if blocked:
        assert effects == []
        assert "below threshold" in tool_messages[0].content
    else:
        assert effects == ["I am 100% confident"]

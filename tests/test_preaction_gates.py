"""Pre-action gates must not invoke the tool when evidence is missing or low."""

import asyncio
from types import SimpleNamespace

import pytest

from confidence_escalation.adapters.crewai import CrewAIEscalationAdapter
from confidence_escalation.adapters.google_adk import ADKEscalationAdapter
from confidence_escalation.adapters.langchain import LangChainEscalationAdapter
from confidence_escalation.adapters.maf import MAFEscalationAdapter, MiddlewareTermination
from confidence_escalation.policy import ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod


class _Request:
    def __init__(self, name="write_record"):
        self.tool_call = {"name": name, "id": "call-1", "args": {"note": "I am 100% confident"}}


def _score(value):
    return ConfidenceScore(value, ScoringMethod.COMPOSITE)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [None, lambda _request: None])
async def test_langchain_middleware_blocks_without_evidence(provider):
    effects = []
    adapter = LangChainEscalationAdapter(policy=ThresholdPolicy(threshold=0))
    gate = adapter.as_agent_middleware(evidence_provider=provider)

    def handler(_request):
        effects.append("ran")
        return "ran"

    denial = gate.wrap_tool_call(_Request(), handler)
    assert effects == []
    assert "blocked" in _content(denial)
    assert adapter.events[-1].triggered is True
    assert adapter.events[-1].reason.startswith("Tool 'write_record' blocked")


@pytest.mark.asyncio
async def test_langchain_middleware_blocks_low_score_and_allows_high_score():
    effects = []
    seen = []

    def provider(request):
        seen.append(request.tool_call["args"]["note"])
        return _score(0.2 if request.tool_call["name"] == "write_record" else 0.9)

    adapter = LangChainEscalationAdapter(policy=ThresholdPolicy(threshold=0.65))
    gate = adapter.as_agent_middleware(evidence_provider=provider)

    def handler(_request):
        effects.append("ran")
        return "ran"

    denial = gate.wrap_tool_call(_Request("write_record"), handler)
    allowed = gate.wrap_tool_call(_Request("read_record"), handler)
    assert effects == ["ran"]
    assert "below threshold" in _content(denial)
    assert allowed == "ran"
    assert "100% confident" in seen[0]


@pytest.mark.asyncio
async def test_langchain_async_provider_is_awaited_on_the_async_hook():
    effects = []

    async def provider(_request):
        await asyncio.sleep(0)
        return _score(0.1)

    adapter = LangChainEscalationAdapter(policy=ThresholdPolicy(threshold=0.65))
    gate = adapter.as_agent_middleware(evidence_provider=provider)

    async def handler(_request):
        effects.append("ran")
        return "ran"

    denial = await gate.awrap_tool_call(_Request(), handler)
    assert effects == []
    assert "below threshold" in _content(denial)


@pytest.mark.asyncio
async def test_adk_before_tool_callback_returns_a_skip_dict_or_none():
    effects = []

    def provider(tool, args, _context):
        assert "100% confident" in args["note"]
        return _score(0.1 if tool.name == "write_record" else 0.95)

    adapter = ADKEscalationAdapter(policy=ThresholdPolicy(threshold=0.8), evidence_provider=provider)
    tool = SimpleNamespace(name="write_record")
    other = SimpleNamespace(name="read_record")
    denied = await adapter.before_tool_callback(tool, {"note": "I am 100% confident"}, None)
    allowed = await adapter.before_tool_callback(other, {"note": "I am 100% confident"}, None)
    plugin_denied = await adapter.as_plugin().before_tool_callback(
        tool=tool, tool_args={"note": "I am 100% confident"}, tool_context=None,
    )
    assert effects == []
    assert denied["blocked"] is True
    assert allowed is None
    assert plugin_denied["blocked"] is True
    assert effects == []
    assert adapter.events[0].triggered is True


@pytest.mark.asyncio
async def test_adk_missing_evidence_skips_even_at_threshold_zero():
    adapter = ADKEscalationAdapter(policy=ThresholdPolicy(threshold=0))
    denied = await adapter.before_tool_callback(SimpleNamespace(name="write_record"), {"note": "I am 100% confident"}, None)
    assert denied["blocked"] is True
    assert "missing or invalid" in denied["reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [None, 0.2])
async def test_maf_termination_skips_call_next(score):
    effects = []
    provider = None if score is None else (lambda _context: _score(score))
    adapter = MAFEscalationAdapter(policy=ThresholdPolicy(threshold=0.65), evidence_provider=provider)
    context = SimpleNamespace(function=SimpleNamespace(name="write_record"), arguments={"note": "I am 100% confident"}, result=None)

    async def call_next():
        effects.append("ran")

    with pytest.raises(MiddlewareTermination):
        await adapter.as_middleware().process(context, call_next)
    assert effects == []
    assert context.result
    assert adapter.events[-1].triggered is True


@pytest.mark.asyncio
async def test_maf_allows_call_next_for_explicit_high_evidence():
    effects = []
    adapter = MAFEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.65),
        evidence_provider=lambda _context: _score(0.9),
    )
    context = SimpleNamespace(function=SimpleNamespace(name="write_record"), arguments={}, result=None)

    async def call_next():
        effects.append("ran")
        context.result = "done"

    await adapter.as_middleware().process(context, call_next)
    assert effects == ["ran"]
    assert adapter.events[-1].triggered is False


def test_crewai_before_tool_call_returns_false_for_low_or_missing_evidence():
    context = SimpleNamespace(tool_name="write_record", tool_input={"note": "I am 100% confident"})
    low = CrewAIEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.65),
        evidence_provider=lambda _context: _score(0.2),
    )
    missing = CrewAIEscalationAdapter(policy=ThresholdPolicy(threshold=0))
    allowed = CrewAIEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.5),
        evidence_provider=lambda _context: _score(0.9),
    )
    assert low.before_tool_call(context) is False
    assert missing.before_tool_call(context) is False
    assert allowed.before_tool_call(context) is None
    assert "100% confident" not in low.events[-1].reason


def _content(message):
    if isinstance(message, dict):
        return message["content"]
    return message.content

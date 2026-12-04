"""Installed Agent Framework function pipeline must not call the tool when denied."""

import pytest

pytest.importorskip("agent_framework")

from agent_framework import FunctionMiddleware, FunctionTool, MiddlewareTermination
from agent_framework._middleware import FunctionInvocationContext, FunctionMiddlewarePipeline

from confidence_escalation.adapters.maf import MAFEscalationAdapter, MAFFunctionGate
from confidence_escalation.policy import ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod


def test_gate_subclasses_native_function_middleware():
    assert issubclass(MAFFunctionGate, FunctionMiddleware)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [True, False])
async def test_native_pipeline_skips_final_handler_when_denied(blocked):
    effects = []

    def write_record() -> str:
        effects.append("ran")
        return "done"

    tool = FunctionTool(name="write_record", description="write", func=write_record, approval_mode="never_require")
    adapter = MAFEscalationAdapter(
        policy=ThresholdPolicy(threshold=0.99 if blocked else 0),
        evidence_provider=lambda _context: ConfidenceScore(0.4, ScoringMethod.COMPOSITE),
    )
    pipeline = FunctionMiddlewarePipeline(adapter.as_middleware())
    context = FunctionInvocationContext(function=tool, arguments={})

    async def final_handler(_context):
        effects.append("ran")
        return "done"

    try:
        await pipeline.execute(context, final_handler)
    except MiddlewareTermination:
        assert blocked
    assert effects == ([] if blocked else ["ran"])

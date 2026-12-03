"""
CrewAI adapter for confidence-escalation.

``step_callback`` scores a step after CrewAI has already produced it.
``before_tool_call`` is the pre-action gate: CrewAI skips the tool when the
hook returns False. Register it with ``register_before_tool_call`` from the
``crewai`` extra. The hook does not read tool-argument text as confidence.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional

from confidence_escalation._time import _utc_timestamp
from confidence_escalation.middleware import ConfidenceEscalationMiddleware, EscalationEvent
from confidence_escalation.policy import EscalationAction, EscalationPolicy, PolicyResult, ThresholdPolicy
from confidence_escalation.handlers import ComplianceLoggingHandler, EscalationHandler, HumanInLoopHandler
from confidence_escalation.scorer import ConfidenceScore, MultiSignalConfidenceScorer, validate_probability

__all__ = ["CrewAIEscalationAdapter"]


class CrewAIEscalationAdapter:
    """
    CrewAI step_callback-compatible adapter.

    Assign to an agent's ``step_callback`` to score confidence on each
    agent action and escalate on low confidence.

    Example::

        adapter = CrewAIEscalationAdapter(threshold=0.65)

        agent = Agent(
            role="Research Agent",
            goal="...",
            step_callback=adapter.step_callback,
        )

    Or register the pre-action hook::

        adapter = CrewAIEscalationAdapter(threshold=0.65, evidence_provider=evidence)
        adapter.register_before_tool_call()

    Returning False from ``before_tool_call`` is CrewAI's block signal.
    ``step_callback`` remains post-step observation.
    """

    _DEFAULT_HIGH_RISK_TOOLS = frozenset({
        "send_email", "send_message", "delete_record", "delete_file",
        "transfer_funds", "make_payment", "submit_form",
        "update_database", "write_file", "execute_code",
        "call_external_api", "update_credentials",
    })

    def __init__(
        self,
        threshold: float = 0.65,
        policy: Optional[EscalationPolicy] = None,
        handlers: Optional[List[EscalationHandler]] = None,
        scorer: Optional[MultiSignalConfidenceScorer] = None,
        evidence_provider: Optional[Callable[[Any], Any]] = None,
        high_risk_tools: Optional[frozenset] = None,
    ):
        self._middleware = ConfidenceEscalationMiddleware(
            scorer=scorer,
            policy=policy or ThresholdPolicy(threshold=threshold, action=EscalationAction.HUMAN_IN_LOOP),
            handlers=handlers or [HumanInLoopHandler(), ComplianceLoggingHandler()],
        )
        self.evidence_provider = evidence_provider
        self.high_risk_tools = self._DEFAULT_HIGH_RISK_TOOLS if high_risk_tools is None else high_risk_tools

    def before_tool_call(self, context: Any) -> Optional[bool]:
        """CrewAI pre-tool hook. Return False to skip the tool, None to allow it."""
        tool_name = getattr(context, "tool_name", None) or "unknown_tool"
        provider = self.evidence_provider
        confidence = provider(context) if provider is not None else None
        if inspect.isawaitable(confidence):
            if inspect.iscoroutine(confidence):
                confidence.close()
            confidence = None
        tool_risk = 0.8 if tool_name in self.high_risk_tools else 0.2
        call_context = {"event": "before_tool_call", "tool_name": tool_name, "tool_risk": tool_risk}
        try:
            validate_probability(tool_risk, "tool_risk")
            if not isinstance(confidence, ConfidenceScore):
                raise TypeError("confidence must be a ConfidenceScore")
            confidence.require_evidence()
        except (PermissionError, TypeError, ValueError):
            reason = f"Tool '{tool_name}' blocked: missing or invalid confidence evidence"
            result = PolicyResult(
                triggered=True,
                action=EscalationAction.ABORT,
                confidence_score=None,
                threshold_used=getattr(self._middleware.policy, "threshold", None),
                reason=reason,
            )
            self._finish(result, 0.0, call_context)
            return False
        decision = self._middleware.evaluate(confidence, call_context)
        self._finish(decision, confidence.value, call_context)
        if decision.triggered:
            return False
        return None

    def register_before_tool_call(self) -> Callable[[Any], Optional[bool]]:
        """Register ``before_tool_call`` on CrewAI's global pre-tool hook list."""
        from crewai.hooks import register_before_tool_call_hook

        register_before_tool_call_hook(self.before_tool_call)
        return self.before_tool_call

    def _finish(self, result: PolicyResult, confidence_value: float, context: Dict[str, Any]) -> None:
        handler_results = self._middleware.dispatch(result, context) if result.triggered else []
        self._middleware._events.append(EscalationEvent(
            timestamp=_utc_timestamp(),
            triggered=result.triggered,
            action=result.action,
            confidence_score=confidence_value,
            reason=result.reason,
            handler_results=handler_results,
            context_snapshot=context,
        ))

    def step_callback(self, agent_output: Any) -> None:
        """Pass as ``step_callback`` to a CrewAI Agent."""
        text = str(agent_output) if not isinstance(agent_output, str) else agent_output
        confidence = self._middleware.score(response_text=text)
        result = self._middleware.evaluate(confidence)
        if result.triggered:
            self._middleware.dispatch(result)

    def evaluate_task_output(
        self,
        output: str,
        logprobs: Optional[List[float]] = None,
        tool_call_risk: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Explicitly evaluate a task output string."""
        confidence = self._middleware.score(
            response_text=output,
            logprobs=logprobs,
            tool_call_risk=tool_call_risk,
        )
        result = self._middleware.evaluate(confidence, context)
        handler_results = self._middleware.dispatch(result, context) if result.triggered else []
        return {
            "triggered": result.triggered,
            "action": result.action.value,
            "confidence": confidence.value,
            "handler_results": handler_results,
        }

    @property
    def events(self):
        return self._middleware.events

"""Microsoft Agent Framework function-middleware gate.

AutoGen is archived and is not the supported integration. This adapter
subclasses the installed ``FunctionMiddleware`` and, on a deny, sets the
context result and raises ``MiddlewareTermination`` without calling
``call_next``. A normal exception is not used: Agent Framework turns those
into tool errors and continues the loop.

Install with ``confidence-escalation[maf]``. The application supplies
``evidence_provider(context) -> ConfidenceScore``. Message text is not evidence.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional

from confidence_escalation._time import _utc_timestamp
from confidence_escalation.handlers import ComplianceLoggingHandler, EscalationHandler, HumanInLoopHandler
from confidence_escalation.middleware import ConfidenceEscalationMiddleware, EscalationEvent
from confidence_escalation.policy import EscalationAction, EscalationPolicy, PolicyResult, ThresholdPolicy
from confidence_escalation.scorer import ConfidenceScore, MultiSignalConfidenceScorer, validate_probability

__all__ = ["MAFEscalationAdapter", "MAFFunctionGate"]

logger = logging.getLogger(__name__)

try:
    from agent_framework import FunctionMiddleware, MiddlewareTermination

    try:
        from agent_framework import MiddlewareFailure
    except ImportError:  # Public package re-exports vary by version.
        from agent_framework._middleware import MiddlewareFailure
except ImportError:
    class FunctionMiddleware:  # Optional SDK. Native use requires the extra.
        pass

    class MiddlewareTermination(Exception):
        def __init__(self, message: str = "Middleware terminated execution.", *, result: Any = None) -> None:
            super().__init__(message)
            self.result = result

    class MiddlewareFailure(Exception):
        pass


_DEFAULT_HIGH_RISK_TOOLS = frozenset({
    "send_email", "send_message", "post_message",
    "delete_record", "delete_file", "delete_document",
    "transfer_funds", "make_payment", "submit_form",
    "update_database", "write_file", "execute_code",
    "call_external_api", "update_credentials",
})


class MAFFunctionGate(FunctionMiddleware):
    """Native function middleware. Denial does not call the wrapped tool."""

    def __init__(self, adapter: "MAFEscalationAdapter"):
        super().__init__()
        self._adapter = adapter

    async def process(self, context: Any, call_next: Callable[[], Any]) -> None:
        try:
            decision = self._adapter.decide(context)
            if inspect.isawaitable(decision):
                decision = await decision
        except MiddlewareFailure:
            raise
        except Exception as exc:
            # A plain exception would become a tool error and the loop would continue.
            raise MiddlewareFailure("confidence gate failed before the tool ran") from exc
        if decision["triggered"]:
            context.result = decision["reason"]
            raise MiddlewareTermination(decision["reason"], result=decision["reason"])
        await call_next()


class MAFEscalationAdapter:
    """Pre-action confidence gate for Microsoft Agent Framework tools.

    ``middleware=[adapter.as_middleware()]`` on an Agent registers the gate.
    ``evidence_provider`` receives the function-invocation context and returns
    a ``ConfidenceScore`` or an awaitable score. Missing and invalid evidence
    block even at threshold zero. Tool risk is policy context, not a probability
    that the action is correct.
    """

    def __init__(
        self,
        threshold: float = 0.65,
        critical_threshold: float = 0.25,
        policy: Optional[EscalationPolicy] = None,
        handlers: Optional[List[EscalationHandler]] = None,
        high_risk_tools: Optional[frozenset] = None,
        evidence_provider: Optional[Callable[[Any], Any]] = None,
    ):
        self.threshold = threshold
        self.critical_threshold = critical_threshold
        self.high_risk_tools = _DEFAULT_HIGH_RISK_TOOLS if high_risk_tools is None else high_risk_tools
        self.evidence_provider = evidence_provider
        self._middleware = ConfidenceEscalationMiddleware(
            scorer=MultiSignalConfidenceScorer(),
            policy=policy or ThresholdPolicy(
                threshold=threshold,
                action=EscalationAction.HUMAN_IN_LOOP,
                critical_threshold=critical_threshold if critical_threshold > 0 else None,
                critical_action=EscalationAction.ABORT,
            ),
            handlers=handlers or [HumanInLoopHandler(), ComplianceLoggingHandler()],
        )

    def _tool_name(self, context: Any) -> str:
        function = getattr(context, "function", None)
        return getattr(function, "name", None) or "unknown_tool"

    def _tool_risk_for(self, tool_name: str) -> float:
        return 0.8 if tool_name in self.high_risk_tools else 0.2

    async def decide(self, context: Any) -> Dict[str, Any]:
        tool_name = self._tool_name(context)
        provider = self.evidence_provider
        confidence = provider(context) if provider is not None else None
        if inspect.isawaitable(confidence):
            confidence = await confidence
        tool_risk = self._tool_risk_for(tool_name)
        call_context = {
            "event": "maf_function_middleware",
            "tool_name": tool_name,
            "tool_risk": tool_risk,
        }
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
                threshold_used=self.threshold,
                reason=reason,
            )
            self._finish(result, 0.0, call_context)
            return {"triggered": True, "tool_name": tool_name, "reason": reason}
        result = self._middleware.evaluate(confidence, call_context)
        call_context["tool_risk"] = tool_risk
        self._finish(result, confidence.value, call_context)
        if result.triggered:
            return {"triggered": True, "tool_name": tool_name, "reason": result.reason, "confidence": confidence.value}
        return {"triggered": False, "tool_name": tool_name, "confidence": confidence.value}

    def _finish(self, result: PolicyResult, confidence_value: float, context: Dict[str, Any]) -> None:
        handler_results: List[Any] = []
        if result.triggered:
            handler_results = self._middleware.dispatch(result, context)
        event = EscalationEvent(
            timestamp=_utc_timestamp(),
            triggered=result.triggered,
            action=result.action,
            confidence_score=confidence_value,
            reason=result.reason,
            handler_results=handler_results,
            context_snapshot=context,
        )
        self._middleware._events.append(event)

    def as_middleware(self) -> MAFFunctionGate:
        return MAFFunctionGate(self)

    @property
    def events(self):
        return self._middleware.events

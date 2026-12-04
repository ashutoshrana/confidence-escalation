"""
Google ADK (Agent Development Kit) adapter for confidence-escalation.

ADK 2.0 runs an agent as a workflow node through ``_run_impl``. That path
does not call an overridden ``_run_async_impl``, so a subclass hook there
does not see the turn. Gate a tool by assigning ``before_tool_callback``
or by registering ``as_plugin()`` on the App. A returned dict, including
an empty dict, is the tool result and the tool function is not called.
Return None to let the tool run.

``evaluate_event`` still scores a response the caller already has. It does
not run unless the application calls it.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional

from confidence_escalation._time import _utc_timestamp
from confidence_escalation.middleware import ConfidenceEscalationMiddleware, EscalationEvent
from confidence_escalation.policy import EscalationAction, EscalationPolicy, PolicyResult, ThresholdPolicy
from confidence_escalation.handlers import ComplianceLoggingHandler, EscalationHandler, HumanInLoopHandler
from confidence_escalation.scorer import ConfidenceScore, MultiSignalConfidenceScorer, validate_probability

try:
    from google.adk.plugins.base_plugin import BasePlugin
except ImportError:
    class BasePlugin:  # Optional SDK. Native registration requires google-adk.
        def __init__(self, name: str):
            self.name = name

__all__ = ["ADKEscalationAdapter", "ADKEscalationPlugin"]

_DEFAULT_HIGH_RISK_TOOLS = frozenset({
    "send_email", "send_message", "delete_record", "delete_file",
    "transfer_funds", "make_payment", "submit_form",
    "update_database", "write_file", "execute_code",
    "call_external_api", "update_credentials",
})


class ADKEscalationAdapter:
    """
    Google ADK callback adapter.

    Attach the pre-action gate to an ``LlmAgent``:

        adapter = ADKEscalationAdapter(threshold=0.65, evidence_provider=evidence)
        agent = LlmAgent(
            name="governed",
            model=model,
            tools=[...],
            before_tool_callback=adapter.before_tool_callback,
        )

    Or register ``adapter.as_plugin()`` for every agent under an App.
    ``evidence_provider(tool, args, tool_context)`` returns a ``ConfidenceScore``
    or an awaitable score for that call. Tool arguments are not evidence.
    """

    def __init__(
        self,
        threshold: float = 0.65,
        policy: Optional[EscalationPolicy] = None,
        handlers: Optional[List[EscalationHandler]] = None,
        scorer: Optional[MultiSignalConfidenceScorer] = None,
        escalation_message: str = "I need to transfer you to a human specialist for this request.",
        evidence_provider: Optional[Callable[..., Any]] = None,
        high_risk_tools: Optional[frozenset] = None,
    ):
        self._middleware = ConfidenceEscalationMiddleware(
            scorer=scorer,
            policy=policy or ThresholdPolicy(threshold=threshold, action=EscalationAction.HUMAN_IN_LOOP),
            handlers=handlers or [HumanInLoopHandler(), ComplianceLoggingHandler()],
        )
        self.escalation_message = escalation_message
        self.evidence_provider = evidence_provider
        self.high_risk_tools = _DEFAULT_HIGH_RISK_TOOLS if high_risk_tools is None else high_risk_tools

    def _tool_risk_for(self, tool_name: str) -> float:
        return 0.8 if tool_name in self.high_risk_tools else 0.2

    def _tool_name(self, tool: Any) -> str:
        return getattr(tool, "name", None) or str(tool)

    async def before_tool_callback(self, tool: Any, args: Any = None, tool_context: Any = None, **kwargs: Any) -> Optional[Dict[str, Any]]:
        """ADK before-tool callback. A dict skips the tool; None allows it.

        Agent callbacks are called positionally as ``(tool, args, tool_context)``.
        Plugins pass ``tool_args`` instead of ``args``.
        """
        if args is None and "tool_args" in kwargs:
            args = kwargs["tool_args"]
        if tool_context is None:
            tool_context = kwargs.get("tool_context")
        tool_name = self._tool_name(tool)
        provider = self.evidence_provider
        confidence = provider(tool, args or {}, tool_context) if provider is not None else None
        if inspect.isawaitable(confidence):
            confidence = await confidence
        return self._deny_or_allow(tool_name, confidence, {"event": "before_tool_callback"})

    def as_plugin(self) -> "ADKEscalationPlugin":
        return ADKEscalationPlugin(self)

    def _deny_or_allow(
        self,
        tool_name: str,
        confidence: Any,
        context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        tool_risk = self._tool_risk_for(tool_name)
        context = dict(context)
        context.update(tool_name=tool_name, tool_risk=tool_risk)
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
            self._finish(result, 0.0, context)
            return {"blocked": True, "reason": reason, "tool_name": tool_name}
        decision = self._middleware.evaluate(confidence, context)
        self._finish(decision, confidence.value, context)
        if decision.triggered:
            return {
                "blocked": True,
                "reason": decision.reason,
                "tool_name": tool_name,
                "action": decision.action.value,
                "confidence": confidence.value,
            }
        return None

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

    def evaluate_event(
        self,
        event: Any,
        ctx: Optional[Any] = None,
        logprobs: Optional[List[float]] = None,
        tool_call_risk: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate an ADK Event object.

        Extracts text from ``event.content.parts[*].text`` if available,
        or falls back to ``str(event)``.
        """
        text = _extract_adk_event_text(event)
        context = _extract_adk_context(ctx)

        confidence = self._middleware.score(
            response_text=text,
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
            "escalation_message": self.escalation_message if result.triggered else None,
        }

    def evaluate_sub_agent_output(
        self,
        agent_name: str,
        output: str,
        logprobs: Optional[List[float]] = None,
        tool_call_risk: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Gate a sub-agent's output in a multi-agent orchestration flow."""
        ctx = dict(context or {})
        ctx["agent_name"] = agent_name

        confidence = self._middleware.score(
            response_text=output,
            logprobs=logprobs,
            tool_call_risk=tool_call_risk,
        )
        result = self._middleware.evaluate(confidence, ctx)
        handler_results = self._middleware.dispatch(result, ctx) if result.triggered else []

        return {
            "triggered": result.triggered,
            "action": result.action.value,
            "confidence": confidence.value,
            "agent_name": agent_name,
            "handler_results": handler_results,
        }

    def build_escalation_event(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Build a synthetic ADK-compatible escalation event dict."""
        return {
            "type": "escalation",
            "content": {"parts": [{"text": self.escalation_message}]},
            "is_final_response": True,
            "escalation_metadata": result,
        }

    @property
    def events(self):
        return self._middleware.events


def _extract_adk_event_text(event: Any) -> str:
    try:
        parts = event.content.parts
        texts = [p.text for p in parts if hasattr(p, "text") and p.text]
        return " ".join(texts)
    except AttributeError:
        return str(event)


class ADKEscalationPlugin(BasePlugin):
    """App-level plugin. ADK runs this before agent callbacks and skips the tool on a dict."""

    def __init__(self, adapter: ADKEscalationAdapter):
        super().__init__(name="confidence_escalation")
        self._adapter = adapter

    async def before_tool_callback(self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any) -> Optional[Dict[str, Any]]:
        return await self._adapter.before_tool_callback(tool, tool_args, tool_context)


def _extract_adk_context(ctx: Any) -> Dict[str, Any]:
    if ctx is None:
        return {}
    if isinstance(ctx, dict):
        return ctx
    result: Dict[str, Any] = {}
    for attr in ("session_id", "user_id", "invocation_id"):
        val = getattr(ctx, attr, None)
        if val is not None:
            result[attr] = val
    return result

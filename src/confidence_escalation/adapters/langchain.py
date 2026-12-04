"""
LangChain / LangGraph adapter for confidence-escalation.

``as_callback`` observes a response after generation. It is not a pre-action
gate. ``as_agent_middleware`` returns AgentMiddleware whose ``wrap_tool_call``
and ``awrap_tool_call`` return a denial ``ToolMessage`` without calling the
tool handler.

LangChain's ``HumanInTheLoopMiddleware`` plus a checkpointer is the resume
path. This middleware does not interrupt or resume a graph; it decides
whether the tool handler runs.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional

from confidence_escalation._time import _utc_timestamp
from confidence_escalation.middleware import ConfidenceEscalationMiddleware, EscalationEvent
from confidence_escalation.policy import EscalationAction, EscalationPolicy, PolicyResult, ThresholdPolicy
from confidence_escalation.handlers import EscalationHandler, HumanInLoopHandler
from confidence_escalation.scorer import ConfidenceScore, MultiSignalConfidenceScorer, validate_probability

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:
    BaseCallbackHandler = object

try:
    from langchain.agents.middleware import AgentMiddleware
except ImportError:
    class AgentMiddleware:  # Optional full langchain package. The callback extra does not install it.
        tools = ()

__all__ = ["LangChainEscalationAdapter", "LangChainToolGateMiddleware"]


class LangChainEscalationAdapter:
    """
    LangChain CallbackHandler-compatible adapter.

    Use as a callback in any LangChain chain or LangGraph node:

        adapter = LangChainEscalationAdapter(
            threshold=0.65,
            handlers=[HumanInLoopHandler(raise_on_trigger=True)],
        )
        chain = LLMChain(llm=llm, callbacks=[adapter.as_callback()])

    For LangGraph, inject at the node level:

        def my_node(state):
            response = llm.invoke(state["messages"])
            adapter.on_llm_end(response.text, logprobs=response.logprobs)
            return {"response": response.text}
    """

    def __init__(
        self,
        threshold: float = 0.65,
        policy: Optional[EscalationPolicy] = None,
        handlers: Optional[List[EscalationHandler]] = None,
        scorer: Optional[MultiSignalConfidenceScorer] = None,
    ):
        self._middleware = ConfidenceEscalationMiddleware(
            scorer=scorer,
            policy=policy or ThresholdPolicy(threshold=threshold, action=EscalationAction.HUMAN_IN_LOOP),
            handlers=handlers or [HumanInLoopHandler()],
        )

    def on_llm_end(
        self,
        response_text: str,
        logprobs: Optional[List[float]] = None,
        tool_call_risk: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call from LangChain on_llm_end callback or LangGraph node."""
        confidence = self._middleware.score(
            response_text=response_text,
            logprobs=logprobs,
            tool_call_risk=tool_call_risk,
        )
        result = self._middleware.evaluate(confidence, context)
        if result.triggered:
            return {"triggered": True, "results": self._middleware.dispatch(result, context)}
        return {"triggered": False, "confidence": confidence.value}

    def as_callback(self) -> "LangChainCallbackShim":
        """Return a minimal LangChain BaseCallbackHandler shim.

        The shim observes ``on_llm_end`` after generation. It does not wrap tool execution.
        """
        return LangChainCallbackShim(adapter=self)

    def as_agent_middleware(
        self,
        evidence_provider: Optional[Any] = None,
        high_risk_tools: Optional[frozenset] = None,
    ) -> "LangChainToolGateMiddleware":
        """Return middleware that can refuse a tool before its handler runs."""
        return LangChainToolGateMiddleware(
            self,
            evidence_provider=evidence_provider,
            high_risk_tools=high_risk_tools,
        )

    @property
    def events(self):
        return self._middleware.events


class LangChainCallbackShim(BaseCallbackHandler):
    """Minimal shim implementing LangChain's BaseCallbackHandler interface."""

    raise_error = True

    def __init__(self, adapter: LangChainEscalationAdapter):
        self._adapter = adapter

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        text = ""
        if hasattr(response, "generations"):
            gen = response.generations
            if gen and gen[0]:
                text = getattr(gen[0][0], "text", str(gen[0][0]))
        elif isinstance(response, str):
            text = response
        self._adapter.on_llm_end(response_text=text)

    def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_chain_end(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_tool_end(self, *args: Any, **kwargs: Any) -> None:
        pass


_DEFAULT_HIGH_RISK_TOOLS = frozenset({
    "send_email", "send_message", "delete_record", "delete_file",
    "transfer_funds", "make_payment", "submit_form",
    "update_database", "write_file", "execute_code",
    "call_external_api", "update_credentials",
})


class LangChainToolGateMiddleware(AgentMiddleware):
    """``wrap_tool_call`` gate. The tool handler is not called when the gate denies.

    Pass the instance to ``create_agent(..., middleware=[...])``. A denial is a
    ``ToolMessage`` when ``langchain_core`` is installed. Compose LangChain's
    ``HumanInTheLoopMiddleware`` separately when a checkpointer should pause for review.
    """

    tools = ()

    def __init__(
        self,
        adapter: LangChainEscalationAdapter,
        evidence_provider: Optional[Any] = None,
        high_risk_tools: Optional[frozenset] = None,
    ):
        super().__init__()
        self._adapter = adapter
        self.evidence_provider = evidence_provider
        self.high_risk_tools = _DEFAULT_HIGH_RISK_TOOLS if high_risk_tools is None else high_risk_tools

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        denial = self._denial_for(request, allow_await=False)
        if denial is not None:
            return denial
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        denial = self._denial_for(request, allow_await=True)
        if inspect.isawaitable(denial):
            denial = await denial
        if denial is not None:
            return denial
        result = handler(request)
        if inspect.isawaitable(result):
            return await result
        return result

    def _denial_for(self, request: Any, *, allow_await: bool) -> Any:
        tool_name, tool_call_id = _tool_identity(request)
        provider = self.evidence_provider
        confidence = provider(request) if provider is not None else None
        if inspect.isawaitable(confidence):
            if not allow_await:
                if inspect.iscoroutine(confidence):
                    confidence.close()
                confidence = None
            else:
                return self._resolve_async_denial(request, confidence, tool_name, tool_call_id)
        return self._decision_message(request, confidence, tool_name, tool_call_id)

    async def _resolve_async_denial(self, request: Any, confidence: Any, tool_name: str, tool_call_id: str) -> Any:
        confidence = await confidence
        return self._decision_message(request, confidence, tool_name, tool_call_id)

    def _decision_message(self, request: Any, confidence: Any, tool_name: str, tool_call_id: str) -> Any:
        tool_risk = 0.8 if tool_name in self.high_risk_tools else 0.2
        context = {"event": "wrap_tool_call", "tool_name": tool_name, "tool_call_id": tool_call_id, "tool_risk": tool_risk}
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
                threshold_used=getattr(self._adapter._middleware.policy, "threshold", None),
                reason=reason,
            )
            self._finish(result, 0.0, context)
            return _tool_message(reason, tool_call_id, tool_name)
        decision = self._adapter._middleware.evaluate(confidence, context)
        self._finish(decision, confidence.value, context)
        if decision.triggered:
            return _tool_message(decision.reason, tool_call_id, tool_name)
        return None

    def _finish(self, result: PolicyResult, confidence_value: float, context: Dict[str, Any]) -> None:
        handler_results = self._adapter._middleware.dispatch(result, context) if result.triggered else []
        self._adapter._middleware._events.append(EscalationEvent(
            timestamp=_utc_timestamp(),
            triggered=result.triggered,
            action=result.action,
            confidence_score=confidence_value,
            reason=result.reason,
            handler_results=handler_results,
            context_snapshot=context,
        ))


def _tool_identity(request: Any) -> tuple:
    call = getattr(request, "tool_call", None) or {}
    if not isinstance(call, dict):
        call = {}
    tool = getattr(request, "tool", None)
    name = call.get("name") or getattr(tool, "name", None) or "unknown_tool"
    return name, call.get("id") or "unknown"


def _tool_message(content: str, tool_call_id: str, name: str) -> Any:
    try:
        from langchain_core.messages import ToolMessage
    except ImportError:
        return {"role": "tool", "content": content, "tool_call_id": tool_call_id, "name": name, "status": "error"}
    return ToolMessage(content=content, tool_call_id=tool_call_id, name=name, status="error")

"""
confidence-escalation: Framework-agnostic confidence-gated escalation for LLM agents.

Computes multi-signal confidence scores (logprob, semantic consistency,
tool-call risk) and applies configurable threshold policies to trigger
escalation actions: human-in-loop callback, model upgrade, tool restriction,
or compliance logging.

Integrates with LangChain, LangGraph, CrewAI, Microsoft Agent Framework,
Google ADK, and any framework supporting tool-call interception.
The AutoGen helper remains importable and is deprecated.

OWASP Agentic Top 10 (2026): ASI09 Human-Agent Trust Exploitation.
"""

from confidence_escalation.scorer import (
    ConfidenceScorer,
    ConfidenceScore,
    ScoringMethod,
    MultiSignalConfidenceScorer,
)
from confidence_escalation.policy import (
    EscalationPolicy,
    ThresholdPolicy,
    PolicyResult,
    EscalationAction,
)
from confidence_escalation.handlers import (
    EscalationHandler,
    HumanInLoopHandler,
    ModelUpgradeHandler,
    ToolRestrictionHandler,
    ComplianceLoggingHandler,
)
from confidence_escalation.middleware import (
    ConfidenceEscalationMiddleware,
    EscalationEvent,
)
from confidence_escalation.adapters.langchain import LangChainEscalationAdapter, LangChainToolGateMiddleware
from confidence_escalation.adapters.crewai import CrewAIEscalationAdapter
from confidence_escalation.adapters.autogen import AutoGenEscalationAdapter
from confidence_escalation.adapters.google_adk import ADKEscalationAdapter, ADKEscalationPlugin
from confidence_escalation.adapters.maf import MAFEscalationAdapter

__version__ = "0.7.0"
__all__ = [
    # Scorer
    "ConfidenceScorer",
    "ConfidenceScore",
    "ScoringMethod",
    "MultiSignalConfidenceScorer",
    # Policy
    "EscalationPolicy",
    "ThresholdPolicy",
    "PolicyResult",
    "EscalationAction",
    # Handlers
    "EscalationHandler",
    "HumanInLoopHandler",
    "ModelUpgradeHandler",
    "ToolRestrictionHandler",
    "ComplianceLoggingHandler",
    # Middleware
    "ConfidenceEscalationMiddleware",
    "EscalationEvent",
    # Adapters
    "LangChainEscalationAdapter",
    "LangChainToolGateMiddleware",
    "CrewAIEscalationAdapter",
    "AutoGenEscalationAdapter",
    "ADKEscalationAdapter",
    "ADKEscalationPlugin",
    "MAFEscalationAdapter",
]
from confidence_escalation.async_middleware import AsyncConfidenceEscalationMiddleware  # noqa: F401

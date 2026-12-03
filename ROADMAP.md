# Public Roadmap

## Current state

PyPI serves 0.6.0. This file describes the source tree, including unreleased
work in the changelog. It is not a release announcement.

Pre-action gates ship for OpenAI Agents tool guardrails, Pydantic AI
`before_tool_execute`, LangChain 1.x `wrap_tool_call`, Google ADK
`before_tool_callback` / plugin, Microsoft Agent Framework function
middleware, and CrewAI `before_tool_call`. The LangChain callback, CrewAI
`step_callback`, and AutoGen reply wrapper score after the framework has
already produced a result. AutoGen is deprecated.

---

## Near-term milestones

### 1. Additional framework adapters

- Pydantic AI, OpenAI Agents, LangChain middleware (the LangGraph tool
  boundary inside `create_agent`), Google ADK, Microsoft Agent Framework,
  and CrewAI `before_tool_call` are in the tree.
- **Smolagents adapter** — HuggingFace smolagents integration. Not started.

### 2. EU AI Act Article 14 end-to-end example

`examples/eu_ai_act_art14_compliance.py` walks through a confidence gate.
Annex III high-risk obligations apply from 2 December 2027. Annex I
obligations apply from 2 August 2028. Source: European Commission, "AI
Omnibus enters into force", 27 July 2026. The example is a control pattern,
not a determination that a system is compliant or high-risk.

### 3. Streaming confidence evaluation

Support for confidence evaluation on streaming LLM responses, where logprobs
are available token-by-token rather than as a complete response.

### 4. Confidence calibration utilities

Tools for calibrating threshold values against historical data from a specific
LLM and use case, to reduce both false positives (unnecessary escalation) and
false negatives (missed escalation).

### 5. OWASP Agentic AI Top 10 coverage

`confidence_escalation.owasp` cites the December 2025 OWASP Top 10 for
Agentic Applications (2026 edition). The gate is relevant to ASI02 Tool
Misuse, ASI08 Cascading Failures, and ASI09 Human-Agent Trust Exploitation,
with the limits stated in that module. It does not implement the other seven.

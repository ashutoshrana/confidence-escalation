# confidence-escalation

Find published releases on [PyPI](https://pypi.org/project/confidence-escalation/) and changes in the [changelog](CHANGELOG.md).

**Framework-agnostic confidence-gated escalation middleware for LLM agents.**

[![PyPI version](https://badge.fury.io/py/confidence-escalation.svg)](https://badge.fury.io/py/confidence-escalation)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Coverage](https://codecov.io/gh/ashutoshrana/confidence-escalation/branch/main/graph/badge.svg)](https://codecov.io/gh/ashutoshrana/confidence-escalation)
[![CI](https://github.com/ashutoshrana/confidence-escalation/actions/workflows/ci.yml/badge.svg)](https://github.com/ashutoshrana/confidence-escalation/actions/workflows/ci.yml)

Multi-signal confidence scoring (logprob + verbalized + ASR + tool risk) with threshold-based escalation policies and pluggable handlers. Includes native pre-action gates for OpenAI Agents, Pydantic AI, LangChain 1.x middleware, Google ADK 2.x, Microsoft Agent Framework, and CrewAI, plus a LangChain response callback. The AutoGen helper is deprecated. See the installer boundaries below.

Provides confidence-based controls relevant to human-agent trust risks; execution is blocked only where your application explicitly wires in a pre-action gate.

---

## What it does and when to use it

This Python library helps agent application developers decide whether to continue, request review, restrict tools, or try another model when available confidence signals are weak. Use it when you can supply model or tool-risk signals and need a consistent escalation policy.

For example, a support agent proposes an account change. Your application first checks the user's permission, then evaluates confidence and invokes the change through the pre-action gate. If evidence is missing or the policy escalates, the action is not invoked. A review handler can record or route the request; your application must recheck permission and policy before resuming it.

### Choose the right execution boundary

| Need | Use | Limit |
|---|---|---|
| Review an answer or trigger a retry after generation | `ConfidenceEscalationMiddleware.call` | Scores after the wrapped operation; cannot undo its side effects |
| Check confidence before invoking an action | `ConfidenceEscalationMiddleware.call_guarded` | Requires evidence available before execution; does not grant resource access |
| Gate an async action | `AsyncConfidenceEscalationMiddleware.call_guarded` | Await the gate; cancellation cannot undo effects already started |
| Gate OpenAI Agents SDK function tools | `as_tool_guardrail()` on `OpenAIAgentsEscalationAdapter` | Configure each tool; lifecycle hooks alone do not block execution |
| Gate a LangChain 1.x tool call | `as_agent_middleware()` | Returns a denial `ToolMessage` and does not call the tool handler. It does not resume a paused graph |
| Gate a Google ADK 2.x tool | `before_tool_callback` or `as_plugin()` | A returned dict skips the tool. Overriding `_run_async_impl` does not run on the workflow path |
| Gate a Microsoft Agent Framework tool | `MAFEscalationAdapter.as_middleware()` | Denial raises `MiddlewareTermination` and does not call `call_next` |
| Gate a CrewAI tool | `before_tool_call` registered on the crew | Return `False` to skip the tool. `step_callback` still runs after the step |

Start with [basic scoring](#basic-scoring) and the [policy example](#threshold-policy--human-in-loop). For execution details, see the [sync middleware](src/confidence_escalation/middleware.py), [async middleware](src/confidence_escalation/async_middleware.py), and [SDK guardrail example](#september-2026-boundary-review-030). The [project guide](https://github.com/ashutoshrana/ashutoshrana/blob/main/PROJECT_GUIDE.md) compares the related libraries.

### What the score does not prove

A score is a weighted heuristic, not a verified probability that an answer is correct. Verbalized confidence can be wrong; missing signals must not be treated as reassuring evidence. Choose thresholds using labeled outcomes from your own use case. The included [six-case synthetic evaluation](benchmarks/results.json) illustrates metrics, not production calibration. Confidence gating also does not replace identity checks, resource authorization, durable approval storage, or legal review.

---

## Features

- **Multi-signal scoring** — combine logprobs, verbalized confidence, and tool-call risk into a single composite score
- **Threshold policies** — single-threshold, dual-threshold (normal + critical), composite multi-policy chains
- **Pluggable handlers** — human-in-loop, model upgrade, tool restriction, compliance logging
- **Framework adapters** — native OpenAI/Pydantic tool guards, a LangChain response callback, and retained caller-wired legacy helpers
- **EU AI Act Article 12 audit logging** — structured JSON compliance log on every escalation
- **Zero required dependencies** — core library runs with no dependencies; framework integrations are optional extras

---

## Quick Start

### Installation

Installer examples keep the security-qualified package floor. If that release is not yet available on PyPI, use the reviewed checkout or wheel; do not drop the floor to make pip select an older distribution.

Python 3.11 or newer is required. Python 3.10 reached end of life on 1 October 2026 (final release 3.10.22) and Python 3.9 ended on 31 October 2025. Development and tests use patched `pytest>=9.0.3`.

```bash
pip install 'confidence-escalation>=0.7.0'
# With LangChain:
pip install "confidence-escalation[langchain]>=0.7.0"
# With all retained security-qualified installers:
pip install "confidence-escalation[all]>=0.7.0"
```

### Installer and SDK boundaries

The 2026-11-02 qualification resolves/audits minimum and current graphs on Python 3.11 and current graphs on Python 3.14. Native execution is tested in its declared 3.11/3.12 cells; the new 3.14 lane is core-only and does not establish all SDKs' native behavior. Lock and rescan the actual deployment graph; no claim covers every historical/future dependency combination.

| Extra | Qualified dependency floor | Dependency Python floor |
|---|---|---|
| `langchain` | langchain-core 1.3.3 `<2` | 3.10, limited by this package to 3.11 |
| `langchain-middleware` | langchain 1.2 `<2` (pulls langchain-core `>=1.8`) | 3.11 |
| `openai-agents` | openai-agents 0.22.3 `<0.27`, opentelemetry-api 1.45.1 | 3.10, limited by this package to 3.11 |
| `pydantic-ai` | pydantic-ai 2.61.0 `<3`, opentelemetry-api 1.45.1 | 3.11 |
| `google-adk` | google-adk 2.15.1 `<3`, opentelemetry-api 1.45.1 | 3.11 |
| `maf` | agent-framework-core 1.23.0 `<2` | 3.11 |
| `crewai` | crewai 1.15.48 `<2`, without the chromadb extra | `>=3.11,<3.14` |
| `all` | every extra except `crewai` and `dev` | 3.11 |
| `dev` | patched pytest 9.0.3, pytest-asyncio 1.3.0 and listed tools | 3.11 |

Unavailable SDKs now fail dependency resolution on older Python; Python-version markers no longer silently omit the requested SDK. The version-bounded install commands prevent pip from choosing an earlier project release with weaker contracts.

`AutoGenEscalationAdapter` remains importable and warns on construction. `microsoft/autogen` is archived and receives no security fixes, so there is no AutoGen install extra. Use `confidence-escalation[maf]` and `MAFEscalationAdapter`.

Google ADK 2.15.1 allows `opentelemetry-api>=1.39,<=1.45.2`, which includes the 1.45.1 floor used by the other extras. The `google-adk` extra is supported again. ADK 2.0 runs an agent as a workflow node through `_run_impl` and does not call an overridden `_run_async_impl`. Attach `before_tool_callback` or register `as_plugin()`.

CrewAI 1.15.42 made ChromaDB optional, and 1.15.48 requires `opentelemetry-api>=1.45.2,<2` on Python `>=3.10,<3.14`. The `crewai` extra does not depend on `crewai[chromadb]`. A `pip-audit` of `crewai==1.15.48` on Python 3.12 reported no known vulnerabilities. The pre-action hook is `before_tool_call`; `step_callback` still runs after the step. `crewai` stays out of `all` because crewai 1.15.48 requires `openai<3` and `openai-agents` requires `openai>=3`. Install that extra on its own.

The LangChain callback shim inherits the SDK's native callback base and propagates callback errors. It observes generated responses, after any generation effects. `as_agent_middleware()` is the pre-action gate. LangChain's `HumanInTheLoopMiddleware` and a checkpointer remain the way to pause a graph for review and resume it; this middleware does not do that. Keep independent authorization as well.

### Basic Scoring

```python
from confidence_escalation import MultiSignalConfidenceScorer

scorer = MultiSignalConfidenceScorer(
    weights={"logprob": 0.5, "verbalized": 0.3, "tool_risk": -0.2}
)

score = scorer.score(
    logprobs=[-0.1, -0.3, -0.2],
    verbalized_response="I am 70% confident about this answer.",
    tool_call_risk=0.15,
)

print(f"Confidence: {score.value:.3f}")   # e.g. 0.712
print(f"Reliable: {score.is_reliable()}")  # True (above 0.6 default)
```

### Threshold Policy + Human-in-Loop

```python
from confidence_escalation import (
    ThresholdPolicy,
    EscalationAction,
    HumanInLoopHandler,
    ComplianceLoggingHandler,
    ConfidenceEscalationMiddleware,
)

def notify_human(ctx, result):
    print(f"Routing to human review: session={ctx['session_id']}, confidence={result.confidence_score:.3f}")

policy = ThresholdPolicy(
    threshold=0.65,
    action=EscalationAction.HUMAN_IN_LOOP,
    critical_threshold=0.3,
    critical_action=EscalationAction.ABORT,
)

middleware = ConfidenceEscalationMiddleware(
    policy=policy,
    handlers=[
        HumanInLoopHandler(callback=notify_human),
        ComplianceLoggingHandler(),
    ],
)

result = middleware.call(
    agent_step=lambda: my_llm.invoke(messages),
    context={"session_id": "abc123", "model": "claude-sonnet-4-6"},
    logprobs=[-0.4, -0.5],
)

if result["escalation"]["triggered"]:
    print("Escalated — stopping agent execution.")
```

### Model Upgrade Handler

```python
from confidence_escalation import ModelUpgradeHandler, ThresholdPolicy, EscalationAction

handler = ModelUpgradeHandler(
    upgrade_map={
        "claude-haiku-4-5": "claude-sonnet-4-6",
        "claude-sonnet-4-6": "claude-opus-4-7",
    }
)

policy = ThresholdPolicy(threshold=0.7, action=EscalationAction.MODEL_UPGRADE)
result = policy.evaluate(score, context={"model": "claude-haiku-4-5"})

if result.triggered:
    upgrade_info = handler.handle(result, context={"model": "claude-haiku-4-5"})
    print(f"Retry with: {upgrade_info['upgraded_model']}")
```

### Tool Restriction

```python
from confidence_escalation import ToolRestrictionHandler, ThresholdPolicy, EscalationAction

handler = ToolRestrictionHandler(
    high_risk_tools=["delete_record", "send_email", "execute_sql"],
    allow_read_only=True,
)

policy = ThresholdPolicy(threshold=0.65, action=EscalationAction.TOOL_RESTRICTION)
result = policy.evaluate(score, context={"available_tools": ["get_customer", "delete_record"]})

if result.triggered:
    restriction = handler.handle(result, context={"available_tools": agent_tools})
    safe_tools = restriction["allowed_tools"]
    # Re-invoke agent with only safe_tools
```

### LangChain Integration

```python
from confidence_escalation.adapters.langchain import LangChainEscalationAdapter
from confidence_escalation.handlers import HumanInLoopHandler
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod

adapter = LangChainEscalationAdapter(
    threshold=0.65,
    handlers=[HumanInLoopHandler(raise_on_trigger=True)],
)

# Observation callback. This runs after generation and does not block a tool.
chain = LLMChain(llm=llm, callbacks=[adapter.as_callback()])

# Pre-action gate for LangChain 1.x create_agent. The handler is not called when denied.
middleware = adapter.as_agent_middleware(
    evidence_provider=lambda request: ConfidenceScore(0.9, ScoringMethod.COMPOSITE),
)
agent = create_agent(model, tools=[...], middleware=[middleware])

# Or call directly from a LangGraph node
def research_node(state):
    response = llm.invoke(state["messages"])
    try:
        adapter.on_llm_end(response.content, logprobs=response.response_metadata.get("logprobs"))
    except HumanInLoopHandler.HumanReviewRequired:
        return {"status": "escalated"}
    return {"response": response.content}
```

### CrewAI Integration

```python
from crewai import Agent
from confidence_escalation.adapters.crewai import CrewAIEscalationAdapter

adapter = CrewAIEscalationAdapter(threshold=0.65)

agent = Agent(
    role="Research Specialist",
    goal="Analyze market trends",
    backstory="...",
    step_callback=adapter.step_callback,
)
```

### Google ADK Integration

ADK 2.x ignores an override of `_run_async_impl` on the workflow path. Return a dict from the before-tool callback to skip the tool. `evidence_provider(tool, args, tool_context)` must return a `ConfidenceScore`. Tool arguments are not evidence.

```python
from google.adk.agents import LlmAgent
from confidence_escalation.adapters.google_adk import ADKEscalationAdapter
from confidence_escalation.scorer import ConfidenceScore, ScoringMethod

def evidence(tool, args, tool_context):
    return ConfidenceScore(0.9, ScoringMethod.COMPOSITE)

adapter = ADKEscalationAdapter(threshold=0.65, evidence_provider=evidence)
agent = LlmAgent(
    name="governed",
    model="gemini-2.5-flash",
    tools=[...],
    before_tool_callback=adapter.before_tool_callback,
)
# Or, for every agent under an App: plugins=[adapter.as_plugin()]
```

`evaluate_event` still scores a response the caller already holds. It does not run unless called.

---

## Composite Policy Chains

```python
from confidence_escalation import ThresholdPolicy, EscalationAction
from confidence_escalation.policy import CompositePolicy

policy = CompositePolicy(policies=[
    ThresholdPolicy(threshold=0.25, action=EscalationAction.ABORT),
    ThresholdPolicy(threshold=0.55, action=EscalationAction.HUMAN_IN_LOOP),
    ThresholdPolicy(threshold=0.75, action=EscalationAction.COMPLIANCE_LOG),
])

result = policy.evaluate(score, context={"session_id": "abc"})
# First matching threshold wins
```

---

## OWASP Agentic AI Coverage

Names are the December 2025 OWASP Top 10 for Agentic Applications (2026 edition). See `confidence_escalation.owasp`. These rows describe the gate's relationship to the risk. They are not a claim that the library implements the rest of that list, and they are not the April 2026 titles that assigned human-trust to ASI07 and audit gaps to ASI09.

| ID | Official risk | What this library does |
|---|---|---|
| ASI09 | Human-Agent Trust Exploitation | Native gates require a separate per-call score. Request text is not evidence |
| ASI08 | Cascading Failures | Refusing a tool before it runs stops that call from feeding the next step. Earlier effects are not rolled back |
| ASI02 | Tool Misuse and Exploitation | A low or missing score can withhold one tool call. It does not authorize the resource or validate arguments |

---

## Related governance libraries

Six independent libraries by the same author; adopt any one on its own.

| Library | Focus | Use it when |
|---------|-------|-------------|
| [ferpa-haystack](https://github.com/ashutoshrana/haystack-ferpa-filter) (repo `haystack-ferpa-filter`) | Haystack-native FERPA filter | Haystack pipelines that need identity, institution and category checks on retrieved `Document`s |
| [enterprise-rag-patterns](https://github.com/ashutoshrana/enterprise-rag-patterns) | What to retrieve | Framework-independent retrieval policies and adapters for regulated RAG |
| [regulated-ai-governance](https://github.com/ashutoshrana/regulated-ai-governance) | What agents may do | Action policies, audit records and SDK adapters for AI agents |
| **confidence-escalation** (this repo) | When an agent should stop | Confidence-gated escalation and pre-action gates for LLM agents |
| [integration-automation-patterns](https://github.com/ashutoshrana/integration-automation-patterns) | How data flows | Idempotent events, outbox, sagas and an authenticated MCP resource server |
| [voice-ai-governance](https://github.com/ashutoshrana/voice-ai-governance) | Voice and SMS | Warm-transfer state, PII scrubbing and consent checks for voice/SMS AI |

Not sure which one you need? The [portfolio guide](https://github.com/ashutoshrana/ashutoshrana/blob/main/PROJECT_GUIDE.md) compares them.

---

## License

MIT License. See [LICENSE](LICENSE).

## Reliability updates (0.2.0)

Explicit call_guarded pre-action gating; finite/range input validation and missing-signal metadata; reproducible synthetic evaluation. Introduced in 0.2.0.

`ConfidenceEscalationMiddleware.call` scores after execution. Use `middleware.call_guarded(action, confidence, *args, context=context, **kwargs)` before side effects. Escalation or explicitly missing evidence raises `PermissionError` without invoking the action. Re-evaluate after human review; callbacks do not grant approval. This gate does not replace identity/resource authorization.

Scores/thresholds must be finite in [0,1], log probabilities finite and non-positive. Missing signals are marked; weights are heuristics, not calibrated probabilities. Run `python benchmarks/evaluate.py` to reproduce [results](benchmarks/results.json). Six synthetic hand-labeled cases illustrate coverage, error/abstention, Brier score, and aggregate confidence bias. They are not representative or fitted calibration; collect independently labeled domain outcomes before choosing deployment thresholds.

For your own labeled tasks, use the [held-out evaluation workflow](benchmarks/README.md).
It separates validation threshold selection from test reporting, compares supplied
scores with simpler baselines, rejects overlapping groups, and keeps unknown
outcomes explicit. Brier/reliability metrics require a declared probability target;
no calibration model or measured production improvement is supplied.

## September 2026 boundary review (0.3.0)

Add async pre-action gating, await async callable objects, reject deferred execution through the synchronous gate, and exercise native SDK tool input guardrails with the real Runner.

Use `await AsyncConfidenceEscalationMiddleware().call_guarded(action, confidence)` for async side effects. The async class lives in `confidence_escalation.async_middleware`. Low or missing confidence blocks before invocation; sync callables run in a worker thread, async callables and returned awaitables are awaited. Cancellation cannot undo effects already started. The synchronous gate rejects async actions and awaitable results; use the async API instead. Confidence checks do not replace identity/resource authorization.

For OpenAI Agents SDK integration, install `pip install ".[dev,openai-agents]"` from this checkout on Python 3.11+. SDK 0.22.3, 0.24.0, and 0.26.2 are tested through its actual Runner with a scripted local model and tracing disabled. In 0.26, an agent-level input-guardrail tripwire also stops function tools that are still queued. That behavior is outside this adapter's tool-input guardrail. Docker storage mounts, custom Realtime tracing, and local images for the Codex tool are also outside it:

```python
from agents import function_tool
from confidence_escalation.adapters.openai_agents import OpenAIAgentsEscalationAdapter
adapter = OpenAIAgentsEscalationAdapter()

# Populate from application-controlled pre-action evaluation, keyed by call ID.
# An empty mapping blocks every call; never populate it with a constant approval.
evidence_by_call_id = {}

def evidence_for_call(data):
    return evidence_by_call_id.get(data.context.tool_call_id)

@function_tool(tool_input_guardrails=[adapter.as_tool_guardrail(evidence_for_call)])
async def protected_action() -> str:
    return "performed"
```

Attach `adapter.as_hooks()` to Runner for lifecycle observations; hooks alone are not the execution boundary. Tool input guardrails raise the SDK tripwire before a triggered function tool executes. **Migration to explicit evidence:** direct `evaluate_tool_gate()` calls must supply
`confidence=ConfidenceScore(...)`; native guardrails use a synchronous or asynchronous
`evidence_provider(data)` returning a `ConfidenceScore` for that invocation. Missing
or invalid evidence blocks even at threshold zero. Provider failures also stop the
call; the SDK may wrap the exception. No score from an earlier response is reused.
Tool risk is separate `tool_risk` policy context and never converted into correctness
confidence. The default threshold policy compares the supplied confidence; use an
explicit policy if risk should alter the decision. `high_risk_tools=None` selects
defaults, while an empty set now stays empty. Lifecycle tool hooks do not evaluate
confidence policies without evidence. Post-response scoring is unchanged.

The application owns evidence provenance, freshness, binding to tool arguments,
and resource authorization. Supplying a number does not prove calibration or
correctness. The example mapping is an integration placeholder, not durable approval
storage. This does not cover hosted tools or calls outside the configured SDK tool path.

[Official tool guardrail guidance](https://openai.github.io/openai-agents-python/guardrails/) distinguishes input guardrails before execution from output checks afterward. [Lifecycle signatures](https://openai.github.io/openai-agents-python/ref/lifecycle/) include agent, tool, response, and output arguments exercised by the regression test. Run `python -m pytest tests/test_openai_sdk_execution.py`; the dedicated CI installs the SDK so this check cannot silently skip there.

Completed `AsyncConfidenceEscalationMiddleware.stream()` token streams now retain
and deliver their final decision to `events` and a synchronous `event_sink`, including
successful results and failed-handler outcomes. Tokens are already visible before this evaluation; use `call_guarded`
for pre-action checks. Handler failures propagate after all dispatched handlers
finish; they are not successful escalation delivery. If both a handler and the sink
fail, the original handler exception is raised with the sink exception as its cause.
A sink-only error propagates after the local event has been retained. Awaitable
sink results are rejected; supply a synchronous durable enqueue callback.
Interrupted streams do not
produce a completed-response decision.

On Python 3.11+, the optional `pydantic-ai` extra supplies the native capability integration,
tested with Pydantic AI 2.61.0 and 2.78.0 and its provider-free `TestModel`. Version 2.0 changed
the default `end_strategy` to `graceful`, so a function tool requested beside a successful output
tool runs unless a capability skips it. The pre-tool capability still skips that function tool.
Use
`Agent(model, capabilities=[adapter.as_hooks()])`. Native SDK skip exceptions
prevent escalated tools from executing. Since 0.6.0, configure
`PydanticAIEscalationAdapter(evidence_provider=resolve_evidence)`, where
`resolve_evidence(ctx, call, tool_def, args)` returns a `ConfidenceScore` or an
awaitable score for that invocation. Missing/invalid evidence blocks even at
threshold zero. User, tool and assistant message text is not used to infer
pre-action confidence. Direct `adapter.gate()` calls require `confidence=score`;
`response_text` and `logprobs` are no longer gate inputs. Bind evidence to the
current tool call and validated arguments; the application owns provenance,
freshness and independent authorization. A supplied number is not proof of
calibration or correctness. Provider errors stop execution and are not reused
as a previous score. Run `pytest tests/test_pydantic_sdk_execution.py` with that
extra installed.

# Changelog

All notable changes to this project are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.7.0] — 2026-12-04

- Require Python 3.11 or newer. Python 3.9 and 3.10 are no longer supported; both are past end of life (3.10's final release was 3.10.22 on 1 October 2026).
- Widen the `openai-agents` extra to `>=0.22.3,<0.27`, including 0.26.2. This matches the range in Dependabot pull request #42. SDK 0.26 stops function tools that are still queued after an agent-level input-guardrail tripwire. Tool input guardrails remain the adapter's execution boundary. The 0.26 breaking changes (Docker storage mounts, custom Realtime tracing, and local images for the Codex tool) are outside this adapter.
- Add a LangChain 1.x `AgentMiddleware` (`as_agent_middleware`) that returns a denial `ToolMessage` from `wrap_tool_call` / `awrap_tool_call` without calling the tool. The existing callback remains post-response observation. The middleware extra is separate so `langchain-core` 1.3.3 still installs.
- Rework the Google ADK adapter for ADK 2.x. Workflow execution uses `_run_impl` and does not call an overridden `_run_async_impl`. Gate tools with `before_tool_callback` or `as_plugin()`. Restore a `google-adk` extra: google-adk 2.15.1 allows `opentelemetry-api>=1.39,<=1.45.2`, which includes 1.45.1.
- Deprecate `AutoGenEscalationAdapter`. microsoft/autogen is archived. Add `MAFEscalationAdapter`, which raises `MiddlewareTermination` before `call_next` on the Microsoft Agent Framework function-middleware path (`agent-framework-core>=1.23,<2`).
- Restore the `crewai` extra for crewai 1.15.48 without ChromaDB, on Python `<3.14`. `before_tool_call` returns False to block a tool. `step_callback` remains post-step observation. A clean `pip-audit` of that install reported no known vulnerabilities. The extra is not part of `all`, because crewai 1.15.48 requires `openai<3` and `openai-agents` requires `openai>=3`.
- Re-qualify Pydantic AI 2.x, including 2.78.0. The pre-tool capability still blocks a function tool when `end_strategy` is `graceful`, `early`, or `exhaustive`.
- Cite the December 2025 OWASP Agentic Top 10 titles. ASI09 is Human-Agent Trust Exploitation and ASI08 is Cascading Failures. The Article 14 example records the Omnibus dates: Annex III from 2 December 2027 and Annex I from 2 August 2028.
- Move CI to `actions/checkout` v7.0.1, `actions/setup-python` v7.1.0, and `codecov/codecov-action` v7.1.1. Add native SDK jobs for OpenAI Agents 0.26.2, LangChain middleware, Google ADK 2.15.1, Agent Framework 1.23.0 and 1.26.0, and CrewAI 1.15.48.

## [0.6.0] — 2026-11-02

- Qualify LangChain Core 1.3.3+, Pydantic AI 2.61+ and OpenAI Agents 0.22.3+ installers with patched OpenTelemetry; remove SDK-omitting Python markers. Quarantine CrewAI, legacy AutoGen and Google ADK install extras and exclude them from `all`; compatibility helpers remain.
- Use the native LangChain callback base when installed and propagate notification errors through CallbackManager; this callback remains post-response observation, not pre-action enforcement.
- Require explicit per-invocation ConfidenceScore evidence for the native Pydantic AI pre-tool capability; request/user/tool text no longer supplies confidence. Missing or invalid evidence blocks even at threshold zero.
- Migration: provide evidence_provider(ctx, call, tool_def, args) on PydanticAIEscalationAdapter; direct gate calls use confidence=ConfidenceScore(...). The application owns evidence provenance, freshness, argument binding and authorization.
- Retain completed async call/stream decisions with successful and failed handler outcomes before rethrowing the original handler exception. A simultaneous sink exception is chained behind that original error; sink-only failure propagates after the local event is retained. Event sinks must complete synchronously.
- Recommend maintained Python 3.11+ production runtimes; retain legacy Python 3.9 core compatibility and the existing higher dev/SDK floors.

## [0.5.0] — 2026-11-02

- Development/test tooling now requires Python 3.10+ and patched `pytest>=9.0.3`; the dependency-free base runtime still supports Python 3.9. CI checks Python 3.9 through an isolated installed-wheel smoke and compile check without development dependencies.

- Repair native Pydantic AI capability hooks and blocked-tool handling.
- Add the Pydantic AI SDK extra and provider-free native adapter coverage.
- Record completed stream events and propagate escalation-handler failures after dispatched handlers finish.

## [0.4.0] — Unreleased

- Require explicit validated pre-action confidence evidence for native tool gates; tool risk remains separate policy context.
- Missing evidence cannot pass through a zero threshold; an explicitly empty high-risk tool set is preserved.
- Prepare OIDC publishing and attestations with exact verified artifacts; account registration and release verification remain required.

## [0.3.0] — 2026-09-19

- Add async pre-action gating, await async callable objects, reject deferred execution through the synchronous gate, and exercise native SDK tool input guardrails with the real Runner.

## [0.2.0] — 2026-09-11

- Explicit call_guarded pre-action gating; finite/range input validation and missing-signal metadata; reproducible synthetic evaluation. Released as 0.2.0.

## [0.1.0] — 2026-04-25

### Added — Initial release

**Core middleware**
- `ConfidenceEscalationMiddleware` — main entry point; wraps any LLM call with
  confidence evaluation and policy-based escalation
- Multi-signal confidence scoring: logprob aggregation, verbalized confidence
  extraction, tool-call risk assessment
- `ThresholdPolicy` — single-threshold escalation (route to human below threshold)
- `DualThresholdPolicy` — two-level policy (soft escalation vs. hard stop)
- `CompositePolicyChain` — compose multiple policies in sequence

**Handlers**
- `HumanInLoopHandler` — enqueues context for human review; implements EU AI Act
  Article 14 §1(d) override capability
- `ModelUpgradeHandler` — retries with a higher-capability model on low confidence
- `ComplianceLoggingHandler` — structured JSON audit log (8-field schema per
  EU AI Act Article 12: timestamp, session_id, confidence_score, threshold,
  action, reason, signals, context_snapshot)

**Framework adapters**
- LangChain adapter — wraps as a `BaseCallbackHandler`
- CrewAI adapter — wraps as a crew-level callback
- AutoGen adapter — wraps as a message hook
- Google ADK adapter — wraps as a `BeforeModelInvocationCallback`

**Tests**
- 50 tests across core middleware, policies, handlers, and all 4 adapters
- All tests use duck-typed stubs; no optional framework dependencies required

---

## Remaining roadmap

### Planned
- Smolagents adapter

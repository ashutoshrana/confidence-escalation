"""OWASP Agentic Top 10 (2026) names this library cites.

The names are the December 2025 OWASP list, "OWASP Top 10 for Agentic
Applications 2026". Category numbers are not portable across editions.
A row here is a citation, not a claim that the library implements or
validates that risk's mitigations.
"""

from __future__ import annotations

from typing import Dict

__all__ = ["AGENTIC_2026", "GATE_RELEVANCE"]

# Official titles. ASI07 is inter-agent communication, not human trust.
# ASI09 is human-agent trust exploitation, not an audit-gap category.
AGENTIC_2026: Dict[str, str] = {
    "ASI01": "Agent Goal Hijack",
    "ASI02": "Tool Misuse and Exploitation",
    "ASI03": "Identity and Privilege Abuse",
    "ASI04": "Agentic Supply Chain Vulnerabilities",
    "ASI05": "Unexpected Code Execution",
    "ASI06": "Memory and Context Poisoning",
    "ASI07": "Insecure Inter-Agent Communication",
    "ASI08": "Cascading Failures",
    "ASI09": "Human-Agent Trust Exploitation",
    "ASI10": "Rogue Agents",
}

# Honest relationship to a pre-action confidence gate. Other IDs are not covered.
GATE_RELEVANCE: Dict[str, str] = {
    "ASI02": (
        "A low or missing score can withhold one configured tool call. "
        "The gate does not validate arguments, authenticate the caller, or authorize the resource."
    ),
    "ASI08": (
        "Refusing a tool before it runs stops that call from feeding a later step. "
        "It does not roll back work that already happened and does not supervise other agents."
    ),
    "ASI09": (
        "Text in the request, tool arguments, or model output is not confidence evidence. "
        "The native gates require a separate per-call score and can refuse the tool before it runs."
    ),
}

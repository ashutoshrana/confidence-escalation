"""Private timestamp helpers for the established escalation event format."""

from datetime import datetime, timezone


def _utc_timestamp() -> str:
    """Return UTC in the existing timezone-naive ISO 8601 wire format."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

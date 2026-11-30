from datetime import datetime, timezone

from confidence_escalation import _time


def test_utc_timestamp_preserves_existing_wire_format(monkeypatch):
    class FixedClock:
        @staticmethod
        def now(tz):
            assert tz is timezone.utc
            return datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=tz)

    monkeypatch.setattr(_time, "datetime", FixedClock)
    assert _time._utc_timestamp() == "2026-01-02T03:04:05.678901"

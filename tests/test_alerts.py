"""
Test Suite — Alerts
====================
Tests for the alert engine escalation and notification logic.
"""

import time
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestAlertEngine:
    """Tests for the alert and escalation engine."""

    def setup_method(self):
        from alerts.alert_engine import AlertEngine
        self.engine = AlertEngine({
            "check_interval": 1,
            "escalation": {
                "level_1": {"threshold": "high", "channels": ["dashboard"]},
                "level_2": {"threshold": "critical", "channels": ["dashboard", "email"]},
                "level_3": {"threshold": "critical", "duration": 5, "channels": ["dashboard", "email", "sms"]},
            },
        })
        # Disable cooldown for testing
        self.engine._cooldown_seconds = 0

    def test_no_alert_for_safe(self):
        """Safe risk level should not trigger an alert."""
        result = self.engine.evaluate(0.1, "safe")
        assert result is None

    def test_no_alert_for_medium(self):
        """Medium risk should not trigger an alert (only high+)."""
        result = self.engine.evaluate(0.5, "medium")
        assert result is None

    def test_alert_for_high(self):
        """High risk triggers a level-1 alert."""
        result = self.engine.evaluate(0.85, "high", hotspots=[{"row": 3, "col": 4, "risk": 0.85}])
        assert result is not None
        assert result.escalation_level == 1
        assert "dashboard" in result.channels_notified

    def test_alert_for_critical(self):
        """Critical risk triggers a level-2 alert."""
        result = self.engine.evaluate(0.97, "critical")
        assert result is not None
        assert result.escalation_level == 2

    def test_recommended_actions_exist(self):
        """Alerts include recommended actions."""
        result = self.engine.evaluate(0.85, "high")
        assert len(result.recommended_actions) > 0

    def test_acknowledge(self):
        """Acknowledging an alert marks it."""
        alert = self.engine.evaluate(0.85, "high")
        success = self.engine.acknowledge(alert.alert_id)
        assert success is True
        assert self.engine._active_alerts[alert.alert_id].acknowledged is True

    def test_acknowledge_nonexistent(self):
        """Acknowledging a non-existent alert returns False."""
        result = self.engine.acknowledge("ALR-99999")
        assert result is False

    def test_alert_history(self):
        """Alert history accumulates."""
        self.engine.evaluate(0.85, "high")
        self.engine.evaluate(0.90, "high")
        history = self.engine.get_alert_history()
        assert len(history) >= 2

    def test_active_alerts_filter(self):
        """Active alerts only includes unacknowledged ones."""
        alert = self.engine.evaluate(0.85, "high")
        active = self.engine.get_active_alerts()
        assert any(a["alert_id"] == alert.alert_id for a in active)

        self.engine.acknowledge(alert.alert_id)
        active_after = self.engine.get_active_alerts()
        assert not any(a["alert_id"] == alert.alert_id for a in active_after)

    def test_prediction_aware_escalation(self):
        """Imminent predictions boost escalation level."""
        prediction = {"risk_trend": "increasing", "time_to_critical": 1}
        result = self.engine.evaluate(
            0.85, "high", prediction=prediction
        )
        assert result is not None
        assert result.escalation_level >= 2

    def test_alert_serialization(self):
        """Alert.to_dict() produces valid dict."""
        alert = self.engine.evaluate(0.85, "high")
        d = alert.to_dict()
        assert isinstance(d, dict)
        assert "alert_id" in d
        assert "severity" in d
        assert "recommended_actions" in d

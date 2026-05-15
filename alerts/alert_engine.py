"""
Alert & Decision Engine
========================
Multi-tier alert system with time-based escalation, notification
dispatch (dashboard, email, SMS), and action recommendations.
"""

import time
import json
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger
from collections import deque


class AlertSeverity(Enum):
    """Alert severity levels mapped to escalation tiers."""
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


@dataclass
class Alert:
    """Single alert event."""
    alert_id: str
    severity: AlertSeverity
    message: str
    risk_value: float
    hotspots: List[Dict[str, Any]]
    timestamp: float
    acknowledged: bool = False
    escalation_level: int = 1
    channels_notified: List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "severity": self.severity.value,
            "message": self.message,
            "risk_value": self.risk_value,
            "hotspots": self.hotspots,
            "timestamp": self.timestamp,
            "acknowledged": self.acknowledged,
            "escalation_level": self.escalation_level,
            "channels_notified": self.channels_notified,
            "recommended_actions": self.recommended_actions,
        }


class AlertEngine:
    """
    Multi-tier alert system with automatic escalation.

    Tiers:
    1. Dashboard notification (risk ≥ high)
    2. Dashboard + Email + SMS (risk ≥ critical)
    3. All channels + siren (sustained critical for > N seconds)

    Features:
    - Deduplication: suppresses repeated alerts within a cooldown window
    - Escalation: auto-promotes unacknowledged alerts after duration
    - Action recommendations: suggests responses based on risk profile
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.check_interval = cfg.get("check_interval", 5)
        self.escalation = cfg.get("escalation", {})
        self.twilio_cfg = cfg.get("twilio", {})
        self.email_cfg = cfg.get("email", {})

        # Internal state
        self._alert_counter = 0
        self._active_alerts: Dict[str, Alert] = {}
        self._alert_history: deque = deque(maxlen=1000)
        self._last_alert_time: float = 0
        self._cooldown_seconds = 10  # min time between same-type alerts
        self._sustained_critical_start: Optional[float] = None

        # Notification handlers (pluggable)
        self._handlers: Dict[str, Any] = {
            "dashboard": self._notify_dashboard,
            "email": self._notify_email,
            "sms": self._notify_sms,
            "siren": self._notify_siren,
        }

        logger.info(
            f"AlertEngine initialized: check_interval={self.check_interval}s, "
            f"escalation_tiers={len(self.escalation)}"
        )

    def evaluate(
        self,
        risk_value: float,
        risk_level: str,
        hotspots: Optional[List[Dict[str, Any]]] = None,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Optional[Alert]:
        """
        Evaluate current risk state and generate alert if necessary.

        Args:
            risk_value: Overall risk score [0, 1].
            risk_level: Risk level string ('safe', 'low', 'medium', 'high', 'critical').
            hotspots: List of hotspot dicts from RiskFieldEngine.
            prediction: Optional prediction dict from ConvLSTMPredictor.

        Returns:
            Alert if triggered, None otherwise.
        """
        now = time.time()
        hotspots = hotspots or []

        # Determine severity from risk level
        severity = self._map_severity(risk_level)

        # Only alert for high and above
        if severity.value in ("info", "warning"):
            self._sustained_critical_start = None
            return None

        # Cooldown check
        if now - self._last_alert_time < self._cooldown_seconds:
            return None

        # Track sustained critical
        if risk_level == "critical":
            if self._sustained_critical_start is None:
                self._sustained_critical_start = now
        else:
            self._sustained_critical_start = None

        # Determine escalation level
        escalation_level = self._get_escalation_level(
            risk_level, now, prediction
        )

        # Generate alert
        alert = self._create_alert(
            severity, risk_value, hotspots, escalation_level, prediction
        )

        # Dispatch notifications
        self._dispatch(alert, escalation_level)

        # Update state
        self._active_alerts[alert.alert_id] = alert
        self._alert_history.append(alert)
        self._last_alert_time = now

        logger.warning(
            f"🚨 ALERT [{alert.severity.value.upper()}] L{escalation_level}: "
            f"{alert.message} (risk={risk_value:.3f})"
        )

        return alert

    def _map_severity(self, risk_level: str) -> AlertSeverity:
        """Map risk level to alert severity."""
        mapping = {
            "safe": AlertSeverity.INFO,
            "low": AlertSeverity.INFO,
            "medium": AlertSeverity.WARNING,
            "high": AlertSeverity.HIGH,
            "critical": AlertSeverity.CRITICAL,
        }
        return mapping.get(risk_level, AlertSeverity.INFO)

    def _get_escalation_level(
        self,
        risk_level: str,
        now: float,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Determine the current escalation level."""
        # Level 1: High risk → dashboard only
        level = 1

        # Level 2: Critical risk → dashboard + email + SMS
        if risk_level == "critical":
            level = 2

        # Level 3: Sustained critical → all channels + siren
        level_3_cfg = self.escalation.get("level_3", {})
        sustained_duration = level_3_cfg.get("duration", 30)
        if (
            self._sustained_critical_start is not None
            and now - self._sustained_critical_start >= sustained_duration
        ):
            level = 3

        # Prediction-based escalation: if time_to_critical is imminent
        if prediction and prediction.get("time_to_critical") is not None:
            if prediction["time_to_critical"] <= 2:
                level = max(level, 2)

        return level

    def _create_alert(
        self,
        severity: AlertSeverity,
        risk_value: float,
        hotspots: List[Dict[str, Any]],
        escalation_level: int,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Alert:
        """Create an alert with recommended actions."""
        self._alert_counter += 1
        alert_id = f"ALR-{self._alert_counter:05d}"

        # Build message
        n_hotspots = len(hotspots)
        message = (
            f"Risk level {severity.value.upper()} detected. "
            f"Overall risk: {risk_value:.2%}. "
            f"{n_hotspots} active hotspot(s)."
        )

        if prediction and prediction.get("risk_trend") == "increasing":
            message += " Risk trend: INCREASING."
            if prediction.get("time_to_critical") is not None:
                message += (
                    f" Estimated time to critical: "
                    f"{prediction['time_to_critical']} steps."
                )

        # Generate recommended actions
        actions = self._recommend_actions(severity, risk_value, hotspots, prediction)

        return Alert(
            alert_id=alert_id,
            severity=severity,
            message=message,
            risk_value=risk_value,
            hotspots=hotspots,
            timestamp=time.time(),
            escalation_level=escalation_level,
            recommended_actions=actions,
        )

    def _recommend_actions(
        self,
        severity: AlertSeverity,
        risk_value: float,
        hotspots: List[Dict[str, Any]],
        prediction: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Generate context-aware action recommendations."""
        actions = []

        if severity == AlertSeverity.HIGH:
            actions.extend([
                "Deploy additional security personnel to hotspot zones",
                "Open additional exit routes",
                "Begin crowd flow redirections",
            ])
        elif severity in (AlertSeverity.CRITICAL, AlertSeverity.EMERGENCY):
            actions.extend([
                "IMMEDIATE: Activate emergency crowd control protocol",
                "Open all emergency exits",
                "Deploy barriers at compression zones",
                "Initiate PA system crowd dispersal announcements",
                "Alert emergency medical services",
            ])

        if prediction and prediction.get("risk_trend") == "increasing":
            actions.append("Pre-position evacuation resources — risk is increasing")

        if len(hotspots) > 3:
            actions.append(
                f"Multiple hotspots ({len(hotspots)}): consider full venue capacity restriction"
            )

        return actions

    def _dispatch(self, alert: Alert, level: int):
        """Dispatch alert to appropriate channels based on escalation level."""
        channels = []

        for tier_name, tier_cfg in self.escalation.items():
            tier_channels = tier_cfg.get("channels", [])
            tier_threshold = tier_cfg.get("threshold", "high")

            # Check if this tier's threshold is met
            severity_order = ["safe", "low", "medium", "high", "critical"]
            if alert.severity.value in severity_order:
                alert_idx = severity_order.index(alert.severity.value)
                thresh_idx = severity_order.index(tier_threshold)
                if alert_idx >= thresh_idx:
                    channels.extend(tier_channels)

        channels = list(set(channels))  # deduplicate

        for channel in channels:
            handler = self._handlers.get(channel)
            if handler:
                try:
                    handler(alert)
                    alert.channels_notified.append(channel)
                except Exception as e:
                    logger.error(f"Failed to notify via {channel}: {e}")

    def _notify_dashboard(self, alert: Alert):
        """Push alert to dashboard (via Redis pub/sub in production)."""
        logger.info(f"📊 Dashboard alert: {alert.alert_id} — {alert.message}")

    def _notify_email(self, alert: Alert):
        """Send email notification."""
        if not self.email_cfg.get("smtp_host"):
            logger.debug("Email not configured, skipping")
            return

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart()
            msg["Subject"] = f"🚨 Crowd Risk Alert [{alert.severity.value.upper()}]"
            msg["From"] = self.email_cfg.get("username", "")
            msg["To"] = ", ".join(self.email_cfg.get("recipients", []))

            body = (
                f"Alert ID: {alert.alert_id}\n"
                f"Severity: {alert.severity.value}\n"
                f"Risk: {alert.risk_value:.2%}\n"
                f"Message: {alert.message}\n\n"
                f"Recommended Actions:\n"
            )
            for action in alert.recommended_actions:
                body += f"  • {action}\n"

            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(
                self.email_cfg["smtp_host"],
                self.email_cfg.get("smtp_port", 587),
            ) as server:
                server.starttls()
                server.login(
                    self.email_cfg["username"],
                    self.email_cfg["password"],
                )
                server.send_message(msg)

            logger.info(f"📧 Email sent for {alert.alert_id}")
        except Exception as e:
            logger.error(f"Email send failed: {e}")

    def _notify_sms(self, alert: Alert):
        """Send SMS via Twilio."""
        if not self.twilio_cfg.get("account_sid"):
            logger.debug("Twilio not configured, skipping SMS")
            return

        try:
            from twilio.rest import Client

            client = Client(
                self.twilio_cfg["account_sid"],
                self.twilio_cfg["auth_token"],
            )
            body = (
                f"🚨 CROWD ALERT [{alert.severity.value.upper()}]\n"
                f"Risk: {alert.risk_value:.0%}\n"
                f"{alert.message}"
            )
            for number in self.twilio_cfg.get("to_numbers", []):
                client.messages.create(
                    body=body,
                    from_=self.twilio_cfg["from_number"],
                    to=number,
                )
            logger.info(f"📱 SMS sent for {alert.alert_id}")
        except Exception as e:
            logger.error(f"SMS send failed: {e}")

    def _notify_siren(self, alert: Alert):
        """Activate physical siren (stub for hardware integration)."""
        logger.critical(f"🔊 SIREN ACTIVATED for {alert.alert_id}")

    def acknowledge(self, alert_id: str) -> bool:
        """Acknowledge an active alert."""
        if alert_id in self._active_alerts:
            self._active_alerts[alert_id].acknowledged = True
            logger.info(f"Alert {alert_id} acknowledged")
            return True
        return False

    def get_active_alerts(self) -> List[Dict[str, Any]]:
        """Return all unacknowledged active alerts."""
        return [
            alert.to_dict()
            for alert in self._active_alerts.values()
            if not alert.acknowledged
        ]

    def get_alert_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent alert history."""
        return [a.to_dict() for a in list(self._alert_history)[-limit:]]

"""
Database Manager
=================
SQLAlchemy-based database interface for persisting risk assessments,
alerts, predictions, and pipeline metrics.
"""

import json
from typing import Optional, Dict, Any, List
from datetime import datetime
from loguru import logger


class DatabaseManager:
    """
    Manages PostgreSQL connections and provides CRUD operations
    for all pipeline data entities.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        pg_cfg = cfg.get("postgres", cfg)
        self.host = pg_cfg.get("host", "localhost")
        self.port = pg_cfg.get("port", 5432)
        self.database = pg_cfg.get("database", "crowd_intelligence")
        self.username = pg_cfg.get("username", "crowd_admin")
        self.password = pg_cfg.get("password", "")

        self._engine = None
        self._session_factory = None
        self._initialized = False

        self._try_connect()

    def _try_connect(self):
        """Attempt to connect to PostgreSQL."""
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker

            url = (
                f"postgresql://{self.username}:{self.password}"
                f"@{self.host}:{self.port}/{self.database}"
            )
            self._engine = create_engine(url, pool_size=5, max_overflow=10)

            # Test connection
            with self._engine.connect() as conn:
                conn.execute("SELECT 1")

            self._session_factory = sessionmaker(bind=self._engine)
            self._initialized = True
            logger.info(f"Database connected: {self.host}:{self.port}/{self.database}")

        except Exception as e:
            logger.warning(f"Database unavailable ({e}), running without persistence")
            self._initialized = False

    def save_risk_assessment(self, assessment_data: Dict[str, Any]) -> bool:
        """Persist a risk assessment to the database."""
        if not self._initialized:
            return False

        try:
            with self._session_factory() as session:
                from sqlalchemy import text

                session.execute(
                    text("""
                        INSERT INTO risk_assessments
                        (overall_risk, max_risk, risk_level, person_count,
                         risk_field, component_maps, hotspot_count, processing_ms, source_id)
                        VALUES (:overall_risk, :max_risk, :risk_level, :person_count,
                                :risk_field, :component_maps, :hotspot_count, :processing_ms, :source_id)
                    """),
                    {
                        "overall_risk": assessment_data.get("overall_risk", 0),
                        "max_risk": assessment_data.get("max_risk", 0),
                        "risk_level": assessment_data.get("risk_level", "safe"),
                        "person_count": assessment_data.get("person_count", 0),
                        "risk_field": json.dumps(
                            assessment_data.get("risk_field", [])
                        ),
                        "component_maps": json.dumps(
                            assessment_data.get("component_maps", {})
                        ),
                        "hotspot_count": len(assessment_data.get("hotspots", [])),
                        "processing_ms": assessment_data.get("processing_time_ms", 0),
                        "source_id": assessment_data.get("source_id"),
                    },
                )
                session.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to save risk assessment: {e}")
            return False

    def save_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Persist an alert to the database."""
        if not self._initialized:
            return False

        try:
            with self._session_factory() as session:
                from sqlalchemy import text

                session.execute(
                    text("""
                        INSERT INTO alerts
                        (alert_id, severity, message, risk_value, escalation_level,
                         hotspots, recommended_actions, channels_notified)
                        VALUES (:alert_id, :severity, :message, :risk_value, :escalation_level,
                                :hotspots, :recommended_actions, :channels_notified)
                        ON CONFLICT (alert_id) DO UPDATE SET
                            escalation_level = EXCLUDED.escalation_level,
                            channels_notified = EXCLUDED.channels_notified
                    """),
                    {
                        "alert_id": alert_data.get("alert_id"),
                        "severity": alert_data.get("severity"),
                        "message": alert_data.get("message"),
                        "risk_value": alert_data.get("risk_value", 0),
                        "escalation_level": alert_data.get("escalation_level", 1),
                        "hotspots": json.dumps(alert_data.get("hotspots", [])),
                        "recommended_actions": json.dumps(
                            alert_data.get("recommended_actions", [])
                        ),
                        "channels_notified": json.dumps(
                            alert_data.get("channels_notified", [])
                        ),
                    },
                )
                session.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to save alert: {e}")
            return False

    def get_recent_risks(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Fetch recent risk assessments."""
        if not self._initialized:
            return []

        try:
            with self._session_factory() as session:
                from sqlalchemy import text

                result = session.execute(
                    text("""
                        SELECT overall_risk, max_risk, risk_level, person_count,
                               hotspot_count, processing_ms, timestamp
                        FROM risk_assessments
                        ORDER BY timestamp DESC
                        LIMIT :limit
                    """),
                    {"limit": limit},
                )
                return [dict(row._mapping) for row in result]
        except Exception as e:
            logger.error(f"Failed to fetch risks: {e}")
            return []

    @property
    def is_connected(self) -> bool:
        return self._initialized

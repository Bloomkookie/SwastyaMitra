-- ============================================
-- Crowd Risk Intelligence — Database Schema
-- PostgreSQL initialization script
-- ============================================

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- ── Risk Assessments ────────────────────────────
CREATE TABLE IF NOT EXISTS risk_assessments (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    overall_risk    FLOAT NOT NULL,
    max_risk        FLOAT NOT NULL,
    risk_level      VARCHAR(20) NOT NULL,
    person_count    INTEGER DEFAULT 0,
    risk_field      JSONB,         -- serialized grid
    component_maps  JSONB,         -- density, stagnation, compression, turbulence
    hotspot_count   INTEGER DEFAULT 0,
    processing_ms   FLOAT DEFAULT 0,
    source_id       VARCHAR(100),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_risk_timestamp ON risk_assessments(timestamp DESC);
CREATE INDEX idx_risk_level ON risk_assessments(risk_level);

-- ── Alerts ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS alerts (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    alert_id            VARCHAR(20) UNIQUE NOT NULL,
    severity            VARCHAR(20) NOT NULL,
    message             TEXT NOT NULL,
    risk_value          FLOAT NOT NULL,
    escalation_level    INTEGER DEFAULT 1,
    acknowledged        BOOLEAN DEFAULT FALSE,
    acknowledged_at     TIMESTAMPTZ,
    acknowledged_by     VARCHAR(100),
    hotspots            JSONB,
    recommended_actions JSONB,
    channels_notified   JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_alerts_created ON alerts(created_at DESC);
CREATE INDEX idx_alerts_severity ON alerts(severity);
CREATE INDEX idx_alerts_ack ON alerts(acknowledged);

-- ── Predictions ─────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    risk_trend          VARCHAR(20),
    peak_risk           FLOAT,
    mean_risks          JSONB,       -- array of predicted mean risks
    time_to_critical    INTEGER,     -- steps to critical, NULL if none
    prediction_horizon  INTEGER DEFAULT 5,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_pred_timestamp ON predictions(timestamp DESC);

-- ── Camera Sources ──────────────────────────────
CREATE TABLE IF NOT EXISTS camera_sources (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name        VARCHAR(100) NOT NULL,
    source_type VARCHAR(20) NOT NULL,  -- webcam, rtsp, drone, file
    url         VARCHAR(500),
    location    JSONB,                 -- {lat, lon, altitude}
    active      BOOLEAN DEFAULT TRUE,
    metadata    JSONB,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Pipeline Metrics ────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_metrics (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    frames_processed BIGINT DEFAULT 0,
    avg_fps         FLOAT DEFAULT 0,
    avg_latency_ms  FLOAT DEFAULT 0,
    gpu_utilization  FLOAT DEFAULT 0,
    memory_usage_mb  FLOAT DEFAULT 0,
    active_sources  INTEGER DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_metrics_timestamp ON pipeline_metrics(timestamp DESC);

-- ── Views ───────────────────────────────────────
CREATE OR REPLACE VIEW recent_risk_summary AS
SELECT
    date_trunc('minute', timestamp) AS minute,
    AVG(overall_risk) AS avg_risk,
    MAX(max_risk) AS peak_risk,
    MODE() WITHIN GROUP (ORDER BY risk_level) AS dominant_level,
    AVG(person_count) AS avg_count,
    COUNT(*) AS samples
FROM risk_assessments
WHERE timestamp > NOW() - INTERVAL '1 hour'
GROUP BY minute
ORDER BY minute DESC;

CREATE OR REPLACE VIEW alert_summary AS
SELECT
    severity,
    COUNT(*) AS total,
    COUNT(*) FILTER (WHERE acknowledged = FALSE) AS unacknowledged,
    MAX(created_at) AS latest
FROM alerts
WHERE created_at > NOW() - INTERVAL '24 hours'
GROUP BY severity;

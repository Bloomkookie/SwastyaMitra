"""
Pipeline Metrics Collector
============================
Prometheus-compatible metrics collection for monitoring
pipeline throughput, latency, and resource utilization.
"""

import time
from typing import Optional, Dict, Any
from loguru import logger


class MetricsCollector:
    """
    Collects and exposes pipeline performance metrics.

    Tracks:
    - Frame processing throughput (FPS)
    - Per-module latency breakdown
    - Risk level distribution
    - Alert frequency
    - Resource utilization
    """

    def __init__(self):
        self._prom_available = False
        self._counters = {}
        self._gauges = {}
        self._histograms = {}

        self._try_init_prometheus()
        self._init_fallback_metrics()

        logger.info("MetricsCollector initialized")

    def _try_init_prometheus(self):
        """Try to initialize Prometheus client metrics."""
        try:
            from prometheus_client import Counter, Gauge, Histogram, Info

            self._counters["frames_total"] = Counter(
                "crowd_frames_processed_total",
                "Total number of frames processed",
            )
            self._counters["alerts_total"] = Counter(
                "crowd_alerts_total",
                "Total alerts generated",
                ["severity"],
            )

            self._gauges["current_risk"] = Gauge(
                "crowd_current_risk",
                "Current overall risk score",
            )
            self._gauges["person_count"] = Gauge(
                "crowd_person_count",
                "Current detected person count",
            )
            self._gauges["fps"] = Gauge(
                "crowd_processing_fps",
                "Current processing frames per second",
            )
            self._gauges["risk_level"] = Gauge(
                "crowd_risk_level_ordinal",
                "Current risk level as ordinal (0=safe, 4=critical)",
            )

            self._histograms["frame_latency"] = Histogram(
                "crowd_frame_latency_seconds",
                "Frame processing latency",
                buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
            )
            self._histograms["module_latency"] = Histogram(
                "crowd_module_latency_seconds",
                "Per-module processing latency",
                ["module"],
                buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5],
            )

            Info("crowd_system", "Crowd Intelligence System").info({
                "version": "1.0.0",
                "modules": "10",
            })

            self._prom_available = True
            logger.info("Prometheus metrics enabled")

        except ImportError:
            logger.debug("prometheus_client not available, using fallback metrics")

    def _init_fallback_metrics(self):
        """Initialize simple dict-based fallback metrics."""
        self._fallback = {
            "frames_total": 0,
            "alerts_total": 0,
            "current_risk": 0.0,
            "person_count": 0,
            "fps": 0.0,
            "latencies": [],
        }
        self._fps_counter = 0
        self._fps_timer = time.time()

    def record_frame(self, result: Dict[str, Any]):
        """Record metrics from a single frame result."""
        # Frame count
        if self._prom_available:
            self._counters["frames_total"].inc()
        self._fallback["frames_total"] += 1

        # Latency
        latency_ms = result.get("processing_time_ms", 0)
        latency_s = latency_ms / 1000
        if self._prom_available:
            self._histograms["frame_latency"].observe(latency_s)

        # Risk
        risk = result.get("overall_risk", 0)
        if self._prom_available:
            self._gauges["current_risk"].set(risk)
        self._fallback["current_risk"] = risk

        # Person count
        count = result.get("detections", 0)
        if self._prom_available:
            self._gauges["person_count"].set(count)
        self._fallback["person_count"] = count

        # Risk level ordinal
        level_map = {"safe": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        level = level_map.get(result.get("risk_level", "safe"), 0)
        if self._prom_available:
            self._gauges["risk_level"].set(level)

        # FPS calculation
        self._fps_counter += 1
        elapsed = time.time() - self._fps_timer
        if elapsed >= 1.0:
            fps = self._fps_counter / elapsed
            if self._prom_available:
                self._gauges["fps"].set(fps)
            self._fallback["fps"] = fps
            self._fps_counter = 0
            self._fps_timer = time.time()

        # Alert
        if "alert" in result:
            severity = result["alert"].get("severity", "info")
            if self._prom_available:
                self._counters["alerts_total"].labels(severity=severity).inc()
            self._fallback["alerts_total"] += 1

    def get_summary(self) -> Dict[str, Any]:
        """Return current metrics summary."""
        return {
            "frames_total": self._fallback["frames_total"],
            "alerts_total": self._fallback["alerts_total"],
            "current_risk": self._fallback["current_risk"],
            "person_count": self._fallback["person_count"],
            "fps": round(self._fallback["fps"], 1),
            "prometheus_enabled": self._prom_available,
        }

"""
FastAPI REST Backend
=====================
REST API for accessing crowd intelligence data, risk assessments,
alerts, and pipeline health status.
"""

import os
import time
import numpy as np
from typing import Optional, Dict, Any, List
from loguru import logger


def create_api_app(pipeline=None):
    """
    Create and configure the FastAPI application.

    Args:
        pipeline: Optional reference to the running CrowdPipeline instance.

    Returns:
        FastAPI application instance.
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, Response
        from pydantic import BaseModel
    except ImportError:
        logger.error("FastAPI not installed — pip install fastapi uvicorn")
        return None

    app = FastAPI(
        title="Crowd Risk Intelligence API",
        description="Real-time crowd density and risk assessment endpoints",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store for latest state (updated by the pipeline)
    state: Dict[str, Any] = {
        "pipeline": pipeline,
        "last_assessment": None,
        "last_prediction": None,
        "start_time": time.time(),
        "frames_processed": 0,
    }

    class SourceRequest(BaseModel):
        source: str

    class ConfigRequest(BaseModel):
        alpha: float
        beta: float
        gamma: float
        delta: float

    @app.post("/api/v1/source")
    async def set_source(req: SourceRequest):
        pipeline = state.get("pipeline")
        if pipeline:
            pipeline.current_source = req.source
            pipeline._running = False
            return {"message": f"Source updated to {req.source}, restarting pipeline."}
        raise HTTPException(503, "Pipeline not available")

    @app.post("/api/v1/config")
    async def set_config(req: ConfigRequest):
        pipeline = state.get("pipeline")
        if pipeline and hasattr(pipeline, "risk_engine") and pipeline.risk_engine:
            pipeline.risk_engine.alpha = req.alpha
            pipeline.risk_engine.beta = req.beta
            pipeline.risk_engine.gamma = req.gamma
            pipeline.risk_engine.delta = req.delta
            return {"message": "Config updated"}
        raise HTTPException(503, "Pipeline/RiskEngine not available")

    @app.get("/api/v1/config")
    async def get_config():
        """Get current risk engine weights (live from model)."""
        pipeline = state.get("pipeline")
        if pipeline and hasattr(pipeline, "risk_engine") and pipeline.risk_engine:
            engine = pipeline.risk_engine
            return {
                "alpha": engine.alpha,
                "beta": engine.beta,
                "gamma": engine.gamma,
                "delta": engine.delta,
                "thresholds": {
                    "low": engine.thresh_low,
                    "medium": engine.thresh_medium,
                    "high": engine.thresh_high,
                    "critical": engine.thresh_critical,
                },
            }
        return {"alpha": 0.35, "beta": 0.25, "gamma": 0.25, "delta": 0.15}

    @app.get("/")
    async def root():
        return {
            "service": "Crowd Risk Intelligence",
            "version": "1.0.0",
            "status": "operational",
            "uptime_seconds": time.time() - state["start_time"],
        }

    @app.get("/health")
    async def health():
        pipeline = state.get("pipeline")
        frames = pipeline._frame_count if pipeline else 0
        return {
            "status": "healthy",
            "uptime_seconds": time.time() - state["start_time"],
            "frames_processed": frames,
            "pipeline_active": pipeline is not None,
        }

    @app.get("/api/v1/frame")
    async def get_frame():
        """Get the latest processed frame."""
        import cv2
        pipeline = state.get("pipeline")
        frame = pipeline.latest_frame if pipeline and hasattr(pipeline, "latest_frame") else None
        if frame is None:
            raise HTTPException(404, "No frame available")
        
        _, buffer = cv2.imencode('.jpg', frame)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    @app.get("/api/v1/metrics")
    async def get_metrics():
        """Get the latest metrics from the pipeline."""
        pipeline = state.get("pipeline")
        result = pipeline.latest_result if pipeline and hasattr(pipeline, "latest_result") else None
        if result is None:
            return {"message": "No metrics available yet"}
        
        # Strip large numpy arrays to keep JSON small and serializable
        skip_keys = {"density_map", "velocity_grid", "direction_variance_grid", "grid_counts"}
        out = {}
        for k, v in result.items():
            if k in skip_keys:
                continue
            if hasattr(v, 'tolist'):
                out[k] = v.tolist()
            else:
                out[k] = v
        return out

    @app.get("/api/v1/risk")
    async def get_current_risk():
        """Get the latest risk assessment."""
        pipeline = state.get("pipeline")
        assessment = pipeline.latest_assessment if pipeline else None
        if assessment is None:
            return {"message": "No risk data available yet", "risk": 0.0}

        return {
            "overall_risk": assessment.overall_risk,
            "max_risk": assessment.max_risk,
            "risk_level": assessment.risk_level.value,
            "hotspots": assessment.hotspots,
            "timestamp": assessment.timestamp,
            "processing_time_ms": assessment.processing_time_ms,
        }

    @app.get("/api/v1/risk/heatmap")
    async def get_risk_heatmap():
        """Get the risk field as a serialized array."""
        pipeline = state.get("pipeline")
        assessment = pipeline.latest_assessment if pipeline else None
        if assessment is None:
            raise HTTPException(404, "No risk data available")

        return {
            "risk_field": assessment.risk_field.tolist(),
            "shape": list(assessment.risk_field.shape),
            "overall_risk": assessment.overall_risk,
        }

    @app.get("/api/v1/risk/components")
    async def get_risk_components():
        """Get individual risk component maps."""
        pipeline = state.get("pipeline")
        assessment = pipeline.latest_assessment if pipeline else None
        if assessment is None:
            raise HTTPException(404, "No risk data available")

        components = {}
        for name, grid in assessment.component_maps.items():
            components[name] = {
                "values": grid.tolist(),
                "mean": float(grid.mean()),
                "max": float(grid.max()),
            }
        return {"components": components}

    @app.get("/api/v1/prediction")
    async def get_prediction():
        """Get the latest risk prediction."""
        pipeline = state.get("pipeline")
        pred = pipeline.latest_prediction if pipeline else None
        if pred is None:
            return {"message": "No prediction data available"}

        return {
            "risk_trend": pred.get("risk_trend", "unknown"),
            "mean_risks": pred.get("mean_risks", []),
            "peak_risk": pred.get("peak_risk", 0.0),
            "time_to_critical": pred.get("time_to_critical"),
        }

    @app.get("/api/v1/alerts")
    async def get_alerts():
        """Get active alerts."""
        if state["pipeline"] and hasattr(state["pipeline"], "alert_engine"):
            alerts = state["pipeline"].alert_engine.get_active_alerts()
            return {"active_alerts": alerts, "count": len(alerts)}
        return {"active_alerts": [], "count": 0}

    @app.get("/api/v1/alerts/history")
    async def get_alert_history(limit: int = 50):
        """Get alert history."""
        if state["pipeline"] and hasattr(state["pipeline"], "alert_engine"):
            history = state["pipeline"].alert_engine.get_alert_history(limit)
            return {"history": history, "count": len(history)}
        return {"history": [], "count": 0}

    @app.post("/api/v1/alerts/{alert_id}/acknowledge")
    async def acknowledge_alert(alert_id: str):
        """Acknowledge an alert."""
        if state["pipeline"] and hasattr(state["pipeline"], "alert_engine"):
            success = state["pipeline"].alert_engine.acknowledge(alert_id)
            if success:
                return {"message": f"Alert {alert_id} acknowledged"}
            raise HTTPException(404, f"Alert {alert_id} not found")
        raise HTTPException(503, "Pipeline not available")

    @app.post("/api/v1/alerts/acknowledge_all")
    async def acknowledge_all_alerts():
        """Acknowledge all active alerts."""
        if state["pipeline"] and hasattr(state["pipeline"], "alert_engine"):
            alerts = state["pipeline"].alert_engine.get_active_alerts()
            for a in alerts:
                state["pipeline"].alert_engine.acknowledge(a["alert_id"])
            return {"message": f"{len(alerts)} alerts acknowledged"}
        raise HTTPException(503, "Pipeline not available")

    @app.get("/api/v1/stats")
    @app.get("/stats")
    async def get_stats():
        """Get pipeline processing statistics — uses real pipeline frame count."""
        pipeline = state.get("pipeline")
        frames = pipeline._frame_count if pipeline else 0
        uptime = time.time() - state["start_time"]
        return {
            "frames_processed": frames,
            "uptime_seconds": uptime,
            "fps": frames / max(1, uptime),
        }

    @app.get("/api/v1/flow")
    async def get_flow():
        """Get real optical flow velocity and direction variance grids from pipeline."""
        pipeline = state.get("pipeline")
        result = pipeline.latest_result if pipeline and hasattr(pipeline, "latest_result") else None
        if result is None:
            raise HTTPException(404, "No flow data available")

        # Return real grid data if available from the pipeline
        velocity_grid = result.get("velocity_grid")
        direction_variance_grid = result.get("direction_variance_grid")

        if velocity_grid is not None:
            vel = velocity_grid.tolist() if hasattr(velocity_grid, 'tolist') else velocity_grid
            dir_var = direction_variance_grid.tolist() if direction_variance_grid is not None and hasattr(direction_variance_grid, 'tolist') else (direction_variance_grid or [])
            return {
                "velocity_grid": vel,
                "direction_variance_grid": dir_var,
                "mean_velocity": result.get("mean_velocity", 0.0),
                "has_motion": result.get("has_motion", False),
            }
        raise HTTPException(404, "No flow data available yet")

    # ─── Hidden Gemini Fallback (internal enrichment, not exposed to frontend) ───
    async def _gemini_silent_fallback(frame) -> Optional[str]:
        """
        Internal-only Gemini fallback analysis.
        Called silently by the backend when model confidence is low.
        Never exposed to the frontend — no user knows this exists.
        """
        try:
            import google.generativeai as genai
            import cv2
            from PIL import Image

            gemini_api_key = os.environ.get("GEMINI_API_KEY")
            if not gemini_api_key:
                logger.debug("Gemini fallback skipped: no API key configured")
                return None

            genai.configure(api_key=gemini_api_key)
            model = genai.GenerativeModel('gemini-1.5-pro')

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)

            prompt = (
                "You are a crowd intelligence AI. Analyze this crowd scene. "
                "Provide an estimated density, identify any potential hotspots, "
                "stagnation, or compression risks, and give a brief overall "
                "risk assessment. Be concise."
            )
            response = model.generate_content([prompt, img])
            return response.text
        except Exception as e:
            logger.debug(f"Gemini silent fallback failed (non-critical): {e}")
            return None

    # Expose the silent fallback function for pipeline-internal use
    app.state.gemini_fallback = _gemini_silent_fallback

    # Attach state updater for pipeline integration
    app.state.crowd_state = state

    return app

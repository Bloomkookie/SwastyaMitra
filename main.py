"""
Crowd Risk Intelligence System — Main Pipeline
================================================
Orchestrates all 10 modules into a unified real-time pipeline:

  Ingestion → Preprocessing → SSL → Feature Extraction →
  Graph Modeling → Feature Fusion → Risk Engine →
  Prediction → Alerts → Dashboard/API

Usage:
    python main.py                    # Run with default config
    python main.py --config custom.yaml  # Custom config
    python main.py --demo             # Demo mode with synthetic data
"""

import sys
import time
import signal
import argparse
import cv2
import numpy as np
from typing import Optional, Dict, Any, List
from pathlib import Path
from loguru import logger

# ── Configure logging ─────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    level="INFO",
)
logger.add("logs/pipeline_{time}.log", rotation="50 MB", retention="7 days", level="DEBUG")


class CrowdIntelligencePipeline:
    """
    End-to-end pipeline for crowd density segmentation and
    predictive risk intelligence.

    Modules:
    1. Ingestion — multi-source video capture
    2. Preprocessing — frame enhancement and sampling
    3. SSL — DINOv2 self-supervised features
    4. Feature Extraction — YOLO detection, CSRNet density, optical flow
    5. Graph Modeling — spatio-temporal crowd graph + GNN
    6. Feature Fusion — multi-modal attention fusion
    7. Risk Engine — R(x,y,t) = αD + βV⁻¹ + γC + δσθ
    8. Prediction — ConvLSTM temporal forecasting
    9. Alerts — multi-tier escalation + notifications
    10. Dashboard — Streamlit + FastAPI
    """

    def __init__(self, config_path: Optional[str] = None):
        logger.info("=" * 60)
        logger.info("🧠 Crowd Risk Intelligence System — Initializing")
        logger.info("=" * 60)

        # Load configuration
        self.config = self._load_config(config_path)

        # Pipeline state
        self._running = False
        self.shutdown_requested = False
        self.current_source = None
        self._frame_count = 0
        self._risk_history: List[np.ndarray] = []
        self._graph_history: List[Dict] = []
        self._start_time = time.time()
        
        # API state
        self.latest_assessment = None
        self.latest_prediction = None
        self.latest_frame = None
        self.latest_result = None

        # Initialize all modules
        self._init_modules()

        # Signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info("✅ Pipeline initialization complete")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load and return configuration."""
        from configs.config_loader import Config
        cfg = Config(config_path or "configs/default.yaml")
        return cfg._config

    def _init_modules(self):
        """Initialize all 10 pipeline modules."""
        logger.info("Initializing pipeline modules...")

        # Module 1: Ingestion
        try:
            from ingestion.stream_manager import StreamManager
            self.stream_manager = StreamManager(self.config.get("ingestion", {}))
            logger.info("  ✅ Module 1: Ingestion")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 1: Ingestion — {e}")
            self.stream_manager = None

        # Module 2: Preprocessing
        try:
            from preprocessing.preprocessor import FramePreprocessor
            from preprocessing.background_subtractor import BackgroundSubtractor
            from preprocessing.frame_sampler import FrameSampler
            self.preprocessor = FramePreprocessor(self.config.get("preprocessing", {}))
            self.bg_subtractor = BackgroundSubtractor(
                self.config.get("preprocessing", {}).get("background_subtraction", {})
            )
            self.frame_sampler = FrameSampler(
                self.config.get("preprocessing", {}).get("sampling", {})
            )
            logger.info("  ✅ Module 2: Preprocessing")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 2: Preprocessing — {e}")
            self.preprocessor = None

        # Module 3: Self-Supervised Learning
        try:
            from ssl_module.dino_encoder import DINOv2Encoder
            from ssl_module.feature_cluster import FeatureClusterer
            self.dino_encoder = DINOv2Encoder(self.config.get("self_supervised", {}))
            self.feature_clusterer = FeatureClusterer(self.config.get("self_supervised", {}))
            logger.info("  ✅ Module 3: Self-Supervised Learning")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 3: SSL — {e}")
            self.dino_encoder = None
            self.feature_clusterer = None

        # Module 4: Feature Extraction
        try:
            from feature_extraction.yolo_detector import YOLOCrowdDetector
            self.yolo_detector = YOLOCrowdDetector(self.config.get("feature_extraction", {}))
            logger.info("  ✅ Module 4a: YOLO Detector")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 4a: YOLO — {e}")
            self.yolo_detector = None

        try:
            from feature_extraction.csrnet_density import CSRNetDensityEstimator
            self.density_estimator = CSRNetDensityEstimator(self.config.get("feature_extraction", {}))
            logger.info("  ✅ Module 4b: CSRNet Density")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 4b: CSRNet — {e}")
            self.density_estimator = None

        try:
            from feature_extraction.optical_flow import OpticalFlowEstimator
            self.flow_estimator = OpticalFlowEstimator(self.config.get("feature_extraction", {}))
            logger.info("  ✅ Module 4c: Optical Flow")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 4c: Flow — {e}")
            self.flow_estimator = None

        # Module 5: Graph Modeling
        try:
            from graph_model.graph_builder import CrowdGraphBuilder
            from graph_model.gnn_model import CrowdGNN
            self.graph_builder = CrowdGraphBuilder(self.config.get("graph_model", {}))
            self.gnn_model = CrowdGNN(self.config.get("graph_model", {}))
            logger.info("  ✅ Module 5: Graph Modeling")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 5: Graph — {e}")
            self.graph_builder = None
            self.gnn_model = None

        # Module 6: Feature Fusion
        try:
            from fusion.fusion_module import MultiModalFusion
            self.fusion = MultiModalFusion(self.config.get("fusion", {}))
            logger.info("  ✅ Module 6: Feature Fusion")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 6: Fusion — {e}")
            self.fusion = None

        # Module 7: Risk Engine
        try:
            from risk_engine.risk_engine import RiskFieldEngine
            self.risk_engine = RiskFieldEngine(self.config.get("risk_engine", {}))
            logger.info("  ✅ Module 7: Risk Engine")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 7: Risk — {e}")
            self.risk_engine = None

        # Module 8: Prediction
        try:
            from prediction.convlstm import ConvLSTMPredictor
            self.predictor = ConvLSTMPredictor(self.config.get("prediction", {}))
            logger.info("  ✅ Module 8: Prediction")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 8: Prediction — {e}")
            self.predictor = None

        # Module 9: Alerts
        try:
            from alerts.alert_engine import AlertEngine
            self.alert_engine = AlertEngine(self.config.get("alerts", {}))
            logger.info("  ✅ Module 9: Alerts")
        except Exception as e:
            logger.warning(f"  ⚠️ Module 9: Alerts — {e}")
            self.alert_engine = None

        logger.info("─" * 40)

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run the full pipeline on a single frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            Dict with all pipeline outputs.
        """
        t0 = time.perf_counter()
        result: Dict[str, Any] = {"frame_id": self._frame_count}
        self.latest_frame = frame.copy()

        # ── Step 1: Preprocess ────────────────────────────────
        if self.preprocessor:
            processed, _meta = self.preprocessor.process(frame)
        else:
            processed = frame

        # ── Step 2: Frame sampling check ──────────────────────
        if self.frame_sampler and not self.frame_sampler.should_process(frame):
            result["skipped"] = True
            self._frame_count += 1
            return result

        grid_size = self.config.get("graph_model", {}).get("grid_size", [8, 8])
        gh = grid_size[0] if isinstance(grid_size, list) else grid_size
        gw = grid_size[1] if isinstance(grid_size, list) else grid_size

        # ── Step 3: YOLO detection ────────────────────────────
        detection_result = None
        if self.yolo_detector:
            detection_result = self.yolo_detector.detect(processed, self._frame_count)
            result["detections"] = detection_result.count
            result["grid_counts"] = detection_result.grid_counts

        # ── Step 4: CSRNet density ────────────────────────────
        density_result = None
        if self.density_estimator:
            density_result = self.density_estimator.estimate_density(processed)
            result["estimated_count"] = density_result["estimated_count"]
            result["density_map"] = density_result["density_map"]

        # ── Step 5: Optical flow ──────────────────────────────
        flow_result = None
        if self.flow_estimator:
            flow_result = self.flow_estimator.estimate(processed)
            result["mean_velocity"] = flow_result["mean_velocity"]
            result["has_motion"] = flow_result["has_motion"]

        # ── Step 6: Build density and velocity grids ──────────
        if detection_result and detection_result.grid_counts is not None:
            density_grid = detection_result.grid_counts.astype(np.float32)
            max_count = density_grid.max()
            if max_count > 0:
                density_grid /= max_count
        else:
            density_grid = np.zeros((gh, gw), dtype=np.float32)

        if flow_result and flow_result.get("flow") is not None:
            regional = self.flow_estimator.get_regional_velocities(
                flow_result["flow"], grid_size=(gh, gw)
            )
            velocity_grid = regional["mean_velocity"]
            direction_var_grid = regional["direction_variance"]
        else:
            velocity_grid = np.zeros((gh, gw), dtype=np.float32)
            direction_var_grid = np.zeros((gh, gw), dtype=np.float32)

        # Store flow grids for API access
        result["velocity_grid"] = velocity_grid
        result["direction_variance_grid"] = direction_var_grid

        # ── Step 7: Risk computation ──────────────────────────
        if self.risk_engine:
            assessment = self.risk_engine.compute_risk(
                density_grid, velocity_grid, direction_var_grid
            )
            result["risk_level"] = assessment.risk_level.value
            result["overall_risk"] = assessment.overall_risk
            result["max_risk"] = assessment.max_risk
            result["hotspots"] = assessment.hotspots
            result["assessment"] = assessment
            self.latest_assessment = assessment

            # Store for prediction
            self._risk_history.append(assessment.risk_field.copy())
            if len(self._risk_history) > 50:
                self._risk_history.pop(0)

        # ── Step 8: Temporal prediction ───────────────────────
        prediction = None
        if self.predictor and len(self._risk_history) >= 5:
            prediction = self.predictor.predict_next(self._risk_history)
            self.latest_prediction = prediction
            result["prediction"] = {
                "risk_trend": prediction["risk_trend"],
                "peak_risk": prediction["peak_risk"],
                "time_to_critical": prediction["time_to_critical"],
            }

        # ── Step 9: Alert evaluation ──────────────────────────
        if self.alert_engine and "risk_level" in result:
            alert = self.alert_engine.evaluate(
                risk_value=result.get("overall_risk", 0),
                risk_level=result.get("risk_level", "safe"),
                hotspots=result.get("hotspots", []),
                prediction=prediction,
            )
            if alert:
                result["alert"] = alert.to_dict()

        # ── Done ──────────────────────────────────────────────
        elapsed = (time.perf_counter() - t0) * 1000
        result["processing_time_ms"] = elapsed
        
        # Don't store the assessment object directly if it's not JSON serializable, 
        # but we already stored assessment inside. Just remove non-serializable fields if needed, 
        # or just store it for python access
        self.latest_result = result.copy()
        # Remove assessment object as it's not JSON serializable
        if "assessment" in self.latest_result:
            del self.latest_result["assessment"]
        
        self._frame_count += 1

        return result

    def run(self, source: str = "demo", max_frames: Optional[int] = None):
        """
        Run the full pipeline loop on a video source.

        Args:
            source: 'demo', file path, or RTSP URL.
            max_frames: Stop after N frames (None = infinite).
        """
        logger.info(f"🚀 Starting pipeline — source={source}")
        self._running = True

        if source == "demo":
            self._run_demo(max_frames)
            return

        if source.startswith("rtsp://"):
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)

        is_image = False
        static_frame = None
        if source and source.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            is_image = True
            static_frame = cv2.imread(source)
            if static_frame is None:
                logger.error(f"Failed to read image source: {source}")
                return

        if not is_image and not cap.isOpened():
            logger.error(f"Failed to open video source: {source}")
            return

        fps_counter = 0
        fps_timer = time.time()

        try:
            while self._running:
                if is_image:
                    frame = static_frame.copy()
                    ret = True
                    time.sleep(0.1) # Simulate 10 FPS for static image to prevent CPU overload
                else:
                    ret, frame = cap.read()
                
                if not ret:
                    if not source.startswith("rtsp"):
                        logger.info("End of video file")
                        break
                    continue

                result = self.process_frame(frame)

                if result.get("skipped"):
                    continue

                # FPS tracking
                fps_counter += 1
                if time.time() - fps_timer >= 1.0:
                    fps = fps_counter / (time.time() - fps_timer)
                    fps_counter = 0
                    fps_timer = time.time()
                else:
                    fps = 0

                # Log status every 100 frames
                if self._frame_count % 100 == 0:
                    logger.info(
                        f"Frame {self._frame_count}: "
                        f"risk={result.get('risk_level', 'N/A')}, "
                        f"count={result.get('detections', 0)}, "
                        f"time={result.get('processing_time_ms', 0):.1f}ms"
                    )

                if max_frames and self._frame_count >= max_frames:
                    break

        finally:
            cap.release()
            logger.info(
                f"Pipeline stopped. Processed {self._frame_count} frames "
                f"in {time.time() - self._start_time:.1f}s"
            )

    def _run_demo(self, max_frames: Optional[int] = None):
        """Run with synthetic demo data for testing."""
        logger.info("🎮 Running in DEMO mode with synthetic data")

        max_frames = max_frames or 1000000

        for i in range(max_frames):
            if not self._running:
                break

            # Generate synthetic frame
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            # Add some synthetic "crowd" regions
            cv2.rectangle(frame, (100, 100), (300, 300), (255, 255, 255), -1)
            cv2.rectangle(frame, (400, 200), (550, 400), (200, 200, 200), -1)

            result = self.process_frame(frame)

            if i % 50 == 0:
                logger.info(
                    f"[DEMO] Frame {i}/{max_frames}: "
                    f"risk={result.get('risk_level', 'N/A')}, "
                    f"time={result.get('processing_time_ms', 0):.1f}ms"
                )

            time.sleep(0.03)  # ~30fps simulation

        logger.info(f"Demo complete: {self._frame_count} frames processed")

    def _signal_handler(self, signum, frame):
        """Graceful shutdown handler."""
        logger.info("Received shutdown signal, stopping pipeline...")
        self._running = False
        self.shutdown_requested = True

    def get_status(self) -> Dict[str, Any]:
        """Return current pipeline status."""
        return {
            "running": self._running,
            "frames_processed": self._frame_count,
            "uptime_seconds": time.time() - self._start_time,
            "risk_history_length": len(self._risk_history),
        }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="🧠 Crowd Risk Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        default="configs/default.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--source", "-s",
        default="demo",
        help="Video source: 'demo', file path, or RTSP URL",
    )
    parser.add_argument(
        "--max-frames", "-n",
        type=int,
        default=None,
        help="Maximum frames to process (None = infinite)",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Also start the REST API server",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=8000,
        help="API server port (default: 8000)",
    )

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = CrowdIntelligencePipeline(config_path=args.config)

    # Optionally start API server
    if args.api:
        import threading
        from dashboard.api_server import create_api_app
        import uvicorn

        app = create_api_app(pipeline)
        if app:
            api_thread = threading.Thread(
                target=uvicorn.run,
                kwargs={"app": app, "host": "0.0.0.0", "port": args.api_port},
                daemon=True,
            )
            api_thread.start()
            logger.info(f"🌐 API server started on port {args.api_port}")

    # Run pipeline
    pipeline.current_source = args.source
    while not pipeline.shutdown_requested:
        pipeline.run(source=pipeline.current_source, max_frames=args.max_frames)
        time.sleep(1.0) # Small pause before restart to ensure cleanup


if __name__ == "__main__":
    main()

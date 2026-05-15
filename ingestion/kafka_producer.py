"""
Kafka Frame Producer
====================
Publishes video frames to Kafka topics for distributed processing.
"""

import pickle
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger


@dataclass
class KafkaConfig:
    bootstrap_servers: str = "localhost:9092"
    topic: str = "video-frames"
    batch_size: int = 10
    compression: str = "lz4"
    max_message_bytes: int = 10_000_000
    acks: str = "1"
    retries: int = 3


class FrameProducer:
    """Kafka producer for distributing video frames. Falls back gracefully when unavailable."""

    def __init__(self, config: Optional[KafkaConfig] = None):
        self.config = config or KafkaConfig()
        self._producer = None
        self._available = False
        self._sent_count = 0
        self._error_count = 0
        self._initialize()

    def _initialize(self):
        try:
            from confluent_kafka import Producer
            conf = {
                "bootstrap.servers": self.config.bootstrap_servers,
                "message.max.bytes": self.config.max_message_bytes,
                "compression.type": self.config.compression,
                "acks": self.config.acks,
                "retries": self.config.retries,
                "batch.num.messages": self.config.batch_size,
            }
            self._producer = Producer(conf)
            self._available = True
            logger.info(f"Kafka producer initialized: {self.config.bootstrap_servers}")
        except ImportError:
            logger.warning("confluent-kafka not installed. Local mode.")
            self._available = False
        except Exception as e:
            logger.warning(f"Kafka unavailable: {e}. Local mode.")
            self._available = False

    def _delivery_callback(self, err, msg):
        if err:
            self._error_count += 1
            logger.error(f"Kafka delivery failed: {err}")
        else:
            self._sent_count += 1

    def send_frame(self, frame: np.ndarray, metadata: Dict[str, Any], topic: Optional[str] = None) -> bool:
        if not self._available:
            return False
        try:
            payload = pickle.dumps({"frame": frame.tobytes(), "shape": frame.shape, "dtype": str(frame.dtype), "metadata": metadata})
            self._producer.produce(topic or self.config.topic, value=payload, key=str(metadata.get("frame_id", "")).encode(), callback=self._delivery_callback)
            self._producer.poll(0)
            return True
        except Exception as e:
            self._error_count += 1
            logger.error(f"Failed to send frame: {e}")
            return False

    def flush(self, timeout: float = 10.0) -> int:
        if not self._available:
            return 0
        return self._producer.flush(timeout)

    def close(self):
        if self._available and self._producer:
            self.flush()
            logger.info(f"Kafka closed. Sent: {self._sent_count}, Errors: {self._error_count}")

    @property
    def is_available(self) -> bool:
        return self._available

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

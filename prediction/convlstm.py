"""
ConvLSTM Predictor
===================
Convolutional LSTM for spatiotemporal forecasting of risk fields.
Predicts future risk evolution from a sequence of past risk maps.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from loguru import logger


class ConvLSTMCell(nn.Module):
    """Single ConvLSTM cell with peephole connections."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,  # i, f, g, o gates
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C_in, H, W) input tensor.
            state: Tuple of (h, c), each (B, C_hidden, H, W).

        Returns:
            (h_next, c_next) tuple.
        """
        B, _, H, W = x.shape

        if state is None:
            h = torch.zeros(B, self.hidden_channels, H, W, device=x.device)
            c = torch.zeros(B, self.hidden_channels, H, W, device=x.device)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)

        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTMPredictor(nn.Module):
    """
    Multi-layer ConvLSTM for risk field temporal prediction.

    Takes a sequence of T risk maps and predicts H future risk maps.

    Architecture:
        Input → [ConvLSTM × num_layers] → Conv1x1 → Predicted risk maps
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = config or {}
        clstm_cfg = cfg.get("convlstm", cfg)

        self.input_channels = clstm_cfg.get("input_channels", 1)
        self.hidden_channels = clstm_cfg.get("hidden_channels", [64, 64, 64])
        self.kernel_size = clstm_cfg.get("kernel_size", 3)
        self.num_layers = clstm_cfg.get("num_layers", 3)
        self.seq_length = clstm_cfg.get("sequence_length", 10)
        self.pred_horizon = clstm_cfg.get("prediction_horizon", 5)

        if isinstance(self.hidden_channels, int):
            self.hidden_channels = [self.hidden_channels] * self.num_layers

        # Build ConvLSTM layers
        self.cells = nn.ModuleList()
        in_ch = self.input_channels
        for h_ch in self.hidden_channels:
            self.cells.append(ConvLSTMCell(in_ch, h_ch, self.kernel_size))
            in_ch = h_ch

        # Output conv: map last hidden to prediction
        self.output_conv = nn.Sequential(
            nn.Conv2d(self.hidden_channels[-1], 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, self.pred_horizon, 1),
            nn.Sigmoid(),  # risk values in [0, 1]
        )

        self.device = self._get_device()
        self.to(self.device)

        param_count = sum(p.numel() for p in self.parameters())
        logger.info(
            f"ConvLSTMPredictor: layers={self.num_layers}, "
            f"hidden={self.hidden_channels}, seq={self.seq_length}, "
            f"horizon={self.pred_horizon}, params={param_count:,}"
        )

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, T, C, H, W) sequence of input maps.

        Returns:
            (B, pred_horizon, H, W) predicted future risk maps.
        """
        B, T, C, H, W = x.shape

        # Initialize hidden states
        states = [None] * len(self.cells)

        # Encode sequence
        for t in range(T):
            input_t = x[:, t]  # (B, C, H, W)
            for layer_idx, cell in enumerate(self.cells):
                h, c = cell(input_t, states[layer_idx])
                states[layer_idx] = (h, c)
                input_t = h  # output of this layer is input to next

        # Decode: use last hidden state to predict future
        last_hidden = states[-1][0]  # (B, hidden[-1], H, W)
        predictions = self.output_conv(last_hidden)  # (B, pred_horizon, H, W)

        return predictions

    @torch.no_grad()
    def predict_from_sequence(
        self,
        risk_sequence: List[np.ndarray],
    ) -> np.ndarray:
        """
        Predict future risk maps from a sequence of past risk maps.

        Args:
            risk_sequence: List of T numpy arrays, each (H, W).

        Returns:
            (pred_horizon, H, W) array of predicted future risk maps.
        """
        self.eval()

        # Pad or truncate to seq_length
        while len(risk_sequence) < self.seq_length:
            risk_sequence.insert(0, risk_sequence[0])
        risk_sequence = risk_sequence[-self.seq_length:]

        # Stack into tensor: (1, T, 1, H, W)
        stacked = np.stack(risk_sequence, axis=0)  # (T, H, W)
        tensor = (
            torch.from_numpy(stacked)
            .float()
            .unsqueeze(0)  # batch
            .unsqueeze(2)  # channel
            .to(self.device)
        )

        preds = self.forward(tensor)  # (1, horizon, H, W)
        return preds.squeeze(0).cpu().numpy()

    def predict_next(self, risk_history: List[np.ndarray]) -> Dict[str, Any]:
        """
        High-level prediction interface.

        Returns:
            Dict with 'predictions', 'risk_trend', 'peak_risk',
            'time_to_critical'.
        """
        preds = self.predict_from_sequence(risk_history)

        # Analyze trend
        mean_risks = [float(p.mean()) for p in preds]
        current_risk = float(risk_history[-1].mean())

        trend = "stable"
        if mean_risks[-1] > current_risk * 1.1:
            trend = "increasing"
        elif mean_risks[-1] < current_risk * 0.9:
            trend = "decreasing"

        # Time to critical (if any prediction > 0.95)
        time_to_critical = None
        for t, risk in enumerate(mean_risks):
            if risk >= 0.95:
                time_to_critical = t + 1
                break

        return {
            "predictions": preds,
            "mean_risks": mean_risks,
            "risk_trend": trend,
            "peak_risk": float(np.max(preds)),
            "time_to_critical": time_to_critical,
        }

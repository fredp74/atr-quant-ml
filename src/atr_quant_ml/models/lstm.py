"""LSTM directional forecasting model."""

import torch
from torch import nn


class LSTMPredictor(nn.Module):
    """Configurable LSTM binary classifier."""

    def __init__(
        self,
        input_size: int = 69,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.output = nn.Linear(hidden_size, 1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        sequence, _ = self.lstm(x)

        last_state = sequence[:, -1, :]

        return self.output(last_state)

    @torch.no_grad()
    def predict_proba(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        self.eval()

        return torch.sigmoid(self.forward(x))

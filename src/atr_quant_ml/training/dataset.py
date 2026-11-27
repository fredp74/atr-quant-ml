"""Time-series sequence datasets."""

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """Sequences ending at each prediction timestamp."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        sequence_length: int = 60,
    ):
        if sequence_length < 1:
            raise ValueError("Invalid sequence length")

        if len(features) != len(targets):
            raise ValueError("Features and targets mismatch")

        if len(features) < sequence_length:
            raise ValueError("Insufficient observations")

        if not np.isfinite(features).all():
            raise ValueError("Non-finite features")

        if not np.isin(targets, [0, 1]).all():
            raise ValueError("Targets must be binary")

        self.features = torch.as_tensor(
            features,
            dtype=torch.float32,
        )

        self.targets = torch.as_tensor(
            targets,
            dtype=torch.float32,
        ).reshape(-1, 1)

        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.features) - self.sequence_length + 1

    def __getitem__(self, index):
        end = index + self.sequence_length

        return (
            self.features[index:end],
            self.targets[end - 1],
        )

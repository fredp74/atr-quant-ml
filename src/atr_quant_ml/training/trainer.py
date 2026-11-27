"""CPU-compatible LSTM training engine."""

from copy import deepcopy
import random

import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from atr_quant_ml.models import LSTMPredictor
from atr_quant_ml.training.dataset import SequenceDataset


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMTrainer:

    def __init__(
        self,
        input_size: int = 69,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        sequence_length: int = 60,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 30,
        patience: int = 5,
        device: str = "cpu",
        seed: int = 42,
    ):
        set_seed(seed)

        self.device = torch.device(device)

        self.model_config = {
            "input_size": input_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
        }

        self.model = LSTMPredictor(
            **self.model_config
        ).to(self.device)

        self.scaler = StandardScaler()
        self.sequence_length = sequence_length
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.history = []
        self.fitted = False

    def _loader(self, x, y, shuffle=False):

        dataset = SequenceDataset(
            x,
            y,
            self.sequence_length,
        )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
        )

    def fit(
        self,
        x_train,
        y_train,
        x_val,
        y_val,
        verbose=True,
    ):
        self.history = []
        self.fitted = False

        x_train = self.scaler.fit_transform(x_train)
        x_val = self.scaler.transform(x_val)

        train_loader = self._loader(
            x_train, y_train, shuffle=True
        )

        val_loader = self._loader(x_val, y_val)

        criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
        )

        best_loss = float("inf")
        best_state = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):

            self.model.train()
            train_loss = 0.0
            train_count = 0

            for x, y in train_loader:

                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()

                logits = self.model(x)
                loss = criterion(logits, y)

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0
                )

                optimizer.step()

                train_loss += loss.item() * len(x)
                train_count += len(x)

            self.model.eval()

            val_loss = 0.0
            val_count = 0

            with torch.no_grad():

                for x, y in val_loader:

                    x = x.to(self.device)
                    y = y.to(self.device)

                    loss = criterion(self.model(x), y)

                    val_loss += loss.item() * len(x)
                    val_count += len(x)

            train_loss /= train_count
            val_loss /= val_count

            if not np.isfinite(val_loss):
                raise RuntimeError("Non-finite validation loss")

            self.history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            })

            if verbose:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train {train_loss:.6f} | "
                    f"Val {val_loss:.6f}"
                )

            if val_loss < best_loss - 1e-5:

                best_loss = val_loss

                best_state = deepcopy(
                    self.model.state_dict()
                )

                stale_epochs = 0

            else:
                stale_epochs += 1

                if stale_epochs >= self.patience:

                    if verbose:
                        print("Early stopping triggered")

                    break

        if best_state is None:
            raise RuntimeError("Training failed")

        self.model.load_state_dict(best_state)
        self.model.eval()
        self.fitted = True

        return self

    @torch.no_grad()
    def predict_proba(self, x):

        if not self.fitted:
            raise RuntimeError("Model is not fitted")

        x = self.scaler.transform(x)

        dummy_targets = np.zeros(len(x))

        loader = self._loader(x, dummy_targets)

        probabilities = []

        self.model.eval()

        for features, _ in loader:

            features = features.to(self.device)

            p = self.model.predict_proba(features)

            probabilities.append(
                p.cpu().numpy().reshape(-1)
            )

        return np.concatenate(probabilities)

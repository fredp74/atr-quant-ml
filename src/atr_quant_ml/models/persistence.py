"""Model artifact persistence."""

import json
from pathlib import Path

import joblib
import torch

from atr_quant_ml.training.trainer import LSTMTrainer


def save_model(
    trainer: LSTMTrainer,
    directory,
    metadata: dict | None = None,
):

    if not trainer.fitted:
        raise RuntimeError("Cannot save unfitted model")

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    torch.save(
        trainer.model.state_dict(),
        path / "model.pt",
    )

    joblib.dump(
        trainer.scaler,
        path / "scaler.joblib",
    )

    config = {
        **trainer.model_config,
        "sequence_length": trainer.sequence_length,
        "metadata": metadata or {},
    }

    (path / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )


def load_model(directory, device="cpu"):

    path = Path(directory)

    config = json.loads(
        (path / "config.json").read_text(
            encoding="utf-8"
        )
    )

    metadata = config.pop("metadata", {})

    trainer = LSTMTrainer(
        **config,
        device=device,
    )

    state = torch.load(
        path / "model.pt",
        map_location=device,
        weights_only=True,
    )

    trainer.model.load_state_dict(state)

    trainer.scaler = joblib.load(
        path / "scaler.joblib"
    )

    trainer.model.eval()
    trainer.fitted = True

    return trainer, metadata

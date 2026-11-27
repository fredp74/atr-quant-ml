"""Configuration for the ATR Quant ML research API."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class APISettings(BaseModel):
    """Validated, immutable API configuration."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    title: str = "ATR Quant ML Research API"
    api_version: Literal["v1"] = "v1"
    package_version: str = "0.1.0"
    build: str = "015"

    organization: str = "AlgoTradingResearch"

    archive_root: Path = Field(
        default_factory=lambda: Path(
            "docs/research"
        ).resolve()
    )

    host: Literal["127.0.0.1"] = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    default_limit: Literal[100] = 100
    maximum_limit: Literal[1000] = 1000

    research_only: Literal[True] = True
    read_only: Literal[True] = True

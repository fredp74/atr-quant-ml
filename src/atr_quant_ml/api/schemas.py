"""Public response contracts for the research API."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)


SHA256 = Annotated[
    str,
    Field(pattern=r"^[a-f0-9]{64}$"),
]

NonNegativeInt = Annotated[int, Field(ge=0)]

Scalar = (
    StrictBool
    | StrictInt
    | StrictFloat
    | StrictStr
    | None
)


class APIModel(BaseModel):
    """Common public API validation rules."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class HealthResponse(APIModel):
    status: Literal["ok"] = "ok"
    service: str = "ATR Quant ML Research API"
    read_only: Literal[True] = True


class VersionResponse(APIModel):
    api_version: Literal["v1"] = "v1"
    package_version: str
    build: str
    organization: str
    research_only: Literal[True] = True


class ExperimentSummary(APIModel):
    experiment_id: str
    build: str
    title: str
    archive: str
    inference_scope: str
    prospective_validation: bool
    dataset_count: NonNegativeInt
    chart_count: NonNegativeInt


class ExperimentDetail(ExperimentSummary):
    description: str
    limitations: list[str] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(
        default_factory=dict
    )


class ExperimentList(APIModel):
    count: NonNegativeInt
    experiments: list[ExperimentSummary]

    @model_validator(mode="after")
    def validate_count(self):
        if self.count != len(self.experiments):
            raise ValueError("Invalid experiment count")
        return self


class DatasetInfo(APIModel):
    name: str
    source: str
    sha256: SHA256
    columns: list[str]
    total: NonNegativeInt


class DatasetCatalog(APIModel):
    experiment_id: str
    count: NonNegativeInt
    datasets: list[DatasetInfo]

    @model_validator(mode="after")
    def validate_count(self):
        if self.count != len(self.datasets):
            raise ValueError("Invalid dataset count")
        return self


class DatasetResponse(APIModel):
    experiment_id: str
    dataset: str
    source: str
    sha256: SHA256
    columns: list[str]
    total: NonNegativeInt
    offset: NonNegativeInt = 0
    limit: int = Field(default=100, ge=1, le=1000)
    count: NonNegativeInt
    rows: list[dict[str, Scalar]]

    @model_validator(mode="after")
    def validate_page(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate column names")

        if self.count != len(self.rows):
            raise ValueError("Invalid row count")

        expected = min(
            self.limit,
            max(0, self.total - self.offset),
        )

        if self.count != expected:
            raise ValueError("Invalid pagination")

        for row in self.rows:
            if list(row) != self.columns:
                raise ValueError("Invalid row schema")

        return self


class AnalyticsResponse(APIModel):
    experiment_id: str
    available: bool
    reason: str | None = None
    data: DatasetResponse | None = None

    @model_validator(mode="after")
    def validate_availability(self):
        if self.available:
            if self.data is None or self.reason is not None:
                raise ValueError("Invalid available response")

            if self.data.experiment_id != self.experiment_id:
                raise ValueError("Experiment ID mismatch")

        elif self.data is not None or not self.reason:
            raise ValueError("Invalid unavailable response")

        return self


class ChartInfo(APIModel):
    name: str
    source: str
    sha256: SHA256
    size_bytes: NonNegativeInt
    media_type: Literal["image/png"] = "image/png"
    url: str


class ChartCatalog(APIModel):
    experiment_id: str
    count: NonNegativeInt
    charts: list[ChartInfo]

    @model_validator(mode="after")
    def validate_count(self):
        if self.count != len(self.charts):
            raise ValueError("Invalid chart count")
        return self


class IntegrityResponse(APIModel):
    experiment_id: str
    expected_files: NonNegativeInt
    verified_files: NonNegativeInt
    missing_files: list[str]
    mismatched_files: list[str]
    uncovered_files: list[str]
    checksums_valid: bool
    coverage_complete: bool

    @model_validator(mode="after")
    def validate_integrity(self):
        missing = set(self.missing_files)
        mismatched = set(self.mismatched_files)
        uncovered = set(self.uncovered_files)

        for values, unique in (
            (self.missing_files, missing),
            (self.mismatched_files, mismatched),
            (self.uncovered_files, uncovered),
        ):
            if len(values) != len(unique):
                raise ValueError("Duplicate integrity entries")

        if missing & mismatched:
            raise ValueError("Overlapping integrity failures")

        accounted = (
            self.verified_files
            + len(missing)
            + len(mismatched)
        )

        if accounted != self.expected_files:
            raise ValueError("Invalid integrity counts")

        valid = not missing and not mismatched

        if self.checksums_valid != valid:
            raise ValueError("Invalid checksum status")

        complete = not missing and not uncovered

        if self.coverage_complete != complete:
            raise ValueError("Invalid coverage status")

        return self


class ErrorResponse(APIModel):
    code: str
    message: str

"""Read-only repository for verified research resources."""

import csv
import io
import json
import math
import re

from pathlib import Path, PurePosixPath

from atr_quant_ml.api.registry import (
    get_experiment,
    list_experiments,
)

from atr_quant_ml.api.integrity import (
    ArchiveIntegrityError,
    read_verified_resource,
    verify_archive,
)


DEFAULT_LIMIT = 100
MAX_LIMIT = 1000

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

INTEGER_PATTERN = re.compile(
    r"[+-]?(?:0|[1-9][0-9]*)"
)

FLOAT_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?"
    r"|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


class ResourceFormatError(ArchiveIntegrityError):
    """Invalid or unsupported archived resource format."""


def parse_cell(value: str):
    """Convert archived CSV values into JSON-safe scalars."""

    if value == "":
        return None

    lowered = value.lower()

    if lowered == "true":
        return True

    if lowered == "false":
        return False

    if lowered in {
        "nan", "inf", "+inf", "-inf",
        "infinity", "+infinity", "-infinity",
    }:
        raise ResourceFormatError(
            "Non-finite CSV value"
        )

    if INTEGER_PATTERN.fullmatch(value):
        try:
            return int(value)
        except ValueError:
            raise ResourceFormatError(
                "Invalid integer value"
            ) from None

    if FLOAT_PATTERN.fullmatch(value):
        # Preserve identifiers with leading zeroes.
        if re.fullmatch(r"[+-]?0[0-9]+", value):
            return value

        result = float(value)

        if not math.isfinite(result):
            raise ResourceFormatError(
                "Non-finite numeric value"
            )

        return result

    return value


def validate_pagination(
    offset: int,
    limit: int,
) -> None:
    """Validate bounded pagination parameters."""

    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid offset")

    if (
        type(limit) is not int
        or not 1 <= limit <= MAX_LIMIT
    ):
        raise ValueError("Invalid limit")


def parse_csv(
    data: bytes,
    offset: int = 0,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Parse CSV with bounded output and native column names."""

    validate_pagination(offset, limit)

    try:
        text = data.decode("utf-8-sig")

        stream = io.StringIO(text, newline="")

        reader = csv.reader(stream, strict=True)

        columns = next(reader, None)

        if (
            not columns
            or any(not name for name in columns)
            or len(columns) != len(set(columns))
        ):
            raise ResourceFormatError(
                "Invalid CSV header"
            )

        rows = []
        total = 0

        for index, values in enumerate(reader):
            if len(values) != len(columns):
                raise ResourceFormatError(
                    "Invalid CSV row width"
                )

            parsed = [
                parse_cell(value)
                for value in values
            ]

            if offset <= index < offset + limit:
                rows.append(dict(zip(columns, parsed)))

            total += 1

    except (UnicodeDecodeError, csv.Error):
        raise ResourceFormatError(
            "Invalid CSV resource"
        ) from None

    return {
        "columns": columns,
        "rows": rows,
        "total_rows": total,
        "offset": offset,
        "limit": limit,
        "returned_rows": len(rows),
    }


def reject_json_constant(value: str):
    raise ResourceFormatError(
        "Non-finite JSON constant"
    )


def unique_json_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ResourceFormatError(
                "Duplicate JSON key"
            )

        result[key] = value

    return result


def parse_metadata(data: bytes) -> dict:
    """Parse strict JSON metadata without changing values."""

    try:
        result = json.loads(
            data.decode("utf-8-sig"),
            parse_constant=reject_json_constant,
            object_pairs_hook=unique_json_object,
        )

        if not isinstance(result, dict):
            raise ResourceFormatError(
                "Metadata must be a JSON object"
            )

        # Also rejects numeric overflow to infinity.
        json.dumps(result, allow_nan=False)

    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ResourceFormatError(
            "Invalid JSON metadata"
        ) from None

    return result


class ArchiveRepository:
    """Read-only access to registered research archives."""

    def __init__(self, root: Path):
        self.root = Path(root).absolute()

    def experiments(self):
        return list_experiments()

    def experiment(self, experiment_id: str):
        return get_experiment(experiment_id)

    def integrity(self, experiment_id: str):
        experiment = self.experiment(experiment_id)

        return verify_archive(
            self.root,
            experiment,
        )

    def datasets(self, experiment_id: str) -> tuple[str, ...]:
        experiment = self.experiment(experiment_id)

        return tuple(
            PurePosixPath(path).stem
            for path in experiment.datasets
        )

    def charts(self, experiment_id: str) -> tuple[str, ...]:
        experiment = self.experiment(experiment_id)

        return tuple(
            PurePosixPath(path).stem
            for path in experiment.charts
        )

    def dataset(
        self,
        experiment_id: str,
        name: str,
        offset: int = 0,
        limit: int = DEFAULT_LIMIT,
    ) -> dict:

        validate_pagination(offset, limit)

        experiment = self.experiment(experiment_id)
        relative = experiment.dataset_path(name)

        data, sha256 = read_verified_resource(
            self.root,
            experiment,
            relative,
        )

        result = parse_csv(
            data,
            offset=offset,
            limit=limit,
        )

        return {
            "experiment_id": experiment_id,
            "name": name,
            "source": relative,
            "sha256": sha256,
            **result,
        }

    def metrics(
        self,
        experiment_id: str,
        offset: int = 0,
        limit: int = DEFAULT_LIMIT,
    ) -> dict | None:

        validate_pagination(offset, limit)

        experiment = self.experiment(experiment_id)

        if experiment.metrics is None:
            return None

        return self.dataset(
            experiment_id,
            PurePosixPath(experiment.metrics).stem,
            offset=offset,
            limit=limit,
        )

    def statistics(
        self,
        experiment_id: str,
        offset: int = 0,
        limit: int = DEFAULT_LIMIT,
    ) -> dict:

        experiment = self.experiment(experiment_id)

        return self.dataset(
            experiment_id,
            PurePosixPath(experiment.statistics).stem,
            offset=offset,
            limit=limit,
        )

    def metadata(
        self,
        experiment_id: str,
    ) -> dict:

        experiment = self.experiment(experiment_id)
        result = {}

        for relative in experiment.metadata:
            data, sha256 = read_verified_resource(
                self.root,
                experiment,
                relative,
            )

            result[relative] = {
                "sha256": sha256,
                "data": parse_metadata(data),
            }

        return result

    def chart(
        self,
        experiment_id: str,
        name: str,
    ) -> tuple[bytes, str]:

        experiment = self.experiment(experiment_id)
        relative = experiment.chart_path(name)

        data, sha256 = read_verified_resource(
            self.root,
            experiment,
            relative,
        )

        if not data.startswith(PNG_SIGNATURE):
            raise ResourceFormatError(
                "Invalid PNG signature"
            )

        return data, sha256

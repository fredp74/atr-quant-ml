"""Read-only SHA-256 verification for research archives."""

import hashlib
import ntpath
import re
import stat

from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from collections.abc import Mapping

from atr_quant_ml.api.registry import ExperimentDefinition
from atr_quant_ml.api.schemas import IntegrityResponse


MANIFEST_NAME = "SHA256SUMS.txt"
CHUNK_SIZE = 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_RESOURCE_BYTES = 64 * 1024 * 1024

MANIFEST_PATTERN = re.compile(
    r"([a-f0-9]{64})  (.+)"
)


class ArchiveIntegrityError(RuntimeError):
    """Unavailable, unsafe or invalid research archive."""


def is_windows_reserved(part: str) -> bool:
    """Check Windows reserved names across Python versions."""

    checker = getattr(ntpath, "isreserved", None)

    if checker is not None:
        return checker(part)

    return PureWindowsPath(part).is_reserved()


def validate_relative_path(relative: str) -> None:
    """Reject ambiguous and unsafe resource paths."""

    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)

    if (
        not relative
        or "\\" in relative
        or ":" in relative
        or posix.is_absolute()
        or windows.drive
        or windows.root
        or any(ord(char) < 32 for char in relative)
        or any(
            part in ("", ".", "..")
            for part in relative.split("/")
        )
        or any(
            part.endswith((" ", "."))
            or is_windows_reserved(part)
            for part in relative.split("/")
        )
    ):
        raise ArchiveIntegrityError("Unsafe resource path")


def reject_link(path: Path) -> None:
    """Reject symbolic links and Windows reparse points."""

    try:
        info = path.lstat()
    except FileNotFoundError:
        return

    attributes = getattr(
        info, "st_file_attributes", 0
    )

    reparse = getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
    )

    if (
        stat.S_ISLNK(info.st_mode)
        or attributes & reparse
    ):
        raise ArchiveIntegrityError(
            "Linked archive paths are not permitted"
        )


def safe_path(root: Path, relative: str) -> Path:
    """Resolve a relative path inside a trusted root."""

    validate_relative_path(relative)

    root = Path(root).absolute()

    try:
        for parent in (*reversed(root.parents), root):
            reject_link(parent)

        current = root

        for part in relative.split("/"):
            current = current / part
            reject_link(current)

        if not current.resolve().is_relative_to(
            root.resolve()
        ):
            raise ArchiveIntegrityError(
                "Resource escapes archive root"
            )

    except OSError:
        raise ArchiveIntegrityError(
            "Archive path unavailable"
        ) from None

    return current


def archive_directory(
    root: Path,
    experiment: ExperimentDefinition,
) -> Path:
    directory = safe_path(root, experiment.archive)

    if not directory.is_dir():
        raise ArchiveIntegrityError(
            "Research archive unavailable"
        )

    return directory


def sha256_file(path: Path) -> str:
    """Calculate SHA-256 without loading the entire file."""

    digest = hashlib.sha256()

    try:
        reject_link(path)

        if not path.is_file():
            raise ArchiveIntegrityError(
                "Resource is not a regular file"
            )

        with path.open("rb") as stream:
            while chunk := stream.read(CHUNK_SIZE):
                digest.update(chunk)

    except OSError:
        raise ArchiveIntegrityError(
            "Resource cannot be read"
        ) from None

    return digest.hexdigest()


def read_bounded(path: Path, maximum: int) -> bytes:
    """Read a regular file within a fixed size limit."""

    try:
        reject_link(path)

        if not path.is_file():
            raise ArchiveIntegrityError(
                "Resource is not a regular file"
            )

        with path.open("rb") as stream:
            data = stream.read(maximum + 1)

    except OSError:
        raise ArchiveIntegrityError(
            "Resource cannot be read"
        ) from None

    if len(data) > maximum:
        raise ArchiveIntegrityError(
            "Resource exceeds size limit"
        )

    return data


def load_manifest(
    archive: Path,
) -> Mapping[str, str]:
    """Parse and validate a root archive manifest."""

    path = safe_path(archive, MANIFEST_NAME)

    raw = read_bounded(path, MAX_MANIFEST_BYTES)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ArchiveIntegrityError(
            "Invalid manifest encoding"
        ) from None

    entries = {}
    normalized = set()

    for line in text.splitlines():
        match = MANIFEST_PATTERN.fullmatch(line)

        if match is None:
            raise ArchiveIntegrityError(
                "Invalid manifest entry"
            )

        digest, relative = match.groups()

        validate_relative_path(relative)

        key = relative.casefold()

        if (
            key == MANIFEST_NAME.casefold()
            or key in normalized
        ):
            raise ArchiveIntegrityError(
                "Duplicate or recursive manifest entry"
            )

        entries[relative] = digest
        normalized.add(key)

    if not entries:
        raise ArchiveIntegrityError("Empty manifest")

    return MappingProxyType(entries)


def verify_archive(
    root: Path,
    experiment: ExperimentDefinition,
) -> IntegrityResponse:
    """Verify all files covered by the root manifest."""

    archive = archive_directory(root, experiment)
    manifest = load_manifest(archive)

    missing = []
    mismatched = []
    verified = 0

    for relative, expected in manifest.items():
        path = safe_path(archive, relative)

        if not path.exists():
            missing.append(relative)
            continue

        if (
            not path.is_file()
            or sha256_file(path) != expected
        ):
            mismatched.append(relative)
            continue

        verified += 1

    actual = set()

    try:
        def raise_walk_error(error: OSError) -> None:
            raise error

        for directory, directories, files in archive.walk(
            follow_symlinks=False,
            on_error=raise_walk_error,
        ):
            for name in directories:
                reject_link(directory / name)

            for name in files:
                path = directory / name
                reject_link(path)

                relative = path.relative_to(
                    archive
                ).as_posix()

                if relative != MANIFEST_NAME:
                    actual.add(relative)

    except OSError:
        raise ArchiveIntegrityError(
            "Archive inventory unavailable"
        ) from None

    uncovered = sorted(actual - set(manifest))

    return IntegrityResponse(
        experiment_id=experiment.experiment_id,
        expected_files=len(manifest),
        verified_files=verified,
        missing_files=sorted(missing),
        mismatched_files=sorted(mismatched),
        uncovered_files=uncovered,
        checksums_valid=not missing and not mismatched,
        coverage_complete=not missing and not uncovered,
    )


def read_verified_resource(
    root: Path,
    experiment: ExperimentDefinition,
    relative: str,
) -> tuple[bytes, str]:
    """Return the exact bytes verified against SHA-256."""

    approved = (
        experiment.datasets
        + experiment.charts
        + experiment.metadata
    )

    if relative not in approved:
        raise KeyError("Unknown research resource")

    archive = archive_directory(root, experiment)
    manifest = load_manifest(archive)

    if relative not in manifest:
        raise ArchiveIntegrityError(
            "Resource is not covered by manifest"
        )

    path = safe_path(archive, relative)

    data = read_bounded(path, MAX_RESOURCE_BYTES)
    actual = hashlib.sha256(data).hexdigest()

    if actual != manifest[relative]:
        raise ArchiveIntegrityError(
            "Resource checksum mismatch"
        )

    return data, actual

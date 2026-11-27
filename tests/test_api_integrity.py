"""Tests for research archive integrity verification."""

import hashlib

from pathlib import Path

import pytest

from atr_quant_ml.api.integrity import (
    ArchiveIntegrityError,
    load_manifest,
    read_bounded,
    read_verified_resource,
    safe_path,
    sha256_file,
    verify_archive,
)

from atr_quant_ml.api.registry import (
    get_experiment,
    list_experiments,
)


ROOT = Path(__file__).resolve().parents[1] / "docs/research"

EXPERIMENT = get_experiment("EXP007")
RESOURCE = "evaluation/portfolio_metrics.csv"
CONTENT = b"strategy,sharpe\nA06_frozen,0.972597\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def archive(tmp_path):
    directory = tmp_path / EXPERIMENT.archive
    path = directory / RESOURCE

    path.parent.mkdir(parents=True)
    path.write_bytes(CONTENT)

    manifest = directory / "SHA256SUMS.txt"

    manifest.write_text(
        f"{digest(CONTENT)}  {RESOURCE}\n",
        encoding="utf-8",
    )

    return directory


def test_sha256(archive):
    assert sha256_file(
        archive / RESOURCE
    ) == digest(CONTENT)


def test_manifest(archive):
    assert dict(load_manifest(archive)) == {
        RESOURCE: digest(CONTENT)
    }


def test_manifest_immutable(archive):
    manifest = load_manifest(archive)

    with pytest.raises(TypeError):
        manifest[RESOURCE] = "invalid"


def test_valid_archive(archive):
    result = verify_archive(
        archive.parent, EXPERIMENT
    )

    assert result.expected_files == 1
    assert result.verified_files == 1
    assert result.checksums_valid is True
    assert result.coverage_complete is True


def test_corrupted_archive(archive):
    (archive / RESOURCE).write_bytes(b"corrupted")

    result = verify_archive(
        archive.parent, EXPERIMENT
    )

    assert result.verified_files == 0
    assert result.mismatched_files == [RESOURCE]
    assert result.checksums_valid is False
    assert result.coverage_complete is True


def test_missing_resource(archive):
    (archive / RESOURCE).unlink()

    result = verify_archive(
        archive.parent, EXPERIMENT
    )

    assert result.missing_files == [RESOURCE]
    assert result.checksums_valid is False
    assert result.coverage_complete is False


def test_uncovered_resource(archive):
    (archive / "extra.txt").write_text("extra")

    result = verify_archive(
        archive.parent, EXPERIMENT
    )

    assert result.uncovered_files == ["extra.txt"]
    assert result.checksums_valid is True
    assert result.coverage_complete is False


def test_missing_archive(tmp_path):
    with pytest.raises(ArchiveIntegrityError):
        verify_archive(tmp_path, EXPERIMENT)


def test_missing_manifest(archive):
    (archive / "SHA256SUMS.txt").unlink()

    with pytest.raises(ArchiveIntegrityError):
        verify_archive(
            archive.parent, EXPERIMENT
        )


@pytest.mark.parametrize(
    "relative",
    [
        "../secret.txt",
        "../../secret.txt",
        "/etc/passwd",
        "C:/Windows/system.ini",
        "C:secret.txt",
        "evaluation\\metrics.csv",
        "evaluation/../secret.txt",
        "evaluation/./metrics.csv",
        "evaluation//metrics.csv",
        "evaluation/metrics.csv:stream",
        "evaluation/CON",
        "evaluation/metrics.csv.",
        "evaluation/metrics.csv ",
        "",
    ],
)
def test_unsafe_paths(archive, relative):
    with pytest.raises(ArchiveIntegrityError):
        safe_path(archive, relative)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "invalid",
        "z" * 64 + "  metrics.csv\n",
        "a" * 64 + "  ../secret.txt\n",
        "a" * 64 + "  SHA256SUMS.txt\n",
        ("a" * 64 + "  metrics.csv\n") * 2,
        (
            "a" * 64 + "  metrics.csv\n"
            + "b" * 64 + "  METRICS.csv\n"
        ),
    ],
)
def test_invalid_manifest(archive, content):
    (archive / "SHA256SUMS.txt").write_text(
        content, encoding="utf-8"
    )

    with pytest.raises(ArchiveIntegrityError):
        load_manifest(archive)


def test_verified_resource(archive):
    data, sha256 = read_verified_resource(
        archive.parent, EXPERIMENT, RESOURCE
    )

    assert data == CONTENT
    assert sha256 == digest(CONTENT)


def test_corrupted_resource_rejected(archive):
    (archive / RESOURCE).write_bytes(b"corrupted")

    with pytest.raises(ArchiveIntegrityError):
        read_verified_resource(
            archive.parent, EXPERIMENT, RESOURCE
        )


def test_unregistered_resource_rejected(archive):
    with pytest.raises(KeyError):
        read_verified_resource(
            archive.parent,
            EXPERIMENT,
            "SHA256SUMS.txt",
        )


def test_uncovered_registered_resource(archive):
    relative = "evaluation/predictive_metrics.csv"

    (archive / relative).write_bytes(CONTENT)

    with pytest.raises(ArchiveIntegrityError):
        read_verified_resource(
            archive.parent, EXPERIMENT, relative
        )


def test_bounded_read(archive):
    with pytest.raises(ArchiveIntegrityError):
        read_bounded(archive / RESOURCE, 1)


def test_symbolic_link_rejected(archive, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(CONTENT)

    link = archive / "link.txt"

    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip(
            "Symbolic links unavailable on this system"
        )

    with pytest.raises(ArchiveIntegrityError):
        safe_path(archive, "link.txt")


@pytest.mark.parametrize(
    "experiment",
    list_experiments(),
    ids=lambda experiment: experiment.experiment_id,
)
def test_real_archive_integrity(experiment):
    result = verify_archive(ROOT, experiment)

    expected = {
        "EXP003-ROBUSTNESS": 13,
        "EXP004": 27,
        "EXP005": 41,
        "EXP006": 36,
        "EXP007": 39,
    }

    assert result.checksums_valid is True
    assert result.verified_files == expected[
        experiment.experiment_id
    ]

    assert result.missing_files == []
    assert result.mismatched_files == []

    if experiment.experiment_id == "EXP003-ROBUSTNESS":
        assert result.uncovered_files == [
            ".gitattributes"
        ]
        assert result.coverage_complete is False
    else:
        assert result.uncovered_files == []
        assert result.coverage_complete is True


@pytest.mark.parametrize(
    "experiment",
    list_experiments(),
    ids=lambda experiment: experiment.experiment_id,
)
def test_all_registered_resources(experiment):
    resources = (
        experiment.datasets
        + experiment.charts
        + experiment.metadata
    )

    for relative in resources:
        data, sha256 = read_verified_resource(
            ROOT, experiment, relative
        )

        assert data
        assert digest(data) == sha256



def test_simulated_symbolic_link(tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace
    from atr_quant_ml.api.integrity import reject_link

    monkeypatch.setattr(
        Path,
        "lstat",
        lambda self: SimpleNamespace(
            st_mode=stat.S_IFLNK,
            st_file_attributes=0,
        ),
    )

    with pytest.raises(ArchiveIntegrityError):
        reject_link(tmp_path / "simulated_link")


def test_simulated_windows_reparse_point(
    tmp_path, monkeypatch
):
    import stat
    from types import SimpleNamespace
    from atr_quant_ml.api.integrity import reject_link

    monkeypatch.setattr(
        Path,
        "lstat",
        lambda self: SimpleNamespace(
            st_mode=stat.S_IFDIR,
            st_file_attributes=0x400,
        ),
    )

    with pytest.raises(ArchiveIntegrityError):
        reject_link(tmp_path / "simulated_junction")


@pytest.mark.parametrize(
    "name",
    [
        "CON",
        "NUL",
        "AUX",
        "PRN",
        "COM1",
        "LPT1",
        "CON.csv",
        "NUL.json",
    ],
)
def test_reserved_windows_names(name):
    from atr_quant_ml.api.integrity import (
        is_windows_reserved,
    )

    assert is_windows_reserved(name)


@pytest.mark.parametrize(
    "name",
    [
        "metrics.csv",
        "metadata.json",
        ".gitattributes",
        "SHA256SUMS.txt",
    ],
)
def test_valid_windows_names(name):
    from atr_quant_ml.api.integrity import (
        is_windows_reserved,
    )

    assert not is_windows_reserved(name)


def test_archive_walk_error(archive, monkeypatch):
    def failing_walk(self, **kwargs):
        kwargs["on_error"](
            PermissionError("Simulated access failure")
        )

    monkeypatch.setattr(Path, "walk", failing_walk)

    with pytest.raises(ArchiveIntegrityError):
        verify_archive(archive.parent, EXPERIMENT)

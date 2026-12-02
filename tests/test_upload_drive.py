"""Unit tests for Google Drive dataset archiving and upload configuration."""

from __future__ import annotations

from pathlib import Path
import zipfile

from src.data.upload_drive import (
    DriveUploadConfig,
    _archive_dataset,
    extract_folder_id,
    upload_dataset_to_drive,
)


def test_extract_folder_id_supports_bare_id_and_url() -> None:
    """extract_folder_id handles both bare folder IDs and full Drive share URLs."""
    expected = "1gso-9y8-nRkdv9V3-u7M25yOJG_je6id"
    assert extract_folder_id(expected) == expected
    assert (
        extract_folder_id(
            f"https://drive.google.com/drive/folders/{expected}?usp=sharing"
        )
        == expected
    )


def test_archive_dataset_preserves_structure_and_skips_gitkeep(tmp_path: Path) -> None:
    """_archive_dataset creates zip with relative paths and excludes .gitkeep."""
    ds_dir = tmp_path / "dataset" / "raw" / "vggface2"
    (ds_dir / "train" / "n000001").mkdir(parents=True)
    (ds_dir / ".gitkeep").write_text("", encoding="utf-8")
    (ds_dir / "train" / "n000001" / "0001.jpg").write_bytes(b"img-1")
    (ds_dir / "train" / "n000001" / "0002.jpg").write_bytes(b"img-2")

    zip_path = tmp_path / "tmp" / "vggface2.zip"
    out_zip, count = _archive_dataset(ds_dir, zip_path)

    assert out_zip == zip_path
    assert count == 2
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert sorted(zf.namelist()) == [
            "train/n000001/0001.jpg",
            "train/n000001/0002.jpg",
        ]


def test_upload_dataset_to_drive_dry_run(tmp_path: Path) -> None:
    """Dry-run detects populated datasets and skips empty ones without auth."""
    raw_dir = tmp_path / "dataset" / "raw"
    (raw_dir / "vggface2" / "train").mkdir(parents=True)
    (raw_dir / "vggface2" / "train" / "img1.jpg").write_bytes(b"img")
    (raw_dir / "lfw").mkdir(parents=True)
    (raw_dir / "lfw" / ".gitkeep").write_text("", encoding="utf-8")

    config = DriveUploadConfig(
        folder_id="1gso-9y8-nRkdv9V3-u7M25yOJG_je6id",
        credentials_file=tmp_path / "creds.json",
        token_file=tmp_path / "token.json",
        raw_dir=raw_dir,
        tmp_dir=tmp_path / "tmp",
    )

    result = upload_dataset_to_drive(config, dataset_name="all", dry_run=True)

    assert result == {"vggface2": "dry-run"}

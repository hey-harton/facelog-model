"""Unit tests for Cloudflare R2 per-folder upload and manifest generation."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

import src.data.upload_r2 as r2_mod
from src.data.upload_r2 import (
    R2UploadConfig,
    _build_index_html,
    _build_manifest_csv,
    _build_r2_key,
    delete_r2_prefix,
    upload_dataset_to_r2,
)


def test_build_r2_key_with_and_without_prefix() -> None:
    """_build_r2_key builds clean POSIX paths with, without prefix, and flat root."""
    rel = Path("train/n000002/0001_01.jpg")
    assert _build_r2_key("raw", "vggface2", rel) == "raw/vggface2/train/n000002/0001_01.jpg"
    assert _build_r2_key("", "vggface2", rel) == "vggface2/train/n000002/0001_01.jpg"
    assert (
        _build_r2_key("raw", "vggface2", Path("n000002/0001_01.jpg"), flat_root=True)
        == "n000002/0001_01.jpg"
    )


def test_build_manifest_csv_parses_columns_and_skips_gitkeep(tmp_path: Path) -> None:
    """_build_manifest_csv produces expected table columns and excludes .gitkeep."""
    ds_dir = tmp_path / "dataset" / "raw" / "vggface2"
    (ds_dir / "train" / "n000002").mkdir(parents=True)
    (ds_dir / ".gitkeep").write_text("", encoding="utf-8")
    (ds_dir / "train" / "n000002" / "0001_01.jpg").write_bytes(b"12345")

    csv_text = _build_manifest_csv("vggface2", ds_dir, prefix="raw")
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    assert len(rows) == 1
    assert rows[0]["dataset"] == "vggface2"
    assert rows[0]["split"] == "train"
    assert rows[0]["identity_id"] == "n000002"
    assert rows[0]["filename"] == "0001_01.jpg"
    assert rows[0]["relative_path"] == "train/n000002/0001_01.jpg"
    assert rows[0]["r2_key"] == "raw/vggface2/train/n000002/0001_01.jpg"
    assert rows[0]["size_bytes"] == "5"


def test_upload_dataset_to_r2_dry_run_and_mocked_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """upload_dataset_to_r2 handles dry-run, skips existing keys, and uploads manifest."""
    raw_dir = tmp_path / "dataset" / "raw"
    (raw_dir / "vggface2" / "train" / "n000002").mkdir(parents=True)
    (raw_dir / "vggface2" / "train" / "n000002" / "0001_01.jpg").write_bytes(b"a")
    (raw_dir / "vggface2" / "train" / "n000002" / "0002_01.jpg").write_bytes(b"bb")
    (raw_dir / "lfw").mkdir(parents=True)
    (raw_dir / "lfw" / ".gitkeep").write_text("", encoding="utf-8")

    config = R2UploadConfig(
        account_id="acc123",
        bucket_name="facelog-bucket",
        access_key_id="key123",
        secret_access_key="sec123",
        prefix="raw",
        raw_dir=raw_dir,
        max_workers=4,
    )

    dry_res = upload_dataset_to_r2(config, dataset_name="all", dry_run=True)
    assert dry_res == {"vggface2": {"uploaded": 0, "skipped": 0, "total": 2}}

    uploaded_keys: list[str] = []
    put_objects: list[str] = []

    class _FakeR2Client:
        def list_objects_v2(self, **_kwargs: object) -> dict[str, object]:
            return {
                "Contents": [{"Key": "raw/vggface2/train/n000002/0001_01.jpg"}],
                "IsTruncated": False,
            }

        def upload_file(
            self, _filename: str, _bucket: str, key: str, ExtraArgs=None
        ) -> None:
            uploaded_keys.append(key)

        def put_object(self, **kwargs: object) -> None:
            put_objects.append(str(kwargs["Key"]))

    monkeypatch.setattr(r2_mod, "_build_r2_client", lambda _cfg: _FakeR2Client())

    live_res = upload_dataset_to_r2(config, dataset_name="vggface2", dry_run=False)

    assert live_res == {"vggface2": {"uploaded": 1, "skipped": 1, "total": 2}}
    assert uploaded_keys == ["raw/vggface2/train/n000002/0002_01.jpg"]
    assert put_objects == ["raw/vggface2/manifest.csv", "raw/vggface2/index.html"]


def test_upload_dataset_to_r2_flat_root_and_delete_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flat_root uploads identity folders & manifest.csv directly to bucket root."""
    raw_dir = tmp_path / "dataset" / "raw"
    (raw_dir / "vggface2" / "train" / "n000002").mkdir(parents=True)
    (raw_dir / "vggface2" / "train" / "n000002" / "0001_01.jpg").write_bytes(b"img")

    config = R2UploadConfig(
        account_id="acc123",
        bucket_name="facelog-bucket",
        access_key_id="key123",
        secret_access_key="sec123",
        prefix="raw",
        raw_dir=raw_dir,
        max_workers=2,
    )

    uploaded_keys: list[str] = []
    manifest_bodies: dict[str, str] = {}
    deleted_batches: list[list[str]] = []

    class _FakeR2Client:
        def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
            if kwargs.get("Prefix") == "raw/":
                return {
                    "Contents": [{"Key": "raw/vggface2/train/n000002/0001_01.jpg"}],
                    "IsTruncated": False,
                }
            return {"Contents": [], "IsTruncated": False}

        def delete_objects(self, **kwargs: object) -> None:
            objs = kwargs["Delete"]["Objects"]
            deleted_batches.append([o["Key"] for o in objs])

        def upload_file(
            self, _filename: str, _bucket: str, key: str, ExtraArgs=None
        ) -> None:
            uploaded_keys.append(key)

        def put_object(self, **kwargs: object) -> None:
            manifest_bodies[str(kwargs["Key"])] = kwargs["Body"].decode("utf-8")

    monkeypatch.setattr(r2_mod, "_build_r2_client", lambda _cfg: _FakeR2Client())

    with pytest.raises(ValueError):
        delete_r2_prefix(config, "")

    deleted_count = delete_r2_prefix(config, "raw/")
    assert deleted_count == 1
    assert deleted_batches == [["raw/vggface2/train/n000002/0001_01.jpg"]]

    res = upload_dataset_to_r2(
        config,
        dataset_name="vggface2",
        flat_root=True,
        source_subdir="train",
    )
    assert res == {"vggface2": {"uploaded": 1, "skipped": 0, "total": 1}}
    assert uploaded_keys == ["n000002/0001_01.jpg"]
    assert "manifest.csv" in manifest_bodies
    rows = list(csv.DictReader(io.StringIO(manifest_bodies["manifest.csv"])))
    assert rows[0]["identity_id"] == "n000002"
    assert rows[0]["split"] == "train"
    assert rows[0]["r2_key"] == "n000002/0001_01.jpg"


def test_build_index_html_and_index_only_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_build_index_html renders GCS-style explorer and index_only uploads only index.html."""
    html_out = _build_index_html("facelog-bucket")
    assert "facelog-bucket" in html_out
    assert "Bucket details" in html_out
    assert "./manifest.csv" in html_out
    assert "<th>Name</th>" in html_out
    assert "<th>Storage class</th>" in html_out
    assert "Configuration" not in html_out
    assert "Permissions" not in html_out
    assert ">Cloudflare R2<" in html_out
    assert ">Public (r2.dev)<" in html_out
    assert "Download semua" in html_out

    uploaded_puts: list[tuple[str, str]] = []

    class _FakeR2Client:
        def put_object(self, **kwargs: object) -> None:
            uploaded_puts.append((str(kwargs["Key"]), str(kwargs["ContentType"])))

    monkeypatch.setattr(r2_mod, "_build_r2_client", lambda _cfg: _FakeR2Client())

    config = R2UploadConfig(
        account_id="acc123",
        bucket_name="facelog-bucket",
        access_key_id="key123",
        secret_access_key="sec123",
        prefix="raw",
        raw_dir=tmp_path,
    )
    res = upload_dataset_to_r2(
        config, dataset_name="vggface2", flat_root=True, index_only=True
    )

    assert res == {"index": {"uploaded": 1, "skipped": 0, "total": 1}}
    assert uploaded_puts == [("index.html", "text/html; charset=utf-8")]

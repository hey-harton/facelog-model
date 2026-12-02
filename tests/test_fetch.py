"""Unit tests for Kaggle data fetching and dataset/raw/<name>/ grouping."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

import src.data.fetch as fetch_mod
from src.data.fetch import DataFetchConfig, DatasetSpec, fetch_dataset, load_fetch_config


def test_load_fetch_config_groups_by_dataset_name() -> None:
    """Config loads all 3 datasets and maps each to dataset/raw/<name>."""
    config = load_fetch_config(Path("configs/data.yaml"))

    assert config.source_type == "kaggle"
    assert set(config.datasets.keys()) == {"vggface2", "pins", "lfw"}
    assert config.datasets["vggface2"].handle == "dimarodionov/vggface2"
    assert config.datasets["vggface2"].tree_root == "train"
    assert config.datasets["vggface2"].max_identities == 25
    assert config.datasets["vggface2"].images_per_identity == 20
    assert config.datasets["vggface2"].target_dir == Path("dataset/raw/vggface2")
    assert config.datasets["pins"].handle == "hereisburak/pins-face-recognition"
    assert config.datasets["pins"].target_dir == Path("dataset/raw/pins")
    assert config.datasets["lfw"].handle == "jessicali9530/lfw-dataset"
    assert config.datasets["lfw"].target_dir == Path("dataset/raw/lfw")


def test_fetch_dataset_dry_run_creates_target_without_download(tmp_path: Path) -> None:
    """Dry-run creates target directory without calling kagglehub."""
    raw_dir = tmp_path / "dataset" / "raw"
    config = DataFetchConfig(
        source_type="kaggle",
        raw_dir=raw_dir,
        datasets={
            "lfw": DatasetSpec(
                name="lfw",
                handle="jessicali9530/lfw-dataset",
                role="threshold_calibration_1v1",
                target_dir=raw_dir / "lfw",
            )
        },
    )

    result = fetch_dataset(config, dataset_name="lfw", dry_run=True)

    assert result == {"lfw": raw_dir / "lfw"}
    assert (raw_dir / "lfw").is_dir()


def test_fetch_dataset_preserves_internal_structure_and_respects_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downloaded files preserve original subdirectories and respect force flag."""
    fake_cache = tmp_path / "kaggle_cache"
    (fake_cache / "lfw-deepfunneled" / "Person_A").mkdir(parents=True)
    sample_img = fake_cache / "lfw-deepfunneled" / "Person_A" / "Person_A_0001.jpg"
    sample_img.write_bytes(b"img-v1")
    pairs_csv = fake_cache / "matchpairsDevTest.csv"
    pairs_csv.write_text("name,imagenum1,imagenum2\nPerson_A,1,2\n", encoding="utf-8")

    fake_module = types.SimpleNamespace(dataset_download=lambda _handle: str(fake_cache))
    monkeypatch.setitem(sys.modules, "kagglehub", fake_module)

    raw_dir = tmp_path / "dataset" / "raw"
    target_dir = raw_dir / "lfw"
    target_dir.mkdir(parents=True)
    (target_dir / ".gitkeep").write_text("", encoding="utf-8")

    config = DataFetchConfig(
        source_type="kaggle",
        raw_dir=raw_dir,
        datasets={
            "lfw": DatasetSpec(
                name="lfw",
                handle="jessicali9530/lfw-dataset",
                role="threshold_calibration_1v1",
                target_dir=target_dir,
            )
        },
    )

    fetch_dataset(config, dataset_name="lfw", dry_run=False, force=False)
    copied_img = target_dir / "lfw-deepfunneled" / "Person_A" / "Person_A_0001.jpg"
    assert copied_img.read_bytes() == b"img-v1"
    assert (target_dir / "matchpairsDevTest.csv").exists()

    # Modify source and verify force=False skips re-copy
    sample_img.write_bytes(b"img-v2")
    fetch_dataset(config, dataset_name="lfw", dry_run=False, force=False)
    assert copied_img.read_bytes() == b"img-v1"

    # Verify force=True updates files while keeping .gitkeep
    fetch_dataset(config, dataset_name="lfw", dry_run=False, force=True)
    assert copied_img.read_bytes() == b"img-v2"
    assert (target_dir / ".gitkeep").exists()


def test_fetch_dataset_bounded_max_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bounded max_images downloads only up to limit preserving subdirectory layout."""
    fake_cache = tmp_path / "kaggle_subset_cache"
    sample_rel_paths = [
        "train/n000001/0001_01.jpg",
        "train/n000001/0002_01.jpg",
        "train/n000002/0001_01.jpg",
        "train/n000002/0002_01.jpg",
        "train/n000003/0001_01.jpg",
    ]
    for rel in sample_rel_paths:
        file_path = fake_cache / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"face-bytes")

    monkeypatch.setattr(
        fetch_mod,
        "_list_kaggle_image_paths",
        lambda _handle, max_images, allowed_extensions: sample_rel_paths[:max_images],
    )
    fake_module = types.SimpleNamespace(
        dataset_download=lambda _handle, path=None: str(fake_cache / path)
    )
    monkeypatch.setitem(sys.modules, "kagglehub", fake_module)

    raw_dir = tmp_path / "dataset" / "raw"
    target_dir = raw_dir / "vggface2"
    config = DataFetchConfig(
        source_type="kaggle",
        raw_dir=raw_dir,
        datasets={
            "vggface2": DatasetSpec(
                name="vggface2",
                handle="dimarodionov/vggface2",
                role="training_finetuning",
                target_dir=target_dir,
                max_images=500,
            )
        },
    )

    fetch_dataset(config, dataset_name="vggface2", dry_run=False, max_images=3)

    downloaded_files = sorted(
        p.relative_to(target_dir).as_posix() for p in target_dir.rglob("*.jpg")
    )
    assert downloaded_files == sample_rel_paths[:3]


def test_list_kaggle_image_paths_uses_real_request_and_paginates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_list_kaggle_image_paths builds ApiListDatasetFilesRequest without kwargs."""
    captured_requests: list[object] = []

    class _FakeDatasetApi:
        def list_dataset_files(self, req: object) -> object:
            captured_requests.append(req)
            if getattr(req, "page_token", "") == "":
                return types.SimpleNamespace(
                    error_message="",
                    dataset_files=[
                        types.SimpleNamespace(name="meta.csv"),
                        types.SimpleNamespace(name="train/a/1.jpg"),
                        types.SimpleNamespace(name="train/a/2.png"),
                    ],
                    next_page_token="p2",
                )
            return types.SimpleNamespace(
                error_message="",
                dataset_files=[
                    types.SimpleNamespace(name="train/b/3.jpeg"),
                    types.SimpleNamespace(name="train/b/4.jpg"),
                ],
                next_page_token="",
            )

    class _FakeClient:
        def __init__(self) -> None:
            self.datasets = types.SimpleNamespace(dataset_api_client=_FakeDatasetApi())

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    import kagglehub.clients as kh_clients

    monkeypatch.setattr(kh_clients, "build_kaggle_client", lambda: _FakeClient())

    paths = fetch_mod._list_kaggle_image_paths(
        "dimarodionov/vggface2",
        max_images=3,
        allowed_extensions=(".jpg", ".jpeg", ".png"),
    )

    assert paths == ["train/a/1.jpg", "train/a/2.png", "train/b/3.jpeg"]
    assert len(captured_requests) == 2
    assert captured_requests[0].owner_slug == "dimarodionov"
    assert captured_requests[0].dataset_slug == "vggface2"
    assert captured_requests[1].page_token == "p2"


def test_list_kaggle_identity_paths_tree_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_list_kaggle_identity_paths samples up to max_identities folders and caps per-ID files."""

    class _FakeTreeDatasetApi:
        def list_tree_dataset_files(self, req: object) -> object:
            if req.path == "train":
                return types.SimpleNamespace(
                    directories=[
                        types.SimpleNamespace(name="n000002"),
                        types.SimpleNamespace(name="n000003"),
                        types.SimpleNamespace(name="n000004"),
                    ],
                    files=[],
                    next_page_token="",
                )
            return types.SimpleNamespace(
                directories=[],
                files=[
                    types.SimpleNamespace(name="0001_01.jpg"),
                    types.SimpleNamespace(name="0002_01.jpg"),
                    types.SimpleNamespace(name="0003_01.jpg"),
                ],
                next_page_token="",
            )

    class _FakeClient:
        def __init__(self) -> None:
            self.datasets = types.SimpleNamespace(
                dataset_api_client=_FakeTreeDatasetApi()
            )

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    import kagglehub.clients as kh_clients

    monkeypatch.setattr(kh_clients, "build_kaggle_client", lambda: _FakeClient())

    paths = fetch_mod._list_kaggle_identity_paths(
        "dimarodionov/vggface2",
        tree_root="train",
        max_identities=2,
        images_per_identity=2,
        allowed_extensions=(".jpg", ".jpeg", ".png"),
    )

    assert paths == [
        "train/n000002/0001_01.jpg",
        "train/n000002/0002_01.jpg",
        "train/n000003/0001_01.jpg",
        "train/n000003/0002_01.jpg",
    ]

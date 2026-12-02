"""Kaggle dataset fetching utilities for populating dataset/raw/<dataset_name>/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil


@dataclass(frozen=True)
class DatasetSpec:
    """Specification for a single named dataset."""

    name: str
    handle: str
    role: str
    target_dir: Path
    max_images: int | None = None
    tree_root: str = ""
    max_identities: int | None = None
    images_per_identity: int | None = None


@dataclass(frozen=True)
class DataFetchConfig:
    """Configuration for pulling raw face datasets."""

    source_type: str
    raw_dir: Path
    datasets: dict[str, DatasetSpec]
    timeout_seconds: int = 60
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")


def _parse_optional_positive_int(
    value: object, field_name: str, dataset_name: str, config_path: Path
) -> int | None:
    if value is None:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(
            f"Dataset '{dataset_name}' has invalid {field_name}={parsed} in {config_path}"
        )
    return parsed


def load_fetch_config(config_path: Path) -> DataFetchConfig:
    """Load data fetch configuration from YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load configs/data.yaml. "
            "Install dependencies with: pip install -r requirements-dev.txt"
        ) from exc

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    paths_cfg = raw_config.get("paths", {})
    source_cfg = raw_config.get("source", {})
    datasets_cfg = raw_config.get("datasets", {})
    preprocessing_cfg = raw_config.get("preprocessing", {})

    raw_dir = Path(paths_cfg.get("raw_dir", "dataset/raw"))
    source_type = str(source_cfg.get("type", "kaggle")).strip().lower()
    timeout_seconds = int(source_cfg.get("timeout_seconds", 60))

    raw_exts = preprocessing_cfg.get("allowed_extensions", [".jpg", ".jpeg", ".png"])
    allowed_extensions = tuple(str(ext).strip().lower() for ext in raw_exts)

    datasets: dict[str, DatasetSpec] = {}
    for name, item in datasets_cfg.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid dataset entry for '{name}' in {config_path}")
        ds_handle = str(item.get("handle", "")).strip()
        if not ds_handle:
            raise ValueError(f"Dataset '{name}' is missing 'handle' in {config_path}")
        subdir = str(item.get("subdir", name)).strip()
        role = str(item.get("role", "")).strip()
        tree_root = str(item.get("tree_root", "")).strip().strip("/")
        datasets[name] = DatasetSpec(
            name=name,
            handle=ds_handle,
            role=role,
            target_dir=raw_dir / subdir,
            max_images=_parse_optional_positive_int(
                item.get("max_images"), "max_images", name, config_path
            ),
            tree_root=tree_root,
            max_identities=_parse_optional_positive_int(
                item.get("max_identities"), "max_identities", name, config_path
            ),
            images_per_identity=_parse_optional_positive_int(
                item.get("images_per_identity"),
                "images_per_identity",
                name,
                config_path,
            ),
        )

    if not datasets:
        raise ValueError(f"No datasets configured under 'datasets' in {config_path}")

    return DataFetchConfig(
        source_type=source_type,
        raw_dir=raw_dir,
        datasets=datasets,
        timeout_seconds=timeout_seconds,
        allowed_extensions=allowed_extensions,
    )


def _has_dataset_files(target_dir: Path) -> bool:
    """Return True if target_dir already contains files/dirs other than .gitkeep."""
    if not target_dir.exists():
        return False
    return any(entry.name != ".gitkeep" for entry in target_dir.iterdir())


def _clean_target_dir(target_dir: Path) -> None:
    """Remove existing dataset contents in target_dir while preserving .gitkeep."""
    for entry in target_dir.iterdir():
        if entry.name == ".gitkeep":
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _copy_dataset_tree(src_dir: Path, dst_dir: Path) -> int:
    """Copy downloaded dataset files into dst_dir preserving internal structure."""
    if not src_dir.exists():
        raise FileNotFoundError(f"Downloaded dataset path not found: {src_dir}")

    copied = 0
    for item in src_dir.rglob("*"):
        if item.is_file():
            rel_path = item.relative_to(src_dir)
            dest_file = dst_dir / rel_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest_file)
            copied += 1
    return copied


def _join_kaggle_path(parent: str, child: str) -> str:
    """Join Kaggle dataset tree paths without duplicating parent prefix."""
    clean_parent = parent.strip("/")
    clean_child = child.strip("/")
    if not clean_parent:
        return clean_child
    if not clean_child:
        return clean_parent
    if clean_child == clean_parent or clean_child.startswith(f"{clean_parent}/"):
        return clean_child
    return f"{clean_parent}/{clean_child}"


def _list_kaggle_image_paths(
    handle: str,
    max_images: int,
    allowed_extensions: tuple[str, ...],
) -> list[str]:
    """List up to max_images image paths inside a Kaggle dataset without downloading."""
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest

    owner_slug, dataset_slug = handle.split("/", 1)
    selected: list[str] = []
    page_token = ""

    with build_kaggle_client() as client:
        while len(selected) < max_images:
            req = ApiListDatasetFilesRequest()
            req.owner_slug = owner_slug
            req.dataset_slug = dataset_slug
            req.page_size = 200
            if page_token:
                req.page_token = page_token
            resp = client.datasets.dataset_api_client.list_dataset_files(req)
            if resp.error_message:
                raise RuntimeError(
                    f"Kaggle API error listing '{handle}': {resp.error_message}"
                )
            files = resp.dataset_files or []
            if not files:
                break

            for entry in files:
                if entry is None or not entry.name:
                    continue
                if Path(entry.name).suffix.lower() in allowed_extensions:
                    selected.append(entry.name)
                    if len(selected) >= max_images:
                        break

            page_token = resp.next_page_token or ""
            if not page_token:
                break

    return selected[:max_images]


def _list_kaggle_identity_paths(
    handle: str,
    tree_root: str,
    max_identities: int,
    images_per_identity: int | None,
    allowed_extensions: tuple[str, ...],
) -> list[str]:
    """List image paths across up to max_identities folders under tree_root."""
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiListTreeDatasetFilesRequest,
    )

    owner_slug, dataset_slug = handle.split("/", 1)
    identity_dirs: list[str] = []
    page_token = ""

    with build_kaggle_client() as client:
        while len(identity_dirs) < max_identities:
            req = ApiListTreeDatasetFilesRequest()
            req.owner_slug = owner_slug
            req.dataset_slug = dataset_slug
            if tree_root:
                req.path = tree_root
            req.page_size = 200
            if page_token:
                req.page_token = page_token

            resp = client.datasets.dataset_api_client.list_tree_dataset_files(req)
            dirs = resp.directories or []
            if not dirs:
                break

            for entry in dirs:
                if entry is None or not entry.name:
                    continue
                identity_dirs.append(_join_kaggle_path(tree_root, entry.name))
                if len(identity_dirs) >= max_identities:
                    break

            page_token = resp.next_page_token or ""
            if not page_token:
                break

        selected: list[str] = []
        for id_dir in identity_dirs:
            per_id_paths: list[str] = []
            dir_page_token = ""
            while images_per_identity is None or len(per_id_paths) < images_per_identity:
                req = ApiListTreeDatasetFilesRequest()
                req.owner_slug = owner_slug
                req.dataset_slug = dataset_slug
                req.path = id_dir
                req.page_size = 200
                if dir_page_token:
                    req.page_token = dir_page_token

                resp = client.datasets.dataset_api_client.list_tree_dataset_files(req)
                files = resp.files or []
                if not files:
                    break

                for entry in files:
                    if entry is None or not entry.name:
                        continue
                    if Path(entry.name).suffix.lower() in allowed_extensions:
                        per_id_paths.append(_join_kaggle_path(id_dir, entry.name))
                        if (
                            images_per_identity is not None
                            and len(per_id_paths) >= images_per_identity
                        ):
                            break

                dir_page_token = resp.next_page_token or ""
                if not dir_page_token:
                    break

            selected.extend(per_id_paths)

    return selected


def _download_kaggle_file_paths(spec: DatasetSpec, image_paths: list[str]) -> int:
    """Download individual file paths from Kaggle into spec.target_dir."""
    import kagglehub

    if not image_paths:
        raise RuntimeError(f"No matching image files selected for '{spec.handle}'.")

    try:
        from tqdm import tqdm

        iterator = tqdm(image_paths, desc=f"Downloading {spec.name}", unit="img")
    except ImportError:
        iterator = image_paths

    copied = 0
    for rel_path in iterator:
        downloaded_file = Path(kagglehub.dataset_download(spec.handle, path=rel_path))
        dest_file = spec.target_dir / Path(rel_path)
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded_file, dest_file)
        copied += 1

    return copied


def _fetch_kaggle_subset(
    spec: DatasetSpec,
    max_images: int,
    allowed_extensions: tuple[str, ...],
) -> int:
    """Download up to max_images individual files from Kaggle into spec.target_dir."""
    image_paths = _list_kaggle_image_paths(
        spec.handle,
        max_images=max_images,
        allowed_extensions=allowed_extensions,
    )
    return _download_kaggle_file_paths(spec, image_paths)


def fetch_dataset(
    config: DataFetchConfig,
    dataset_name: str = "all",
    dry_run: bool = False,
    force: bool = False,
    max_images: int | None = None,
    max_identities: int | None = None,
    images_per_identity: int | None = None,
) -> dict[str, Path]:
    """Fetch selected Kaggle dataset(s) into dataset/raw/<dataset_name>/.

    Args:
        config: Parsed data fetch configuration.
        dataset_name: Either 'all' or a configured dataset key (vggface2, pins, lfw).
        dry_run: When True, validate configuration and ensure target directories
            exist without downloading.
        force: When True, re-copy and overwrite existing files in target_dir.
        max_images: Optional flat limit of images to download per dataset.
        max_identities: Optional limit of identity folders under tree_root.
        images_per_identity: Optional limit of images per identity folder (pass 0
            to download all images in each selected identity folder).

    Returns:
        Mapping of selected dataset names to their target raw directories.
    """
    if not config.source_type:
        raise ValueError("source.type in data config must not be empty.")
    if config.timeout_seconds <= 0:
        raise ValueError("source.timeout_seconds must be greater than 0.")
    if max_images is not None and max_images <= 0:
        raise ValueError("max_images must be greater than 0.")
    if max_identities is not None and max_identities <= 0:
        raise ValueError("max_identities must be greater than 0.")
    if images_per_identity is not None and images_per_identity < 0:
        raise ValueError("images_per_identity must be >= 0.")

    if dataset_name == "all":
        selected = list(config.datasets.keys())
    elif dataset_name in config.datasets:
        selected = [dataset_name]
    else:
        available = ", ".join(config.datasets.keys())
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available datasets: {available}"
        )

    results: dict[str, Path] = {}
    for name in selected:
        spec = config.datasets[name]
        if max_images is not None and max_identities is None:
            effective_max_identities = None
            effective_images_per_id = None
            effective_max_images = max_images
        else:
            effective_max_identities = (
                max_identities if max_identities is not None else spec.max_identities
            )
            if images_per_identity == 0:
                effective_images_per_id = None
            elif images_per_identity is not None:
                effective_images_per_id = images_per_identity
            else:
                effective_images_per_id = spec.images_per_identity
            effective_max_images = spec.max_images

        spec.target_dir.mkdir(parents=True, exist_ok=True)
        results[name] = spec.target_dir

        if dry_run:
            print(
                f"[fetch_dataset] DRY-RUN dataset={name} "
                f"handle={spec.handle} target_dir={spec.target_dir} "
                f"max_identities={effective_max_identities} "
                f"images_per_identity={effective_images_per_id} "
                f"max_images={effective_max_images}"
            )
            continue

        if _has_dataset_files(spec.target_dir) and not force:
            print(
                f"[fetch_dataset] SKIP dataset={name} "
                f"(already populated at {spec.target_dir}; use --force to re-copy)"
            )
            continue

        if config.source_type != "kaggle":
            raise NotImplementedError(
                f"Data fetching for source_type='{config.source_type}' is not "
                "implemented yet."
            )

        try:
            import kagglehub
        except ImportError as exc:
            raise ImportError(
                "kagglehub is required for source.type='kaggle'. "
                "Install dependencies with: pip install -r requirements-dev.txt"
            ) from exc

        if force and _has_dataset_files(spec.target_dir):
            _clean_target_dir(spec.target_dir)

        if effective_max_identities is not None:
            print(
                f"[fetch_dataset] Downloading identity-sampled dataset={name} "
                f"handle={spec.handle} max_identities={effective_max_identities} "
                f"images_per_identity={effective_images_per_id or 'all'} ..."
            )
            image_paths = _list_kaggle_identity_paths(
                spec.handle,
                tree_root=spec.tree_root,
                max_identities=effective_max_identities,
                images_per_identity=effective_images_per_id,
                allowed_extensions=config.allowed_extensions,
            )
            copied = _download_kaggle_file_paths(spec, image_paths)
        elif effective_max_images is not None:
            print(
                f"[fetch_dataset] Downloading subset dataset={name} "
                f"handle={spec.handle} max_images={effective_max_images} ..."
            )
            copied = _fetch_kaggle_subset(
                spec,
                max_images=effective_max_images,
                allowed_extensions=config.allowed_extensions,
            )
        else:
            print(
                f"[fetch_dataset] Downloading dataset={name} handle={spec.handle} ..."
            )
            downloaded_path = Path(kagglehub.dataset_download(spec.handle))
            copied = _copy_dataset_tree(downloaded_path, spec.target_dir)

        print(
            f"[fetch_dataset] OK dataset={name} files={copied} "
            f"target_dir={spec.target_dir}"
        )

    return results

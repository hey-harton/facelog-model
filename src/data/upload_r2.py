"""Upload raw dataset folders (dataset/raw/<name>/) to Cloudflare R2."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import io
import mimetypes
import os
from pathlib import Path


@dataclass(frozen=True)
class R2UploadConfig:
    """Configuration for uploading raw dataset folders to Cloudflare R2."""

    account_id: str
    bucket_name: str
    access_key_id: str
    secret_access_key: str
    prefix: str = "raw"
    raw_dir: Path = Path("dataset/raw")
    max_workers: int = 16


def load_r2_config(
    prefix: str | None = None,
    raw_dir: Path = Path("dataset/raw"),
    max_workers: int = 16,
) -> R2UploadConfig:
    """Load Cloudflare R2 configuration from environment variables."""
    required_keys = (
        "R2_ACCOUNT_ID",
        "R2_BUCKET_NAME",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
    )
    missing = [key for key in required_keys if not os.environ.get(key, "").strip()]
    if missing:
        raise ValueError(
            f"Missing required R2 environment variables: {', '.join(missing)}"
        )

    if max_workers <= 0:
        raise ValueError("max_workers must be greater than 0.")

    resolved_prefix = (
        prefix if prefix is not None else os.environ.get("R2_PREFIX", "raw")
    ).strip().strip("/")

    return R2UploadConfig(
        account_id=os.environ["R2_ACCOUNT_ID"].strip(),
        bucket_name=os.environ["R2_BUCKET_NAME"].strip(),
        access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
        secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
        prefix=resolved_prefix,
        raw_dir=raw_dir,
        max_workers=max_workers,
    )


def _list_dataset_files(dataset_dir: Path) -> list[Path]:
    """Return sorted data files inside dataset_dir, excluding .gitkeep."""
    if not dataset_dir.is_dir():
        return []
    return sorted(
        path
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    )


def _build_r2_key(
    prefix: str,
    dataset_name: str,
    rel_path: Path,
    flat_root: bool = False,
) -> str:
    """Build a POSIX object key for Cloudflare R2."""
    rel_posix = rel_path.as_posix().lstrip("/")
    if flat_root:
        return rel_posix
    clean_prefix = prefix.strip("/")
    if clean_prefix:
        return f"{clean_prefix}/{dataset_name}/{rel_posix}"
    return f"{dataset_name}/{rel_posix}"


def _build_manifest_csv(
    dataset_name: str,
    scan_dir: Path,
    prefix: str,
    flat_root: bool = False,
    source_subdir: str = "",
) -> str:
    """Build a CSV table summarizing all files for a dataset."""
    files = _list_dataset_files(scan_dir)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "dataset",
            "split",
            "identity_id",
            "filename",
            "relative_path",
            "r2_key",
            "size_bytes",
        ]
    )

    clean_subdir = source_subdir.strip().strip("/")
    for file_path in files:
        rel_path = file_path.relative_to(scan_dir)
        parts = rel_path.parts
        if flat_root:
            split = clean_subdir
            identity_id = parts[0] if len(parts) > 1 else ""
        else:
            split = parts[0] if len(parts) > 1 else clean_subdir
            identity_id = parts[1] if len(parts) > 2 else ""

        r2_key = _build_r2_key(prefix, dataset_name, rel_path, flat_root=flat_root)
        writer.writerow(
            [
                dataset_name,
                split,
                identity_id,
                file_path.name,
                rel_path.as_posix(),
                r2_key,
                file_path.stat().st_size,
            ]
        )

    return buffer.getvalue()


def _build_r2_client(config: R2UploadConfig):
    """Create a boto3 S3 client configured for Cloudflare R2."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise ImportError(
            "boto3 is required for Cloudflare R2 uploads. "
            "Install dependencies with: pip install -r requirements-dev.txt"
        ) from exc

    endpoint_url = f"https://{config.account_id}.r2.cloudflarestorage.com"
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=config.access_key_id,
        aws_secret_access_key=config.secret_access_key,
        region_name="auto",
        config=Config(max_pool_connections=max(config.max_workers, 16)),
    )


def _list_existing_r2_keys(client, bucket_name: str, key_prefix: str) -> set[str]:
    """List existing object keys in R2 under key_prefix."""
    existing: set[str] = set()
    continuation_token: str | None = None

    while True:
        kwargs: dict[str, object] = {"Bucket": bucket_name, "Prefix": key_prefix}
        if continuation_token:
            kwargs["ContinuationToken"] = continuation_token
        resp = client.list_objects_v2(**kwargs)
        for item in resp.get("Contents", []):
            key = item.get("Key")
            if key:
                existing.add(key)
        if not resp.get("IsTruncated"):
            break
        continuation_token = resp.get("NextContinuationToken")

    return existing


def delete_r2_prefix(
    config: R2UploadConfig, key_prefix: str, dry_run: bool = False
) -> int:
    """Delete all objects under a non-empty R2 key prefix (e.g. 'raw/')."""
    cleaned_prefix = key_prefix.strip().lstrip("/")
    if not cleaned_prefix:
        raise ValueError(
            "key_prefix must not be empty to prevent deleting the entire bucket."
        )

    client = _build_r2_client(config)
    keys = sorted(_list_existing_r2_keys(client, config.bucket_name, cleaned_prefix))
    if not keys:
        print(f"[upload_r2] No objects found under prefix='{cleaned_prefix}'")
        return 0

    if dry_run:
        print(
            f"[upload_r2] DRY-RUN delete prefix='{cleaned_prefix}' "
            f"objects={len(keys)} bucket={config.bucket_name}"
        )
        return len(keys)

    deleted = 0
    for idx in range(0, len(keys), 1000):
        batch = [{"Key": key} for key in keys[idx : idx + 1000]]
        client.delete_objects(Bucket=config.bucket_name, Delete={"Objects": batch})
        deleted += len(batch)

    print(
        f"[upload_r2] Deleted {deleted} objects under prefix='{cleaned_prefix}' "
        f"from bucket={config.bucket_name}"
    )
    return deleted


def _select_dataset_dirs(raw_dir: Path, dataset_name: str) -> list[Path]:
    """Select target dataset subdirectories under raw_dir."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    if dataset_name == "all":
        return sorted(path for path in raw_dir.iterdir() if path.is_dir())
    return [raw_dir / dataset_name]


def upload_dataset_to_r2(
    config: R2UploadConfig,
    dataset_name: str = "all",
    dry_run: bool = False,
    force: bool = False,
    upload_manifest: bool = True,
    flat_root: bool = False,
    source_subdir: str = "",
) -> dict[str, dict[str, int]]:
    """Upload populated dataset(s) folder-by-folder to Cloudflare R2.

    Args:
        config: Cloudflare R2 upload configuration.
        dataset_name: Either 'all' or a specific dataset directory name.
        dry_run: When True, print planned upload summary without calling R2.
        force: When True, upload all files even if keys already exist in R2.
        upload_manifest: When True, also upload manifest.csv.
        flat_root: When True, upload folders & manifest.csv directly at bucket root.
        source_subdir: Optional subdirectory inside dataset/raw/<name>/ (e.g. 'train').

    Returns:
        Per-dataset counts: {"uploaded": int, "skipped": int, "total": int}.
    """
    selected_dirs = _select_dataset_dirs(config.raw_dir, dataset_name)
    clean_subdir = source_subdir.strip().strip("/")
    populated: list[tuple[str, Path, list[Path]]] = []

    for ds_dir in selected_dirs:
        scan_dir = ds_dir / clean_subdir if clean_subdir else ds_dir
        files = _list_dataset_files(scan_dir)
        if not files:
            print(f"[upload_r2] SKIP dataset={ds_dir.name} (no files in {scan_dir})")
            continue
        populated.append((ds_dir.name, scan_dir, files))

    if not populated:
        print(f"[upload_r2] No populated datasets found in {config.raw_dir}.")
        return {}

    summary: dict[str, dict[str, int]] = {}
    if dry_run:
        for name, scan_dir, files in populated:
            sample_key = _build_r2_key(
                config.prefix,
                name,
                files[0].relative_to(scan_dir),
                flat_root=flat_root,
            )
            manifest_key = _build_r2_key(
                config.prefix, name, Path("manifest.csv"), flat_root=flat_root
            )
            print(
                f"[upload_r2] DRY-RUN dataset={name} files={len(files)} "
                f"bucket={config.bucket_name} sample_key={sample_key} "
                f"manifest_key={manifest_key if upload_manifest else 'disabled'}"
            )
            summary[name] = {"uploaded": 0, "skipped": 0, "total": len(files)}
        return summary

    client = _build_r2_client(config)

    for name, scan_dir, files in populated:
        if flat_root:
            dataset_prefix = ""
        elif config.prefix:
            dataset_prefix = f"{config.prefix}/{name}/"
        else:
            dataset_prefix = f"{name}/"

        existing_keys = (
            set()
            if force
            else _list_existing_r2_keys(client, config.bucket_name, dataset_prefix)
        )

        to_upload: list[tuple[Path, str]] = []
        skipped = 0
        for file_path in files:
            r2_key = _build_r2_key(
                config.prefix,
                name,
                file_path.relative_to(scan_dir),
                flat_root=flat_root,
            )
            if r2_key in existing_keys:
                skipped += 1
            else:
                to_upload.append((file_path, r2_key))

        print(
            f"[upload_r2] dataset={name} total={len(files)} "
            f"to_upload={len(to_upload)} skipped={skipped} workers={config.max_workers}"
        )

        uploaded = 0
        if to_upload:
            try:
                from tqdm import tqdm

                pbar = tqdm(total=len(to_upload), desc=f"Uploading {name}", unit="file")
            except ImportError:
                pbar = None

            def _upload_one(item: tuple[Path, str]) -> str:
                local_path, object_key = item
                content_type, _ = mimetypes.guess_type(local_path.name)
                extra_args = (
                    {"ContentType": content_type}
                    if content_type
                    else {"ContentType": "application/octet-stream"}
                )
                client.upload_file(
                    str(local_path),
                    config.bucket_name,
                    object_key,
                    ExtraArgs=extra_args,
                )
                return object_key

            with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
                futures = [executor.submit(_upload_one, item) for item in to_upload]
                for future in as_completed(futures):
                    future.result()
                    uploaded += 1
                    if pbar is not None:
                        pbar.update(1)

            if pbar is not None:
                pbar.close()

        if upload_manifest:
            manifest_key = _build_r2_key(
                config.prefix, name, Path("manifest.csv"), flat_root=flat_root
            )
            manifest_body = _build_manifest_csv(
                name,
                scan_dir,
                config.prefix,
                flat_root=flat_root,
                source_subdir=clean_subdir,
            )
            client.put_object(
                Bucket=config.bucket_name,
                Key=manifest_key,
                Body=manifest_body.encode("utf-8"),
                ContentType="text/csv; charset=utf-8",
            )
            print(f"[upload_r2] Uploaded manifest: {manifest_key}")

        print(
            f"[upload_r2] OK dataset={name} uploaded={uploaded} "
            f"skipped={skipped} total={len(files)}"
        )
        summary[name] = {
            "uploaded": uploaded,
            "skipped": skipped,
            "total": len(files),
        }

    return summary

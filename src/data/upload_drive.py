"""Upload raw dataset archives (dataset/raw/<name>/) to Google Drive."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import zipfile

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
_FOLDER_URL_RE = re.compile(r"/folders/([a-zA-Z0-9_-]+)")


@dataclass(frozen=True)
class DriveUploadConfig:
    """Configuration for uploading raw dataset archives to Google Drive."""

    folder_id: str
    credentials_file: Path
    token_file: Path
    raw_dir: Path = Path("dataset/raw")
    tmp_dir: Path = Path("tmp")


def extract_folder_id(raw_value: str) -> str:
    """Extract a Google Drive folder ID from a bare ID or full share URL."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("GDRIVE_FOLDER_ID is empty. Set it in .env or --folder-id.")

    match = _FOLDER_URL_RE.search(cleaned)
    if match:
        return match.group(1)
    return cleaned.split("?")[0].rstrip("/")


def load_drive_config(
    folder_id: str | None = None,
    raw_dir: Path = Path("dataset/raw"),
    tmp_dir: Path = Path("tmp"),
) -> DriveUploadConfig:
    """Load Google Drive upload configuration from environment variables."""
    raw_folder = folder_id or os.environ.get("GDRIVE_FOLDER_ID", "")
    resolved_folder_id = extract_folder_id(raw_folder)

    creds_value = os.environ.get("GDRIVE_CREDENTIALS_FILE", "credentials.json").strip()
    token_value = os.environ.get("GDRIVE_TOKEN_FILE", "token.json").strip()

    return DriveUploadConfig(
        folder_id=resolved_folder_id,
        credentials_file=Path(creds_value),
        token_file=Path(token_value),
        raw_dir=raw_dir,
        tmp_dir=tmp_dir,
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


def _archive_dataset(dataset_dir: Path, output_zip: Path) -> tuple[Path, int]:
    """Archive all files in dataset_dir into output_zip preserving relative paths."""
    files = _list_dataset_files(dataset_dir)
    if not files:
        raise ValueError(f"No dataset files found in {dataset_dir}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = file_path.relative_to(dataset_dir).as_posix()
            zf.write(file_path, arcname=arcname)

    return output_zip, len(files)


def _authenticate_drive(credentials_file: Path, token_file: Path):
    """Authenticate via OAuth2 Desktop flow and return Google Drive v3 service."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise ImportError(
            "Google Drive dependencies are required. "
            "Install them with: pip install -r requirements-dev.txt"
        ) from exc

    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), DRIVE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not credentials_file.exists():
                raise FileNotFoundError(
                    f"OAuth credentials file not found: {credentials_file}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(credentials_file), DRIVE_SCOPES
            )
            creds = flow.run_local_server(port=0)

        token_file.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


def _find_existing_file(service, filename: str, folder_id: str) -> str | None:
    """Return existing Drive file ID with matching name inside folder_id, if any."""
    escaped_name = filename.replace("'", "\\'")
    query = (
        f"name = '{escaped_name}' and '{folder_id}' in parents and trashed = false"
    )
    resp = (
        service.files()
        .list(q=query, spaces="drive", fields="files(id, name)", pageSize=1)
        .execute()
    )
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def _select_dataset_dirs(raw_dir: Path, dataset_name: str) -> list[Path]:
    """Select target dataset subdirectories under raw_dir."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    if dataset_name == "all":
        return sorted(path for path in raw_dir.iterdir() if path.is_dir())
    return [raw_dir / dataset_name]


def upload_dataset_to_drive(
    config: DriveUploadConfig,
    dataset_name: str = "all",
    dry_run: bool = False,
    keep_zip: bool = False,
) -> dict[str, str]:
    """Zip and upload populated dataset(s) from dataset/raw/<name>/ to Google Drive.

    Args:
        config: Google Drive upload configuration.
        dataset_name: Either 'all' or a specific dataset directory name.
        dry_run: When True, inspect datasets and print planned uploads without
            authenticating or creating archives.
        keep_zip: When True, keep the temporary local .zip archive after upload.

    Returns:
        Mapping of uploaded dataset names to their Google Drive file IDs (or
        'dry-run' in dry-run mode).
    """
    selected_dirs = _select_dataset_dirs(config.raw_dir, dataset_name)
    populated: list[tuple[str, Path, int]] = []

    for ds_dir in selected_dirs:
        files = _list_dataset_files(ds_dir)
        if not files:
            print(f"[upload_drive] SKIP dataset={ds_dir.name} (no files in {ds_dir})")
            continue
        populated.append((ds_dir.name, ds_dir, len(files)))

    if not populated:
        print(f"[upload_drive] No populated datasets found in {config.raw_dir}.")
        return {}

    results: dict[str, str] = {}
    if dry_run:
        for name, _ds_dir, file_count in populated:
            print(
                f"[upload_drive] DRY-RUN dataset={name} files={file_count} "
                f"archive={name}.zip folder_id={config.folder_id}"
            )
            results[name] = "dry-run"
        return results

    from googleapiclient.http import MediaFileUpload

    service = _authenticate_drive(config.credentials_file, config.token_file)

    for name, ds_dir, _file_count in populated:
        zip_path = config.tmp_dir / f"{name}.zip"
        _, archived_count = _archive_dataset(ds_dir, zip_path)
        archive_name = zip_path.name
        print(
            f"[upload_drive] Uploading dataset={name} files={archived_count} "
            f"archive={zip_path} ..."
        )

        media = MediaFileUpload(
            str(zip_path), mimetype="application/zip", resumable=True
        )
        try:
            existing_id = _find_existing_file(service, archive_name, config.folder_id)

            if existing_id:
                request = service.files().update(
                    fileId=existing_id, media_body=media, fields="id, name"
                )
            else:
                metadata = {"name": archive_name, "parents": [config.folder_id]}
                request = service.files().create(
                    body=metadata, media_body=media, fields="id, name"
                )

            response = None
            while response is None:
                status, response = request.next_chunk()
                if status:
                    print(
                        f"[upload_drive] {archive_name}: {int(status.progress() * 100)}%"
                    )

            file_id = response["id"]
            results[name] = file_id
            print(
                f"[upload_drive] OK dataset={name} file_id={file_id} "
                f"folder_id={config.folder_id}"
            )
        finally:
            stream = media.stream()
            if stream is not None and not stream.closed:
                stream.close()
            if not keep_zip and zip_path.exists():
                zip_path.unlink()

    return results

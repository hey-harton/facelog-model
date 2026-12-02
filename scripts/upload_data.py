"""CLI entrypoint to zip and upload dataset/raw/<name>/ to Google Drive."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.upload_drive import load_drive_config, upload_dataset_to_drive


def _load_env_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Google Drive upload."""
    parser = argparse.ArgumentParser(
        description="Archive and upload dataset/raw/<dataset_name>/ to Google Drive."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "vggface2", "pins", "lfw"],
        default="all",
        help="Dataset directory under dataset/raw/ to upload (default: all).",
    )
    parser.add_argument(
        "--folder-id",
        default=None,
        help="Optional Google Drive folder ID or share URL (overrides GDRIVE_FOLDER_ID).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect datasets and print planned uploads without authenticating.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep temporary .zip archive in tmp/ after upload.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the Google Drive upload CLI."""
    _load_env_if_available()
    args = parse_args()
    config = load_drive_config(folder_id=args.folder_id)
    upload_dataset_to_drive(
        config,
        dataset_name=args.dataset,
        dry_run=args.dry_run,
        keep_zip=args.keep_zip,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

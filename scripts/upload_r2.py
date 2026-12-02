"""CLI entrypoint to upload dataset/raw/<name>/ folders to Cloudflare R2."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.upload_r2 import delete_r2_prefix, load_r2_config, upload_dataset_to_r2


def _load_env_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Cloudflare R2 upload."""
    parser = argparse.ArgumentParser(
        description="Upload dataset/raw/<dataset_name>/ folders to Cloudflare R2."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "vggface2", "pins", "lfw"],
        default="all",
        help="Dataset directory under dataset/raw/ to upload (default: all).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional R2 key prefix (overrides R2_PREFIX in .env, default: raw).",
    )
    parser.add_argument(
        "--flat-root",
        action="store_true",
        help="Upload identity folders and manifest.csv directly to bucket root.",
    )
    parser.add_argument(
        "--source-subdir",
        default="",
        help="Optional subdirectory inside dataset/raw/<name>/ to upload (e.g. train).",
    )
    parser.add_argument(
        "--delete-prefix",
        default=None,
        help="Optional R2 prefix to delete before uploading (e.g. raw/).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel upload threads (default: 16).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect datasets and print planned R2 keys without uploading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upload files even if they already exist in R2.",
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Skip generating and uploading manifest.csv.",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Skip generating and uploading index.html explorer.",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Upload only index.html explorer without scanning/uploading data files.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the Cloudflare R2 upload CLI."""
    _load_env_if_available()
    args = parse_args()
    config = load_r2_config(prefix=args.prefix, max_workers=args.workers)
    if args.delete_prefix:
        delete_r2_prefix(config, args.delete_prefix, dry_run=args.dry_run)
    upload_dataset_to_r2(
        config,
        dataset_name=args.dataset,
        dry_run=args.dry_run,
        force=args.force,
        upload_manifest=not args.no_manifest,
        flat_root=args.flat_root,
        source_subdir=args.source_subdir,
        upload_index=not args.no_index,
        index_only=args.index_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Upload raw dataset folders (dataset/raw/<name>/) to Cloudflare R2."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import html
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


_INDEX_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bucket details - __BUCKET_NAME__</title>
  <style>
    :root {
      --bg: #ffffff;
      --surface-subtle: #f8f9fa;
      --border: #dadce0;
      --text: #202124;
      --muted: #5f6368;
      --blue: #1a73e8;
      --hover: #f1f3f4;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Roboto, "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      color: var(--text);
      background: var(--bg);
    }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 12px 24px;
      border-bottom: 1px solid var(--border);
    }
    .topbar-title {
      font-size: 18px;
      font-weight: 400;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .topbar-actions {
      display: flex;
      gap: 16px;
      align-items: center;
    }
    .btn-link {
      color: var(--blue);
      text-decoration: none;
      font-weight: 500;
      cursor: pointer;
      background: none;
      border: none;
      padding: 4px 8px;
      font-size: 13px;
      border-radius: 4px;
    }
    .btn-link:hover { background: #e8f0fe; }
    .bucket-header {
      padding: 16px 24px 12px;
    }
    .bucket-name {
      font-size: 20px;
      font-weight: 400;
      margin: 0 0 12px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .meta-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 28px;
      color: var(--muted);
    }
    .meta-item strong {
      display: block;
      font-size: 12px;
      font-weight: 500;
      color: var(--text);
      margin-bottom: 2px;
    }
    .tabs {
      display: flex;
      gap: 24px;
      padding: 0 24px;
      border-bottom: 1px solid var(--border);
      margin-top: 8px;
    }
    .tab {
      padding: 10px 4px;
      font-weight: 500;
      color: var(--muted);
      border-bottom: 2px solid transparent;
    }
    .tab.active {
      color: var(--blue);
      border-bottom-color: var(--blue);
    }
    .breadcrumbs {
      padding: 12px 24px 8px;
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
    }
    .crumb {
      color: var(--blue);
      cursor: pointer;
      text-decoration: none;
    }
    .crumb:hover { text-decoration: underline; }
    .crumb.current {
      color: var(--text);
      cursor: default;
      font-weight: 500;
      text-decoration: none;
    }
    .filter-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 24px;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      background: var(--bg);
      gap: 12px;
    }
    .filter-input-wrap {
      display: flex;
      align-items: center;
      gap: 8px;
      flex: 1;
    }
    .filter-input {
      border: none;
      outline: none;
      width: 100%;
      font-size: 13px;
      color: var(--text);
    }
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      text-align: left;
    }
    thead th {
      background: var(--surface-subtle);
      color: var(--muted);
      font-weight: 500;
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    tbody td {
      padding: 9px 16px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    tbody tr:hover { background: var(--hover); }
    .name-cell {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .obj-link {
      color: var(--blue);
      text-decoration: none;
      cursor: pointer;
    }
    .obj-link:hover { text-decoration: underline; }
    .icon-folder { color: #5f6368; font-size: 15px; }
    .icon-file { color: #5f6368; font-size: 14px; }
    .dl-btn {
      color: var(--muted);
      text-decoration: none;
      font-weight: 700;
      padding: 4px 8px;
      border-radius: 4px;
    }
    .dl-btn:hover { background: #e8f0fe; color: var(--blue); }
    .status-msg {
      padding: 24px;
      color: var(--muted);
    }
    .modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(32, 33, 36, 0.65);
      align-items: center;
      justify-content: center;
      z-index: 100;
      padding: 24px;
    }
    .modal.open { display: flex; }
    .modal-card {
      background: #fff;
      border-radius: 8px;
      max-width: 560px;
      width: 100%;
      padding: 16px 20px;
      box-shadow: 0 8px 28px rgba(0,0,0,0.25);
    }
    .modal-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
      font-weight: 500;
    }
    .modal-img {
      max-width: 100%;
      max-height: 60vh;
      display: block;
      margin: 0 auto 12px;
      border-radius: 4px;
      background: var(--surface-subtle);
    }
  </style>
  <script src="https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-title">Bucket details</div>
    <div class="topbar-actions">
      <button class="btn-link" type="button" onclick="loadManifest()">Refresh</button>
    </div>
  </header>

  <section class="bucket-header">
    <h1 class="bucket-name">__BUCKET_NAME__</h1>
    <div class="meta-grid">
      <div class="meta-item"><strong>Location</strong>Cloudflare R2</div>
      <div class="meta-item"><strong>Storage class</strong>Standard</div>
      <div class="meta-item"><strong>Public access</strong>Public (r2.dev)</div>
      <div class="meta-item"><strong>Objects</strong><span id="meta-objects">Loading...</span></div>
      <div class="meta-item"><strong>Total size</strong><span id="meta-size">-</span></div>
    </div>
  </section>

  <nav class="tabs">
    <div class="tab active">Objects</div>
  </nav>

  <div class="breadcrumbs" id="breadcrumbs"></div>

  <div class="filter-bar">
    <div class="filter-input-wrap">
      <span style="color: var(--muted);">Filter:</span>
      <input id="filter-input" class="filter-input" type="text" placeholder="Filter by name prefix" oninput="renderTable()" />
    </div>
    <button class="btn-link" type="button" onclick="clearFilter()">Clear</button>
    <button id="btn-download-all-bar" class="btn-link" type="button" onclick="downloadAll(true)">Download semua</button>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Name</th>
          <th>Size</th>
          <th>Type</th>
          <th>Split</th>
          <th>Storage class</th>
          <th>Download</th>
        </tr>
      </thead>
      <tbody id="table-body">
        <tr><td colspan="6" class="status-msg">Loading manifest.csv...</td></tr>
      </tbody>
    </table>
  </div>

  <div id="preview-modal" class="modal" onclick="if (event.target === this) closeModal()">
    <div class="modal-card">
      <div class="modal-head">
        <span id="modal-title">Preview</span>
        <button class="btn-link" type="button" onclick="closeModal()">Close</button>
      </div>
      <img id="modal-img" class="modal-img" alt="Preview" />
      <div style="text-align: right;">
        <a id="modal-dl" class="btn-link" href="#" download>Download file</a>
      </div>
    </div>
  </div>

  <script>
    const BUCKET_NAME = "__BUCKET_NAME__";
    let allRows = [];
    let currentPrefix = "";

    function formatBytes(bytes) {
      if (!bytes) return "0 B";
      const units = ["B", "KB", "MB", "GB"];
      const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
      return (bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1) + " " + units[i];
    }

    function guessMime(name) {
      const lower = name.toLowerCase();
      if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
      if (lower.endsWith(".png")) return "image/png";
      if (lower.endsWith(".csv")) return "text/csv";
      return "application/octet-stream";
    }

    function parseCsv(text) {
      const lines = text.trim().split(/\\r?\\n/);
      if (lines.length < 2) return [];
      const headers = lines[0].split(",");
      return lines.slice(1).map((line) => {
        const cols = line.split(",");
        const obj = {};
        headers.forEach((h, idx) => { obj[h.trim()] = (cols[idx] || "").trim(); });
        obj.size = parseInt(obj.size_bytes || "0", 10) || 0;
        return obj;
      });
    }

    function clearFilter() {
      document.getElementById("filter-input").value = "";
      renderTable();
    }

    function setPrefix(prefix) {
      currentPrefix = prefix;
      renderBreadcrumbs();
      renderTable();
    }

    function renderBreadcrumbs() {
      const el = document.getElementById("breadcrumbs");
      const parts = currentPrefix ? currentPrefix.split("/").filter(Boolean) : [];
      let html = '<span class="crumb" onclick="setPrefix(\\'\\')">Buckets</span> &rsaquo; ';
      html += '<span class="' + (parts.length ? 'crumb' : 'crumb current') + '" onclick="setPrefix(\\'\\')">' + BUCKET_NAME + '</span>';
      let acc = "";
      parts.forEach((part, idx) => {
        acc += (acc ? "/" : "") + part;
        const isLast = idx === parts.length - 1;
        html += ' &rsaquo; <span class="' + (isLast ? 'crumb current' : 'crumb') + '" onclick="setPrefix(\\'' + acc + '/\\')">' + part + '</span>';
      });
      el.innerHTML = html;
    }

    function openPreview(key, name) {
      const modal = document.getElementById("preview-modal");
      document.getElementById("modal-title").textContent = key;
      document.getElementById("modal-img").src = "./" + key;
      const dl = document.getElementById("modal-dl");
      dl.href = "./" + key;
      dl.download = name;
      modal.classList.add("open");
    }

    function closeModal() {
      document.getElementById("preview-modal").classList.remove("open");
    }

    function renderTable() {
      const filterText = document.getElementById("filter-input").value.trim().toLowerCase();
      const tbody = document.getElementById("table-body");
      const folders = new Map();
      const files = [];

      if (!currentPrefix) {
        files.push({ name: "manifest.csv", key: "manifest.csv", size: 0, type: "text/csv", split: "-" });
      }

      allRows.forEach((row) => {
        const key = row.r2_key;
        if (!key.startsWith(currentPrefix)) return;
        const rest = key.slice(currentPrefix.length);
        const slashIdx = rest.indexOf("/");
        if (slashIdx !== -1) {
          const folderName = rest.slice(0, slashIdx);
          const prev = folders.get(folderName) || { count: 0, size: 0, split: row.split || "-" };
          prev.count += 1;
          prev.size += row.size;
          folders.set(folderName, prev);
        } else if (rest) {
          files.push({
            name: rest,
            key: key,
            size: row.size,
            type: guessMime(rest),
            split: row.split || "-"
          });
        }
      });

      const rowsHtml = [];
      Array.from(folders.keys()).sort().forEach((folderName) => {
        if (filterText && !folderName.toLowerCase().includes(filterText)) return;
        const info = folders.get(folderName);
        const nextPrefix = currentPrefix + folderName + "/";
        rowsHtml.push(
          '<tr>' +
            '<td><div class="name-cell"><span class="icon-folder">&#128193;</span>' +
            '<a class="obj-link" href="javascript:void(0)" onclick="setPrefix(\\'' + nextPrefix + '\\')">' + folderName + '/</a></div></td>' +
            '<td>' + formatBytes(info.size) + ' (' + info.count + ' items)</td>' +
            '<td>Folder</td>' +
            '<td>' + info.split + '</td>' +
            '<td>Standard</td>' +
            '<td>-</td>' +
          '</tr>'
        );
      });

      files.sort((a, b) => a.name.localeCompare(b.name)).forEach((file) => {
        if (filterText && !file.name.toLowerCase().includes(filterText)) return;
        const isImg = file.type.startsWith("image/");
        const linkAction = isImg
          ? 'onclick="openPreview(\\'' + file.key + '\\', \\'' + file.name + '\\')" href="javascript:void(0)"'
          : 'href="./' + file.key + '" download="' + file.name + '"';
        rowsHtml.push(
          '<tr>' +
            '<td><div class="name-cell"><span class="icon-file">&#128196;</span>' +
            '<a class="obj-link" ' + linkAction + '>' + file.name + '</a></div></td>' +
            '<td>' + (file.size ? formatBytes(file.size) : "-") + '</td>' +
            '<td>' + file.type + '</td>' +
            '<td>' + file.split + '</td>' +
            '<td>Standard</td>' +
            '<td><a class="dl-btn" href="./' + file.key + '" download="' + file.name + '" title="Download">&#8595;</a></td>' +
          '</tr>'
        );
      });

      tbody.innerHTML = rowsHtml.length
        ? rowsHtml.join("")
        : '<tr><td colspan="6" class="status-msg">No matching objects found.</td></tr>';
    }

    async function downloadAll(filteredOnly) {
      if (typeof JSZip === "undefined") {
        alert("Library JSZip belum termuat. Silakan muat ulang halaman.");
        return;
      }
      const filterText = filteredOnly
        ? document.getElementById("filter-input").value.trim().toLowerCase()
        : "";
      const prefixScope = filteredOnly ? currentPrefix : "";
      const targets = allRows.filter((row) => {
        if (prefixScope && !row.r2_key.startsWith(prefixScope)) return false;
        if (filterText && !row.r2_key.toLowerCase().includes(filterText)) return false;
        return true;
      });
      if (!targets.length) {
        alert("Tidak ada file yang cocok untuk diunduh.");
        return;
      }

      const btn = document.getElementById(
        filteredOnly ? "btn-download-all-bar" : "btn-download-all-top"
      );
      const originalText = btn.textContent;
      btn.disabled = true;

      try {
        const zip = new JSZip();
        let done = 0;
        const batchSize = 12;
        for (let i = 0; i < targets.length; i += batchSize) {
          const batch = targets.slice(i, i + batchSize);
          await Promise.all(
            batch.map(async (row) => {
              const res = await fetch("./" + row.r2_key);
              if (!res.ok) throw new Error("HTTP " + res.status + " (" + row.r2_key + ")");
              const blob = await res.blob();
              zip.file(row.r2_key, blob);
              done += 1;
              btn.textContent = "Menyiapkan ZIP (" + done + "/" + targets.length + ")...";
            })
          );
        }

        if (!prefixScope && !filterText) {
          const manifestRes = await fetch("./manifest.csv");
          if (manifestRes.ok) {
            zip.file("manifest.csv", await manifestRes.blob());
          }
        }

        btn.textContent = "Membuat file ZIP...";
        const content = await zip.generateAsync({ type: "blob" });
        const link = document.createElement("a");
        link.href = URL.createObjectURL(content);
        const scopeLabel = prefixScope
          ? prefixScope.replace(/\/+$/, "").replace(/\//g, "_")
          : BUCKET_NAME;
        link.download = scopeLabel + ".zip";
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 5000);
      } catch (err) {
        alert("Gagal mengunduh semua file: " + err.message);
      } finally {
        btn.textContent = originalText;
        btn.disabled = false;
      }
    }

    async function loadManifest() {
      try {
        const resp = await fetch("./manifest.csv?t=" + Date.now());
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const text = await resp.text();
        allRows = parseCsv(text);
        const totalSize = allRows.reduce((acc, r) => acc + r.size, 0);
        document.getElementById("meta-objects").textContent = allRows.length + " files";
        document.getElementById("meta-size").textContent = formatBytes(totalSize);
        renderBreadcrumbs();
        renderTable();
      } catch (err) {
        document.getElementById("table-body").innerHTML =
          '<tr><td colspan="6" class="status-msg">Failed to load manifest.csv: ' + err.message + '</td></tr>';
      }
    }

    loadManifest();
  </script>
</body>
</html>
"""


def _build_index_html(bucket_name: str) -> str:
    """Build a static GCS Bucket Details-style explorer page reading ./manifest.csv."""
    return _INDEX_HTML_TEMPLATE.replace("__BUCKET_NAME__", html.escape(bucket_name))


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
    upload_index: bool = True,
    index_only: bool = False,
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
        upload_index: When True, also upload a GCS-style index.html explorer.
        index_only: When True, upload only index.html without scanning/uploading data files.

    Returns:
        Per-dataset counts: {"uploaded": int, "skipped": int, "total": int}.
    """
    if index_only:
        index_key = _build_r2_key(
            config.prefix,
            dataset_name if dataset_name != "all" else "vggface2",
            Path("index.html"),
            flat_root=flat_root,
        )
        if dry_run:
            print(
                f"[upload_r2] DRY-RUN index_only=True bucket={config.bucket_name} "
                f"index_key={index_key}"
            )
            return {"index": {"uploaded": 0, "skipped": 0, "total": 1}}

        client = _build_r2_client(config)
        client.put_object(
            Bucket=config.bucket_name,
            Key=index_key,
            Body=_build_index_html(config.bucket_name).encode("utf-8"),
            ContentType="text/html; charset=utf-8",
        )
        print(f"[upload_r2] OK Uploaded explorer: {index_key}")
        return {"index": {"uploaded": 1, "skipped": 0, "total": 1}}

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

        if upload_index:
            index_key = _build_r2_key(
                config.prefix, name, Path("index.html"), flat_root=flat_root
            )
            client.put_object(
                Bucket=config.bucket_name,
                Key=index_key,
                Body=_build_index_html(config.bucket_name).encode("utf-8"),
                ContentType="text/html; charset=utf-8",
            )
            print(f"[upload_r2] Uploaded explorer: {index_key}")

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

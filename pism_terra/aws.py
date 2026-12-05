# Copyright (C) 2025 Andy Aschwanden
#
# This file is part of pism-terra.
#
# PISM-TERRA is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation; either version 3 of the License, or (at your option) any later
# version.
#
# PISM-TERRA is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License
# along with PISM; if not, write to the Free Software

# pylint: disable=broad-exception-caught
"""
AWS syncing.
"""

from __future__ import annotations

import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from tqdm import tqdm

logger = logging.getLogger(__name__)

# -----------------------------------------
# Key-prefix helpers
# -----------------------------------------


def project_prefix(prefix: str | None, project_directory: str | None = None) -> str:
    """
    Join the shared data prefix with an optional project subdirectory.

    Prepared input data is split in two: products that depend on a project's
    ``[regions]`` CRS overrides (RGI outlines, ice thickness, per-group climate)
    live under ``<prefix>/<project_directory>``, while the global products
    (GEBCO, heat flux, SNAP, the merged CARRA2 store) live directly under
    ``<prefix>`` and are shared by every project. Readers of the former call
    this; readers of the latter use ``prefix`` unchanged.

    Parameters
    ----------
    prefix : str or None
        Shared S3 key prefix, e.g. ``"glacier/input"``. ``None`` is treated as
        the empty prefix.
    project_directory : str or None, optional
        Project subdirectory, e.g. ``"s4f"``. When ``None`` or empty the shared
        prefix is returned unchanged, which is what campaigns that do not use a
        project split (ISMIP7, KITP, ML) want.

    Returns
    -------
    str
        The joined prefix, without leading or trailing slashes.

    Examples
    --------
    >>> project_prefix("glacier/input", "s4f")
    'glacier/input/s4f'
    >>> project_prefix("kitp/input")
    'kitp/input'
    """
    parts = [str(part).strip("/") for part in (prefix, project_directory) if part]
    return "/".join(part for part in parts if part)


# -----------------------------------------
# Pure boto3 implementation (one-way syncs)
# -----------------------------------------


def download_from_s3(s3_uri: str, dest: str | Path) -> Path:
    """
    Download a file from AWS S3.

    Parameters
    ----------
    s3_uri : str
        URI of S3 object to download.
    dest : str or Path
        Path to the downloaded file.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    parsed_url = urlparse(s3_uri)
    bucket = parsed_url.netloc
    prefix = parsed_url.path.lstrip("/")

    # Look up the bucket's region once; boto3's default region resolution is
    # often wrong on shared dev machines and S3 returns 404 (not 307) when the
    # request hits the wrong endpoint.
    bucket_region = boto3.client("s3").get_bucket_location(Bucket=bucket).get("LocationConstraint") or "us-west-2"
    s3 = boto3.client("s3", region_name=bucket_region)
    head = s3.head_object(Bucket=bucket, Key=prefix)
    total_size = head["ContentLength"]

    with tqdm(total=total_size, unit="B", unit_scale=True, desc=dest.name) as pbar:
        s3.download_file(bucket, prefix, str(dest), Callback=pbar.update)

    return dest


def s3_key_exists(bucket: str, key: str) -> bool:
    """
    Whether one object exists in a bucket.

    Parameters
    ----------
    bucket : str
        Bucket name.
    key : str
        Full object key (no leading slash).

    Returns
    -------
    bool
        ``True`` if a HEAD on the object succeeds, ``False`` on a 404; any
        other error (no credentials, no such bucket) propagates.
    """
    bucket_region = boto3.client("s3").get_bucket_location(Bucket=bucket).get("LocationConstraint") or "us-west-2"
    s3 = boto3.client("s3", region_name=bucket_region)
    try:
        s3.head_object(Bucket=bucket, Key=key.lstrip("/"))
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code")) in ("404", "NoSuchKey", "NotFound"):
            return False
        raise
    return True


def list_s3_keys(bucket: str, prefix: str) -> list[str]:
    """
    List every object key under a bucket prefix.

    Parameters
    ----------
    bucket : str
        Bucket name.
    prefix : str
        Key prefix to list under (no leading slash).

    Returns
    -------
    list of str
        Full object keys, paginated through completely.
    """
    bucket_region = boto3.client("s3").get_bucket_location(Bucket=bucket).get("LocationConstraint") or "us-west-2"
    s3 = boto3.client("s3", region_name=bucket_region)
    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.strip("/") + "/"):
        keys.extend(obj["Key"] for obj in page.get("Contents", []))
    return keys


def _md5(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """
    Compute the hexadecimal MD5 of a local file.

    Parameters
    ----------
    path : pathlib.Path
        File path to hash.
    chunk : int, default 8*1024*1024
        Read size (bytes) for streaming the file.

    Returns
    -------
    str
        Lowercase hex MD5 digest.

    Raises
    ------
    OSError
        If the file cannot be opened/read.
    """
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _needs_download(local: Path, size: int, etag: str) -> bool:
    """
    Decide whether an S3 object should be downloaded to a local path.

    The test considers local existence, size equality, and (for single-part
    S3 uploads) an MD5 comparison against the object's ETag.

    Parameters
    ----------
    local : pathlib.Path
        Target local file path.
    size : int
        Content length of the S3 object in bytes.
    etag : str
        S3 object's ETag string (usually quoted). For multipart uploads,
        ETag contains a dash and is not a simple MD5.

    Returns
    -------
    bool
        True if a download is recommended (missing or differs), False if
        the local file appears up to date.

    Notes
    -----
    * ETag equals MD5 only for **single-part** uploads. If the ETag contains
      a dash (multipart), this function falls back to size comparison.
    * If a local MD5 cannot be computed (I/O error), the function returns True.
    """
    if not local.exists():
        return True
    if local.stat().st_size != size:
        return True
    etag_clean = etag.strip('"')
    # multipart uploads have ETags like "md5-nparts"
    if "-" in etag_clean:
        return False  # cannot safely compare; sizes already match
    try:
        return _md5(local) != etag_clean
    except Exception:
        return True


def s3_to_local(
    bucket: str,
    prefix: str,
    dest: str | Path,
    *,
    exclude_keys: Iterable[str] = (),
    dry_run: bool = False,
    delete_extra: bool = False,
    workers: int = 4,
    max_concurrency: int = 8,
) -> None:
    """
    Sync objects under an S3 prefix **to** a local directory (one-way).

    Parameters
    ----------
    bucket : str
        Source S3 bucket name.
    prefix : str
        Source key prefix (acts like a folder). May be empty.
    dest : str or pathlib.Path
        Local destination directory. Created if missing.
    exclude_keys : Iterable[str], optional
        Exact S3 keys to skip during sync.
    dry_run : bool, default False
        If True, only print planned actions; do not transfer or delete files.
    delete_extra : bool, default False
        If True, delete local files under ``dest`` that are not present
        under ``bucket/prefix``.
    workers : int, default 4
        Number of *files* downloaded in parallel (outer fan-out). Each file
        transfer additionally uses up to ``max_concurrency`` threads
        internally for multipart parts, so the maximum in-flight connection
        count is roughly ``workers * max_concurrency``.
    max_concurrency : int, default 8
        Maximum worker threads boto3 may use **inside one** multipart
        download.

    Raises
    ------
    botocore.exceptions.BotoCoreError
        On AWS SDK client errors (e.g., credential or network issues).
    botocore.exceptions.ClientError
        On S3 API errors (e.g., permissions).
    OSError
        If local filesystem operations fail (mkdir/unlink/write).

    Notes
    -----
    * Change detection uses size and, for single-part uploads, MD5 vs ETag.
    * Multipart uploads are considered up-to-date when sizes match.
    * Listing is paginated via ``list_objects_v2``.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Ensure trailing slash so "foo" doesn't also match "foo_testing"
    if prefix and not prefix.endswith("/"):
        prefix = prefix + "/"

    s3 = boto3.client("s3", config=Config(retries={"max_attempts": 10}))
    paginator = s3.get_paginator("list_objects_v2")
    txconf = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=max_concurrency,
        use_threads=True,
    )

    s3_local_abs = set()
    n_objects = 0
    # First pass: walk the listing, decide which objects need a transfer.
    # Per-file tqdm bytes bars don't compose well with parallel workers
    # (they interleave on the terminal), so the second pass just shows a
    # single overall files-completed bar.
    to_download: list[tuple[str, Path]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/") or key in exclude_keys:
                continue
            n_objects += 1
            rel = key[len(prefix) :] if prefix and key.startswith(prefix) else key
            local_path = dest / rel.lstrip("/")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if _needs_download(local_path, obj["Size"], obj["ETag"]):
                to_download.append((key, local_path))
            s3_local_abs.add(str(local_path.resolve()))

    # Second pass: download in parallel. boto3 clients are safe for concurrent
    # ``download_file`` calls; ``workers`` outer × ``max_concurrency`` inner
    # threads keeps the connection pool busy without saturating CPU.
    def _fetch(key: str, local_path: Path) -> Path:
        """
        Download one S3 object to *local_path*.

        Parameters
        ----------
        key : str
            S3 object key under ``bucket`` to download.
        local_path : pathlib.Path
            Local destination path.

        Returns
        -------
        pathlib.Path
            ``local_path`` after the transfer completes.
        """
        logger.info("Downloading s3://%s/%s -> %s", bucket, key, local_path)
        s3.download_file(bucket, key, str(local_path), Config=txconf)
        return local_path

    if dry_run:
        for key, local_path in to_download:
            logger.info("[dry-run] would download s3://%s/%s -> %s", bucket, key, local_path)
    elif to_download:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_key = {executor.submit(_fetch, k, lp): k for k, lp in to_download}
            for future in tqdm(
                as_completed(future_to_key),
                total=len(future_to_key),
                desc=f"s3://{bucket}/{prefix}",
                unit="file",
            ):
                try:
                    future.result()
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.error("Failed s3://%s/%s: %s", bucket, future_to_key[future], exc)

    if n_objects == 0:
        logger.warning(
            "No objects found in s3://%s/%s — check that the bucket and prefix are correct.",
            bucket,
            prefix,
        )

    if delete_extra:
        for p in dest.rglob("*"):
            if p.is_file() and str(p.resolve()) not in s3_local_abs:
                print("DELETE local", p)
                if not dry_run:
                    p.unlink()


# Download caches that only serve re-staging: the hundreds of raw debris tiles
# would otherwise each become a tagged product the GET_FILES Lambda must visit,
# and it times out.
UPLOAD_EXCLUDE = ("staging/debris/*", "*/staging/debris/*")


def local_to_s3(
    src_dir: str | Path,
    bucket: str,
    prefix: str,
    *,
    dry_run: bool = False,
    delete_extra: bool = False,
    max_concurrency: int = 8,
    exclude: Iterable[str] = UPLOAD_EXCLUDE,
) -> None:
    """
    Sync a local directory **to** an S3 prefix (one-way).

    Parameters
    ----------
    src_dir : str or pathlib.Path
        Local directory to upload from.
    bucket : str
        Destination S3 bucket name.
    prefix : str
        Destination key prefix (acts like a folder). A trailing ``/`` is added
        automatically when constructing object keys.
    dry_run : bool, default False
        If True, only print planned actions; do not transfer or delete objects.
    delete_extra : bool, default False
        If True, delete S3 objects under ``prefix`` that do not exist locally.
    max_concurrency : int, default 8
        Maximum worker threads for concurrent transfers.
    exclude : iterable of str, default ``UPLOAD_EXCLUDE``
        ``fnmatch`` patterns, matched against paths relative to ``src_dir``,
        of files not to upload. The default leaves out the raw debris tiles.

    Raises
    ------
    botocore.exceptions.BotoCoreError
        On AWS SDK client errors (e.g., credential or network issues).
    botocore.exceptions.ClientError
        On S3 API errors (e.g., permissions).
    OSError
        If local filesystem operations fail (directory traversal).

    Notes
    -----
    * Change detection uses size equality and, for single-part uploads,
      MD5 comparison with the S3 object's ETag.
    * Multipart uploads are treated as up-to-date when sizes match because
      ETag is not a simple MD5 in that case.
    * Deletions are batched (up to 1000 objects per request) when enabled.
    """
    src = Path(src_dir)
    s3 = boto3.client("s3", config=Config(retries={"max_attempts": 10}))
    txconf = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=max_concurrency,
        use_threads=True,
    )

    # Build local index
    exclude = tuple(exclude)
    local_files = {str(p.relative_to(src)).replace(os.sep, "/"): p for p in src.rglob("*") if p.is_file()}
    local_files = {rel: p for rel, p in local_files.items() if not any(fnmatch(rel, pat) for pat in exclude)}

    # Existing keys under prefix (for deletes and quick membership checks)
    s3_keys = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            s3_keys.add(obj["Key"])

    # Upload missing/changed
    for rel_key, path in local_files.items():
        key = f"{prefix.rstrip('/')}/{rel_key}"

        need_upload = True
        try:
            head = s3.head_object(Bucket=bucket, Key=key)
            same_size = head["ContentLength"] == path.stat().st_size
            if same_size:
                etag = head["ETag"].strip('"')
                if "-" in etag:  # multipart: cannot MD5 compare
                    need_upload = False
                else:  # single-part
                    need_upload = _md5(path) != etag
            else:
                need_upload = True
        except s3.exceptions.NoSuchKey:
            need_upload = True
        except Exception:
            # On ambiguous errors, prefer uploading.
            need_upload = True

        if need_upload:
            print("UPLOAD", path, "→", f"s3://{bucket}/{key}")
            if not dry_run:
                s3.upload_file(str(path), bucket, key, Config=txconf, ExtraArgs={"Tagging": "file_type=product"})

    # Delete extras on S3 if requested
    if delete_extra:
        want_keys = {f"{prefix.rstrip('/')}/{k}" for k in local_files}
        to_delete = [k for k in s3_keys if k.startswith(prefix) and k not in want_keys]
        for k in to_delete:
            print(f"DELETE s3://{bucket}/{k}")
        if not dry_run and to_delete:
            # batch in chunks of 1000
            for i in range(0, len(to_delete), 1000):
                s3.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": [{"Key": k} for k in to_delete[i : i + 1000]]},
                )

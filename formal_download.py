"""Download a reproducible Amazon Fashion image sample for the course paper.

Designed for the remote project directory /root/深度学习.  The script:
1. reservoir-samples metadata candidates from Amazon Reviews 2023;
2. downloads images with a small thread pool (no GPU usage);
3. checkpoints successful rows every 100 images;
4. resumes safely after SSH/network interruption;
5. records failures instead of silently discarding them.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageFile
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


META_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/"
    "Amazon-Reviews-2023/resolve/main/raw/meta_categories/"
    "meta_Amazon_Fashion.jsonl"
)

SEED = 42
CHECKPOINT_EVERY = 100
MAX_IMAGE_BYTES = 15 * 1024 * 1024
ImageFile.LOAD_TRUNCATED_IMAGES = False

_thread_local = threading.local()


def parse_args() -> argparse.Namespace:
    # Allow one-click execution in PyCharm on Windows while preserving the
    # original default when the same script is used on the Linux server.
    default_project = (
        Path(r"E:\deep_learning_formal")
        if os.name == "nt"
        else Path("/root/深度学习")
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=default_project)
    parser.add_argument("--target", type=int, default=12_000)
    parser.add_argument("--max-valid", type=int, default=50_000)
    parser.add_argument("--pool-size", type=int, default=18_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.headers["User-Agent"] = "academic-course-project/1.0"
    return session


def worker_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = make_session()
    return _thread_local.session


def image_url(record: dict) -> str | None:
    images = record.get("images") or []
    if not isinstance(images, list):
        return None
    ordered = sorted(
        (item for item in images if isinstance(item, dict)),
        key=lambda item: item.get("variant") != "MAIN",
    )
    for item in ordered:
        url = item.get("hi_res") or item.get("large")
        if url:
            return str(url)
    return None


def atomic_csv(data: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def build_candidate_pool(
    candidate_path: Path,
    complete_marker: Path,
    max_valid: int,
    pool_size: int,
) -> pd.DataFrame:
    if candidate_path.exists() and complete_marker.exists():
        data = pd.read_csv(candidate_path)
        print(f"Using completed candidate pool: {len(data):,} rows", flush=True)
        return data

    print(
        f"Streaming metadata: sample {pool_size:,} from first "
        f"{max_valid:,} valid products...",
        flush=True,
    )
    rng = random.Random(SEED)
    sample: list[dict] = []
    seen_asins: set[str] = set()
    valid = 0

    with make_session().get(META_URL, stream=True, timeout=(20, 240)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1024 * 1024):
            if not line:
                continue
            try:
                record = json.loads(line)
                asin = str(record.get("parent_asin") or "").strip()
                ratings = int(record.get("rating_number"))
                url = image_url(record)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue

            if not asin or asin in seen_asins or ratings < 1 or not url:
                continue

            seen_asins.add(asin)
            valid += 1
            item = {
                "parent_asin": asin,
                "title": record.get("title", ""),
                "main_category": record.get("main_category", ""),
                "average_rating": record.get("average_rating"),
                "rating_number": ratings,
                "price": record.get("price"),
                "image_url": url,
            }

            if len(sample) < pool_size:
                sample.append(item)
            else:
                index = rng.randint(0, valid - 1)
                if index < pool_size:
                    sample[index] = item

            if valid % 5_000 == 0:
                print(f"Metadata progress: {valid:,}/{max_valid:,}", flush=True)
            if valid >= max_valid:
                break

    if len(sample) < pool_size:
        print(f"Warning: candidate pool contains only {len(sample):,} rows.")
    rng.shuffle(sample)
    data = pd.DataFrame(sample)
    atomic_csv(data, candidate_path)
    complete_marker.write_text(
        json.dumps(
            {
                "seed": SEED,
                "max_valid": max_valid,
                "pool_size": pool_size,
                "actual_pool_size": len(data),
                "source": META_URL,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Candidate pool saved: {candidate_path} ({len(data):,} rows)")
    return data


def fetch_image(item: dict) -> dict:
    asin = str(item["parent_asin"])
    try:
        response = worker_session().get(str(item["image_url"]), timeout=(10, 45))
        response.raise_for_status()
        content = response.content
        if not content:
            raise ValueError("empty response")
        if len(content) > MAX_IMAGE_BYTES:
            raise ValueError(f"image exceeds {MAX_IMAGE_BYTES} bytes")

        image = Image.open(io.BytesIO(content))
        image.verify()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        width, height = image.size
        if min(width, height) < 100:
            raise ValueError(f"image too small: {width}x{height}")

        image.thumbnail((1200, 1200))
        output = io.BytesIO()
        image.save(output, "JPEG", quality=92, optimize=True)
        return {
            "ok": True,
            "item": item,
            "content": output.getvalue(),
            "content_md5": hashlib.md5(content).hexdigest(),
            "width": width,
            "height": height,
            "download_bytes": len(content),
        }
    except Exception as exc:  # recorded below; a single URL must not stop the job
        return {
            "ok": False,
            "parent_asin": asin,
            "image_url": item.get("image_url", ""),
            "error": f"{type(exc).__name__}: {exc}",
        }


def load_existing(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        return pd.DataFrame()
    data = pd.read_csv(metadata_path)
    print(f"Resuming from checkpoint: {len(data):,} successful images", flush=True)
    return data


def download_images(
    candidates: pd.DataFrame,
    image_dir: Path,
    metadata_path: Path,
    failure_path: Path,
    target: int,
    workers: int,
    batch_size: int,
) -> pd.DataFrame:
    existing = load_existing(metadata_path)
    rows = existing.to_dict("records") if not existing.empty else []
    completed_asins = set(existing.get("parent_asin", pd.Series(dtype=str)).astype(str))
    hashes = set(existing.get("content_md5", pd.Series(dtype=str)).dropna().astype(str))
    failures: list[dict] = []

    remaining = [
        row
        for row in candidates.to_dict("records")
        if str(row["parent_asin"]) not in completed_asins
    ]
    progress = tqdm(total=target, initial=min(len(rows), target), desc="Images saved")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(remaining), batch_size):
            if len(rows) >= target:
                break
            batch = remaining[start : start + batch_size]
            for result in executor.map(fetch_image, batch):
                if not result["ok"]:
                    failures.append(result)
                    continue
                if result["content_md5"] in hashes:
                    failures.append(
                        {
                            "parent_asin": result["item"]["parent_asin"],
                            "image_url": result["item"]["image_url"],
                            "error": "duplicate image content",
                        }
                    )
                    continue
                if len(rows) >= target:
                    break

                asin = str(result["item"]["parent_asin"])
                file_name = f"{asin}.jpg"
                (image_dir / file_name).write_bytes(result["content"])
                hashes.add(result["content_md5"])
                rows.append(
                    {
                        **result["item"],
                        "file_name": file_name,
                        "width": result["width"],
                        "height": result["height"],
                        "download_bytes": result["download_bytes"],
                        "content_md5": result["content_md5"],
                    }
                )
                progress.update(1)

                if len(rows) % CHECKPOINT_EVERY == 0:
                    atomic_csv(pd.DataFrame(rows), metadata_path)
                    if failures:
                        pd.DataFrame(failures).to_csv(
                            failure_path,
                            mode="a",
                            header=not failure_path.exists(),
                            index=False,
                            encoding="utf-8-sig",
                        )
                        failures.clear()
                    progress.set_postfix(checkpoint=len(rows))

    progress.close()
    data = pd.DataFrame(rows).iloc[:target].copy()
    atomic_csv(data, metadata_path)
    if failures:
        pd.DataFrame(failures).to_csv(
            failure_path,
            mode="a",
            header=not failure_path.exists(),
            index=False,
            encoding="utf-8-sig",
        )
    return data


def main() -> None:
    args = parse_args()
    if args.pool_size < args.target:
        raise ValueError("--pool-size must be greater than or equal to --target")
    if args.workers < 1 or args.workers > 16:
        raise ValueError("Use 1-16 workers; 8 is the recommended shared-server setting")

    project = args.project.expanduser().resolve()
    image_dir = project / "data" / "raw" / "images"
    processed_dir = project / "data" / "processed"
    log_dir = project / "logs"
    for directory in (image_dir, processed_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    candidate_path = processed_dir / "formal_candidates.csv"
    complete_marker = processed_dir / "formal_candidates.complete.json"
    metadata_path = processed_dir / "formal_metadata.csv"
    failure_path = log_dir / "download_failures.csv"

    print("===== FORMAL AMAZON FASHION DOWNLOAD =====")
    print(f"Project: {project}")
    print(f"Target: {args.target:,} images")
    print(f"Workers: {args.workers} (CPU/network only; GPU is not used)")

    candidates = build_candidate_pool(
        candidate_path,
        complete_marker,
        args.max_valid,
        args.pool_size,
    )
    data = download_images(
        candidates,
        image_dir,
        metadata_path,
        failure_path,
        args.target,
        args.workers,
        args.batch_size,
    )

    print("\n===== DOWNLOAD RESULT =====")
    print(f"Images downloaded: {len(data):,}/{args.target:,}")
    print(f"Images: {image_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Failure log: {failure_path}")
    if len(data) < args.target:
        raise RuntimeError(
            "Candidate pool was exhausted before reaching the target. "
            "Rerun with larger --max-valid and --pool-size after removing "
            "formal_candidates.csv and formal_candidates.complete.json."
        )


if __name__ == "__main__":
    main()

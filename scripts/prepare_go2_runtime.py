"""Restore the pinned upstream runtime from the locally archived Git tree."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "references/code/go2-supermimic-source"
DESTINATION = ROOT / "go2-lab"
REPOSITORY = "Zhengtianjin/go2-supermimic"
COMMIT = "d9eee9b3f248e5300e636c433255db2c1c3e086a"
CHUNK_SIZE = 256 * 1024


def blob_hash(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def save_verified(entry: dict, data: bytes) -> None:
    if len(data) != entry["size"] or blob_hash(data) != entry["sha"]:
        raise ValueError(f"Git blob verification failed: {entry['path']}")
    target = (DESTINATION / entry["path"]).resolve()
    if not target.is_relative_to(DESTINATION.resolve()):
        raise ValueError("Path escapes runtime directory")
    if target.exists():
        if target.read_bytes() != data:
            raise FileExistsError(f"Preserving modified local file: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def fetch_chunk(entry: dict, start: int, end: int) -> bytes:
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{entry['path']}"
    for attempt in range(4):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Go2-EDU-locomotion-lab",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(request, timeout=18) as response:
                if response.status == 206:
                    expected = f"bytes {start}-{end}/{entry['size']}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError("Unexpected HTTP range")
                    data = response.read()
                elif response.status == 200 and entry["size"] <= CHUNK_SIZE:
                    data = response.read()
                else:
                    raise ValueError(f"Range request returned HTTP {response.status}")
            if len(data) != end - start + 1:
                raise ValueError("Incomplete chunk")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    tree = json.loads((ROOT / "references/code/go2-supermimic.tree.json").read_text())
    entries = [
        item for item in tree["tree"]
        if item["type"] == "blob" and not item["path"].startswith("resources/")
    ]
    pending = []
    for entry in entries:
        target = DESTINATION / entry["path"]
        if target.exists():
            if blob_hash(target.read_bytes()) != entry["sha"]:
                raise ValueError(f"Modified runtime file: {target}")
        elif (SOURCE / entry["path"]).exists():
            save_verified(entry, (SOURCE / entry["path"]).read_bytes())
        else:
            pending.append(entry)
    print(f"Source ready: {DESTINATION}; remaining assets: {len(pending)}", flush=True)
    if args.source_only:
        return

    chunks: dict[tuple[str, int], bytes] = {}
    jobs = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for entry in pending:
            for start in range(0, entry["size"], CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, entry["size"]) - 1
                jobs[pool.submit(fetch_chunk, entry, start, end)] = (entry["path"], start)
        for completed, future in enumerate(as_completed(jobs), 1):
            chunks[jobs[future]] = future.result()
            if completed % 10 == 0 or completed == len(jobs):
                print(f"Verified download chunks: {completed}/{len(jobs)}", flush=True)
    for entry in pending:
        data = b"".join(
            chunks[(entry["path"], start)]
            for start in range(0, entry["size"], CHUNK_SIZE)
        )
        save_verified(entry, data)
    manifest = {
        "repository": f"https://github.com/{REPOSITORY}",
        "commit": COMMIT,
        "files": len(entries),
        "excluded": "upstream demonstration GIFs only",
        "verified": "all files match the archived upstream Git blob hashes",
    }
    (ROOT / "runtime/upstream-source.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Runtime complete: {len(entries)} verified files", flush=True)


if __name__ == "__main__":
    main()

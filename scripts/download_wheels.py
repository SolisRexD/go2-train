"""Download the locked Linux wheels on Windows for offline WSL installation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "runtime/wheelhouse"
CHUNK = 8 * 1024 * 1024


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(CHUNK), b""):
            checksum.update(data)
    return "sha256:" + checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", default=None)
    args = parser.parse_args()
    handlers = [] if args.proxy is None else [urllib.request.ProxyHandler({
        "http": args.proxy, "https": args.proxy,
    })]
    opener = urllib.request.build_opener(*handlers)
    manifest_path = ROOT / "runtime/wheels-linux.json"
    entries = json.loads(manifest_path.read_text())
    DESTINATION.mkdir(parents=True, exist_ok=True)
    pending = []
    for entry in entries:
        target = DESTINATION / entry["filename"]
        if target.parent.resolve() != DESTINATION.resolve():
            raise ValueError("Invalid wheel filename")
        if target.exists() and digest(target) == entry["hash"]:
            continue
        if "size" not in entry:
            req = urllib.request.Request(entry["url"], headers={"Range": "bytes=0-0"})
            with opener.open(req, timeout=30) as response:
                entry["size"] = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        pending.append(entry)
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n")

    def fetch(entry, start):
        end = min(start + CHUNK, entry["size"]) - 1
        part = DESTINATION / ".parts" / entry["filename"] / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        part.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                req = urllib.request.Request(entry["url"], headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Go2-EDU-lab",
                })
                with opener.open(req, timeout=30) as response:
                    if response.status == 206:
                        expected = f"bytes {start}-{end}/{entry['size']}"
                        if response.headers.get("Content-Range") != expected:
                            raise ValueError("Wrong response range")
                    elif response.status != 200 or entry["size"] > CHUNK:
                        raise ValueError("Server did not honor byte range")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise ValueError("Truncated download")
                part.write_bytes(data)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    print(f"Downloading {len(pending)} locked Linux wheels", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(fetch, entry, start): (entry["filename"], start)
                for entry in pending for start in range(0, entry["size"], CHUNK)}
        failures = []
        for count, future in enumerate(as_completed(jobs), 1):
            try:
                future.result()
            except Exception as error:
                failures.append(jobs[future])
                print(f"Chunk failed: {jobs[future]}: {error}", flush=True)
            if count % 25 == 0 or count == len(jobs):
                print(f"Downloaded chunks: {count}/{len(jobs)}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} chunks failed; rerun to resume the saved chunks")
    for entry in pending:
        target = DESTINATION / entry["filename"]
        temporary = target.with_suffix(".whl.download")
        checksum = hashlib.sha256()
        parts = DESTINATION / ".parts" / entry["filename"]
        with temporary.open("wb") as output:
            for start in range(0, entry["size"], CHUNK):
                data = (parts / str(start)).read_bytes()
                checksum.update(data)
                output.write(data)
        if "sha256:" + checksum.hexdigest() != entry["hash"]:
            raise ValueError(f"Wheel hash mismatch: {entry['filename']}")
        temporary.replace(target)
        for part in parts.iterdir():
            part.unlink()
        parts.rmdir()
    print(f"All {len(entries)} wheels verified against uv.lock hashes", flush=True)


if __name__ == "__main__":
    main()

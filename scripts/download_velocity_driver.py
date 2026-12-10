"""Fetch the pinned optional sampling policy, verify SHA-256, and record provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REVISION = "d1f19f0a486e171c327d8c3da2d31dba294e6586"
REPOSITORY = "wty-yy/go2_rl_gym_data"
FILE = "go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929/exported/policy.pt"
SHA256 = "bde5210a8114aa08bb0c611e49def1482faa1b2441673e5681374c30b935e32e"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for the same pinned file")
    ap.add_argument("--output", type=Path, default=ROOT/"outputs/external-policies/moe-cts/policy.pt")
    args = ap.parse_args()
    host = "hf-mirror.com" if args.mirror else "huggingface.co"
    url = f"https://{host}/{REPOSITORY}/resolve/{REVISION}/{FILE}"
    path = args.output.resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".download")
        command = ["curl", "--fail", "--location", "--connect-timeout", "15", "--max-time", "120"]
        if sys.platform == "win32":
            # OS-PORTABILITY: Windows Schannel may have no reachable revocation
            # server. Certificate chain/hostname verification stays enabled.
            command += ["--ssl-no-revoke"]
        subprocess.run(command+["--output",str(temporary),url],check=True)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if digest != SHA256:
            raise ValueError(f"Downloaded policy checksum mismatch: {digest}")
        temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Existing file has a different SHA-256: {digest}; left unchanged")
    source = {"repository":REPOSITORY,"revision":REVISION,"file":FILE,"url":url,"sha256":digest,
              "bytes":path.stat().st_size,"purpose":"world-model sampling only, not actor initialization"}
    path.with_name("source.json").write_text(json.dumps(source,indent=2),encoding="utf-8")
    print(f"Verified {path}\nSHA-256: {digest}")


if __name__ == "__main__":
    main()

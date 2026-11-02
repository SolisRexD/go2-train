"""Run the pinned simulation baseline; this is not a robot deployment program."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "go2-lab"
OUTPUTS = ROOT / "outputs"


def doctor() -> None:
    import mujoco
    import torch
    import warp as wp

    assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
    sample = torch.randn(128, 128, device="cuda")
    assert torch.isfinite(sample @ sample.T).all().item()
    wp.init()
    assert wp.is_cuda_available(), "CUDA is not available to Warp"
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=10)
    info = {
        "platform": sys.platform,
        "executable": sys.executable,
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in (
            "torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab", "go2-supermimic"
        )},
        "torch_cuda_matmul": "passed",
        "warp_cuda": "available",
        "native_mujoco_step": "passed",
    }
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / f"runtime-check-{sys.platform}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def validate_training(checkpoint: Path) -> None:
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name in ("actor", "critic", "world_model"):
        assert state[name], f"Missing {name} weights"
        for value in state[name].values():
            if isinstance(value, torch.Tensor):
                assert torch.isfinite(value).all().item(), f"Nonfinite {name} weights"
    updates = {}
    for name in ("opt_actor", "opt_critic", "opt_wm"):
        steps = [float(item["step"]) for item in state[name]["state"].values() if "step" in item]
        assert steps and min(steps) > 0, f"No optimizer updates: {name}"
        updates[name] = max(steps)
    report = {
        "platform": sys.platform,
        "checkpoint": str(checkpoint),
        "finite_model_weights": True,
        "optimizer_steps": updates,
        "purpose": "pipeline verification only; not a trained locomotion controller",
    }
    (OUTPUTS / f"training-check-{sys.platform}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("doctor", "demo", "benchmark", "smoke-train"))
    parser.add_argument("--terrain", choices=("flat", "stairs", "stairs_inv"), default="stairs")
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if args.mode == "doctor":
        doctor()
        return

    OUTPUTS.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "glfw")
    env.setdefault("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    if args.mode == "smoke-train":
        command = [
            sys.executable, str(ROOT / "scripts/go2_entry.py"), "train",
            "--task", "Go2-Chase-Flat",
            "--num-envs", "16", "--buffer-len", "64", "--archive-size", "128",
            "--iterations", "4", "--warmup-iterations", "1", "--collect-steps", "8",
            "--wm-batch", "32", "--wm-updates", "1", "--imag-batch", "32",
            "--critic-epochs", "1", "--critic-minibatches", "1", "--compile", "false",
            "--log-interval", "1", "--save-interval", "4", "--run-name", "pipeline-smoke",
            "--log-root", str(OUTPUTS / "training"),
        ]
        name = "smoke-train"
    else:
        command = [
            sys.executable, str(ROOT / "scripts/go2_entry.py"), "eval", "Go2-Chase-Terrain",
            "--checkpoint", "weights/terrain.pt", "--mode", "chase",
            "--num-envs", "1" if args.mode == "demo" else "32",
            "--seconds", str(args.seconds), "--terrain", args.terrain,
        ]
        name = f"baseline-{args.terrain}"
        if args.mode == "demo":
            command.extend([
                "--preview-terrain", args.terrain,
                "--video", str(OUTPUTS / f"{name}.mp4"),
                "--width", "960", "--height", "540",
            ])
        else:
            name = "baseline-mixed-terrain-benchmark"
            print("Benchmark uses the upstream terrain mixture; --terrain selects env 0 only.", flush=True)

    print("Running the upstream simulation baseline with simulator terrain observations.", flush=True)
    print("This run does not establish real-robot or building-stair performance.", flush=True)
    with (OUTPUTS / f"{name}.log").open("w", encoding="utf-8") as log:
        log.write("Command: " + repr(command) + "\n")
        process = subprocess.Popen(
            command, cwd=LAB, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code == 0 and args.mode == "smoke-train":
        checkpoints = list((OUTPUTS / "training").glob("*_pipeline-smoke/model_4.pt"))
        assert checkpoints, "Training ended without a checkpoint"
        validate_training(max(checkpoints, key=lambda path: path.stat().st_mtime))
    raise SystemExit(return_code)


if __name__ == "__main__":
    main()

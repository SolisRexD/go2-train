"""Fixed, headless diagnostics of committed actors; not a traversal benchmark.

Each trial stops at its first fall, before the preview can reset. Flat trials
retain the original chase command; they do not measure low-speed tracking.
Run with the native training Python on Windows or Linux.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

from go2_platform import ROOT, configure_environment, install_compatibility, select_preview_terrain


CASES = {
    "flat_actor_flat": ("flat.pt", "Go2-Chase-Flat", "flat"),
    "terrain_actor_flat": ("terrain.pt", "Go2-Chase-Terrain", "flat"),
    "terrain_actor_threshold": ("terrain.pt", "Go2-Traverse-Threshold-Pilot", "threshold"),
    "terrain_actor_sandbox": ("terrain.pt", "Go2-Traverse-Sandbox", "sandbox"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cases", choices=tuple(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/baseline-diagnostics")
    args = parser.parse_args()
    if not 0 < args.seconds <= 20:
        parser.error("seconds must be in (0, 20], within the existing pilot episode limit")
    configure_environment()
    install_compatibility()
    import mujoco
    import numpy as np
    import torch
    from go2_supermimic.env.sandbox import WORLD_VERSION
    from go2_supermimic.supermimic.train import Actor
    from mjlab.tasks.registry import load_env_cfg
    from native_preview import NativePreview

    class EpisodeEnd(Exception):
        pass

    class SingleEpisode(NativePreview):
        def reset(self):
            if getattr(self, "stop_before_reset", False):
                # Preserve the final physics state for metrics, including falls.
                raise EpisodeEnd
            super().reset()

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "physics": "native-mujoco-cpu", "mujoco": mujoco.__version__,
        "torch": torch.__version__, "sandbox_world": WORLD_VERSION,
        "seconds_per_trial": args.seconds, "trial_seeds": args.seeds,
        "source_sha256": {p: sha256(ROOT / p) for p in (
            "scripts/evaluate_baselines.py", "scripts/native_preview.py",
            "go2-lab/go2_supermimic/env/sandbox_world.py",
            "go2-lab/go2_supermimic/target/generator.py")},
        "limits": [
            "Nominal preview physics; no observation noise or training randomization.",
            "Motor delays and target generator retain their existing behavior.",
            "Flat cases use chase commands, not low-speed velocity commands.",
            "Sandbox world seed = 42 + trial seed; spawn uses the existing entry selector.",
            "Fall = base tilt > 70 degrees; no task success criterion is added.",
            "Contact counts use the old per-geom onset heuristic, not calibrated impacts.",
            "Few trials, not an independent validation set or a CPU/Warp equivalence test.",
        ],
        "trials": [],
    }
    started = time.perf_counter()
    for case in args.cases:
        weight, task, terrain = CASES[case]
        checkpoint = ROOT / "go2-lab/weights" / weight
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        actor = Actor(state["actor"]["norm.mean"].numel(), tuple(state["cfg"]["actor_hidden"]), 12)
        actor.load_state_dict(state["actor"])
        actor.eval()
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            cfg = load_env_cfg(task, play=True)
            cfg.scene.num_envs = 1
            cfg.commands["target"].mode_probs = (1., 0., 0.)
            if terrain == "sandbox":
                cfg.commands["target"].target.sandbox_seed = 42 + seed
            select_preview_terrain(cfg, terrain)
            preview = SingleEpisode(cfg, actor)
            preview.stop_before_reset = True
            origin = preview.data.xpos[preview.base].copy()
            rows, reason = [], "diagnostic_horizon"
            trial = {"case": case, "seed": seed, "task": task,
                     "checkpoint": str(checkpoint.relative_to(ROOT)),
                     "checkpoint_sha256": sha256(checkpoint),
                     "sandbox_seed": 42 + seed if terrain == "sandbox" else None}
            with torch.inference_mode():
                for step in range(max(1, round(args.seconds / preview.dt))):
                    try:
                        preview.step()
                    except EpisodeEnd:
                        reason = "fall" if preview.falls else "environment_time_limit"
                    except FloatingPointError as exc:
                        reason, trial["error"] = "numerical_error", str(exc)
                        break
                    if not np.isfinite(preview.data.qvel).all():
                        reason = "numerical_error"
                        break
                    _, _, rotation = preview.pose()
                    tilt = np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.)))
                    rows.append([(step+1)*preview.dt, *preview.data.xpos[preview.base],
                                 *preview.data.qvel[:3], tilt])
                    if reason != "diagnostic_horizon":
                        break
            trace = np.asarray(rows, dtype=float).reshape(-1, 8)
            trace_path = args.output / f"{case}-seed{seed}.npz"
            np.savez_compressed(trace_path, trace=trace, initial_position=origin,
                                columns=np.array(["time_s", "x", "y", "z", "vx", "vy", "vz", "tilt_deg"]))
            trial.update(outcome=reason, measured_seconds=float(trace[-1, 0]) if len(rows) else 0.,
                         trace=trace_path.name, falls=preview.falls,
                         displacement_m=float(np.linalg.norm(trace[-1, 1:3]-origin[:2])) if rows else None,
                         mean_speed_mps=float(np.linalg.norm(trace[:, 4:6], axis=1).mean()) if rows else None,
                         peak_tilt_deg=float(trace[:, 7].max()) if rows else None,
                         legacy_preview_metrics=preview.pilot_metrics())
            report["trials"].append(trial)
            report["elapsed_seconds"] = time.perf_counter()-started
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps(trial), flush=True)
    if any(t["outcome"] == "numerical_error" for t in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

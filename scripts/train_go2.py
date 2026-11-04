"""One training entry for native Windows trials and Linux server runs."""

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import platform
import sys

from go2_platform import ROOT, configure_environment, install_compatibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("local", "smoke", "server"), default="local")
    parser.add_argument("--config", type=Path, help="Alternative JSON of upstream TrainCfg fields")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--task", choices=("Go2-Chase-Flat", "Go2-Chase-Terrain", "Go2-Chase-Obstacles", "Go2-Traverse-Threshold-Pilot", "Go2-Traverse-Sandbox", "Go2-Velocity-Terrain-v1"))
    parser.add_argument("--resume", type=Path, help="Full training checkpoint, including world model and critic")
    parser.add_argument("--actor-checkpoint", type=Path, help="Initialize only the actor, e.g. weights/flat.pt")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=JSON",
                        help="Override any TrainCfg field, e.g. compile=false or horizon=8")
    args = parser.parse_args()
    if args.resume and args.actor_checkpoint:
        parser.error("Select either --resume or --actor-checkpoint")
    configure_environment()
    install_compatibility()
    import torch
    from go2_supermimic.supermimic.train import TrainCfg, Trainer
    from run_go2 import validate_training

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    default_config = "train-sandbox-local.json" if args.profile == "local" else f"train-{args.profile}.json"
    path = args.config or ROOT / "configs" / default_config
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["device"] = args.device
    # OS-PORTABILITY: outputs remain relative to this checkout; do not put a
    # Windows drive or /home/<user> into the shared training configuration.
    settings["log_root"] = str(ROOT / "outputs/training")
    for field in ("num_envs", "iterations", "task"):
        value = getattr(args, field)
        if value is not None:
            settings[field] = value
    if args.resume:
        settings["resume"] = str(args.resume.resolve())
    for item in args.set:
        key, value = item.split("=", 1)
        settings[key.replace("-", "_")] = json.loads(value)
    defaults = TrainCfg()
    known = {f.name for f in fields(defaults)}
    if settings.keys() - known:
        parser.error(f"Unknown training fields: {settings.keys() - known}")
    for key, value in list(settings.items()):
        if isinstance(getattr(defaults, key), tuple):
            settings[key] = tuple(value)
    # OS-PORTABILITY: torch.compile/Triton is optional. Windows uses eager PyTorch
    # by default; the Linux server profile enables compilation explicitly.
    if sys.platform == "win32" and settings.get("compile"):
        print("Windows: compile requested explicitly; default local profiles use eager PyTorch.", flush=True)
    cfg = TrainCfg(**settings)
    if cfg.iterations < 1 or cfg.num_envs < 1:
        parser.error("iterations and num-envs must be positive")
    if cfg.buffer_len <= cfg.wm_window + 1:
        parser.error("buffer_len must exceed wm_window + 1")
    if cfg.imag_batch * cfg.horizon < cfg.critic_minibatches:
        parser.error("critic minibatches exceed available imagined samples")
    print(f"Profile={args.profile}, task={cfg.task}, device={cfg.device}, "
          f"envs={cfg.num_envs}, iterations={cfg.iterations}, compile={cfg.compile}", flush=True)
    trainer = Trainer(cfg)
    try:
        if args.actor_checkpoint:
            state = torch.load(args.actor_checkpoint, map_location=trainer.dev, weights_only=True)
            if trainer.velocity_task and state.get("architecture") != "velocity-terrain-encoder-v1":
                raise ValueError("Chase weights cannot initialize the new velocity actor; train it from scratch.")
            trainer.actor.load_state_dict(state["actor"])
            print(f"Actor initialized from {args.actor_checkpoint}; world model/critic start fresh.", flush=True)
        metadata = {"platform": sys.platform, "python": platform.python_version(),
                    "torch": torch.__version__, "device": cfg.device,
                    "config": asdict(cfg), "profile": args.profile,
                    "actor_checkpoint": str(args.actor_checkpoint.resolve()) if args.actor_checkpoint else None}
        (trainer.log_dir / "launch.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if trainer.velocity_task:
            (trainer.log_dir / "terrain.json").write_text(json.dumps(trainer.field.manifest(), indent=2), encoding="utf-8")
            trainer.save(0)
        trainer.run()
        if cfg.task == "Go2-Traverse-Sandbox":
            from go2_supermimic.env.sandbox import coverage_report
            coverage = coverage_report(trainer.env)
            (trainer.log_dir / "terrain-coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
            print("Sandbox coverage: " + json.dumps(coverage), flush=True)
        if args.profile == "smoke" and trainer.last_ckpt:
            validate_training(trainer.last_ckpt)
    finally:
        trainer.writer.close()
        trainer.env.close()


if __name__ == "__main__":
    main()

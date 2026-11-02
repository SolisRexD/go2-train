"""Local launch adaptations without modifying the archived upstream code."""

import argparse
import importlib.util
from pathlib import Path
import sys

import torch

from go2_platform import configure_environment, install_compatibility, select_preview_terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("eval", "train"))
    parser.add_argument("--preview-terrain", choices=("flat", "stairs", "stairs_inv"))
    args, remaining = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    configure_environment()
    install_compatibility()

    path = root / "go2-lab/scripts" / f"{args.command}.py"
    spec = importlib.util.spec_from_file_location("upstream_go2_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if args.preview_terrain:
        if args.command != "eval":
            raise ValueError("Preview terrain is only valid for evaluation")
        original_load = module.load_env_cfg

        def load_preview_cfg(*positional, **keywords):
            cfg = original_load(*positional, **keywords)
            select_preview_terrain(cfg, args.preview_terrain)
            print(f"Preview: one {args.preview_terrain} tile at upstream maximum difficulty.", flush=True)
            return cfg

        module.load_env_cfg = load_preview_cfg
    sys.argv = [str(path), *remaining]
    if args.command == "train":
        torch.set_float32_matmul_precision("high")
    module.main()


if __name__ == "__main__":
    main()

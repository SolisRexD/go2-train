"""Shared launch adaptations. Search OS-PORTABILITY for platform boundaries."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]


def configure_environment():
    # OS-PORTABILITY: GLFW is the desktop backend on Windows/Linux. On a headless
    # Linux server set MUJOCO_GL=egl before starting a renderer (training needs none).
    os.environ.setdefault("MUJOCO_GL", "glfw")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def install_compatibility():
    """Keep the pinned mjlab/MuJoCo Warp pair and upstream configs compatible."""
    import go2_supermimic.env  # Registers tasks before replacing their loader.
    import mujoco_warp
    from mjlab.tasks import registry

    if not hasattr(mujoco_warp, "OverflowType"):
        original = registry.load_env_cfg

        def load_compatible(*args, **kwargs):
            cfg = original(*args, **kwargs)
            cfg.events.pop("quiet_solver_warnings", None)
            # OS-PORTABILITY: resolve cache against the project, not the working
            # directory; pathlib produces valid native Windows and Linux paths.
            if "target" in cfg.commands:
                cfg.commands["target"].cache_dir = str(ROOT / "go2-lab/.cache")
            return cfg

        registry.load_env_cfg = load_compatible


def select_preview_terrain(cfg, terrain):
    if cfg.scene.terrain is None:
        return
    generator = cfg.scene.terrain.terrain_generator
    if generator is None:
        return
    selected = generator.sub_terrains[terrain]
    selected.proportion = 1.0
    generator.sub_terrains = {terrain: selected}
    generator.num_rows = generator.num_cols = 1
    generator.difficulty_range = (1.0, 1.0)


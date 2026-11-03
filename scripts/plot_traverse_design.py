"""Draw the proposed terrain layouts; this is not a simulation or training task."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENGLISH_LABELS = {
    "T01": "Threshold",
    "T02": "Single step up",
    "T03": "Single step down",
    "T04": "Stair ascent",
    "T05": "Stair descent",
    "T06": "Threshold / ascent / landing / descent",
}


def surface_height(x, profile):
    """SI side profile. Positive/negative steps continue to the route end."""
    z = np.full_like(x, profile["initial_height_m"], dtype=float)
    for feature in profile["features"]:
        start, height = feature["x_m"], feature["height_m"]
        if feature["kind"] == "threshold":
            depth = feature["depth_m"]
            if feature["shape"] == "beveled":
                bevel = feature["bevel_run_m"]
                if not 0 < 2 * bevel <= depth:
                    raise ValueError("Threshold bevels must fit inside its depth")
                shape = np.minimum((x - start) / bevel, (start + depth - x) / bevel)
                z += height * np.clip(shape, 0, 1)
            else:
                z += height * ((x >= start) & (x < start + depth))
        elif feature["kind"] in ("step", "stairs"):
            for k in range(feature.get("count", 1)):
                z += height * (x >= start + k * feature.get("tread_m", 0))
        else:
            raise ValueError(f"Unsupported showcase shape: {feature['kind']}")
    return z


def feature_extent(feature):
    start = feature["x_m"]
    if feature["kind"] == "threshold":
        return start, start + feature["depth_m"]
    if feature["kind"] == "stairs":
        return start, start + (feature["count"] - 1) * feature["tread_m"]
    return start, start


def draw(design, output):
    # OS-PORTABILITY: use an installed CJK font when available; English fallback
    # keeps the same plot usable on Linux servers without Windows fonts.
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in fonts), None)
    plt.rcParams.update({"font.family": cjk or "DejaVu Sans", "font.size": 9,
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    profiles = design["showcase_profiles"]
    fig, axes = plt.subplots(len(profiles), 2, figsize=(13.5, 12.5), layout="constrained")
    width = design["map"]["default_lane_width_m"]
    colours = {"threshold": "#df8d24", "step": "#477aad", "stairs": "#477aad"}
    for (plan, side), profile in zip(axes, profiles):
        length = profile["length_m"]
        x = np.linspace(0, length, 6001)
        z = surface_height(x, profile)
        if z.min() < -1e-8:
            raise ValueError(f"Below-floor terrain: {profile['id']}")
        label = profile["label"] if cjk else ENGLISH_LABELS[profile["id"]]
        plan.add_patch(Rectangle((0, -width / 2), length, width, facecolor="#f1f3f5", edgecolor="#9ba6ae"))
        for feature_index, feature in enumerate(profile["features"]):
            start, end = feature_extent(feature)
            if not 0 < start <= end < length:
                raise ValueError(f"Feature outside route: {profile['id']}")
            colour = colours[feature["kind"]]
            if feature["kind"] == "threshold":
                plan.add_patch(Rectangle((start, -width / 2), end - start, width, facecolor=colour, alpha=0.85))
                gates = [start, end]
            elif feature["kind"] == "stairs":
                for k in range(feature["count"] - 1):
                    plan.add_patch(Rectangle((start + k * feature["tread_m"], -width / 2),
                                             feature["tread_m"], width, facecolor=colour,
                                             alpha=0.22 + 0.06 * k))
                gates = [start + k * feature["tread_m"] for k in range(feature["count"])]
            else:
                gates = [start]
            for gate in gates:
                plan.plot([gate, gate], [-width / 2, width / 2], color=colour, linewidth=1.3)
                side.axvline(gate, color=colour, linewidth=0.65, alpha=0.35)
            amount = f"h={abs(feature['height_m']) * 100:g} cm"
            if feature["kind"] == "threshold":
                amount += f", d={feature['depth_m'] * 100:g} cm"
            if feature["kind"] == "stairs":
                amount += f", d={feature['tread_m'] * 100:g} cm, n={feature['count']}"
            below = len(profile["features"]) > 1 and feature_index == 0
            plan.text((start + end) / 2, -0.95 if below else width / 2 + 0.13, amount,
                      ha="center", va="top" if below else "bottom", fontsize=8, color="#384753")
        plan.annotate("", xy=(length - 0.6, 0), xytext=(0.5, 0),
                      arrowprops={"arrowstyle": "->", "linestyle": "--", "color": "#526270"})
        plan.scatter([0.5], [0], color="#278369", s=34, zorder=5)
        plan.scatter([length - 0.6], [0], color="#bb4c51", s=34, marker="D", zorder=5)
        plan.set(title=f"{profile['id']}  {label}", xlim=(0, length),
                 ylim=(-1.3 if len(profile["features"]) > 1 else -1.0, 1.1),
                 xlabel="x (m)", ylabel="y (m)", yticks=[-width / 2, 0, width / 2])
        side.fill_between(x, -0.04, z, color="#c5d8e7")
        side.plot(x, z, color="#244e73", linewidth=1.8)
        side.set(xlim=(0, length), ylim=(-0.04, max(0.15, float(z.max()) + 0.15)),
                 xlabel="x (m)", ylabel="z (m)")
        side.grid(axis="y", alpha=0.25)
        for axis in (plan, side):
            axis.spines[["top", "right"]].set_visible(False)
    title = ("Go2 通行地图 v1：俯视与高度剖面\n绿色：起点  /  红色：停车终点；坐标单位为米，剖面纵轴按各图缩放"
             if cjk else "Go2 traverse maps v1: plan and elevation\nGreen: start / red: stop zone; axes in metres; elevation scales differ")
    fig.suptitle(title, fontsize=14, color="#243544")
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/design/traverse-v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/traverse-v1")
    args = parser.parse_args()
    design = json.loads(args.config.read_text(encoding="utf-8"))
    draw(design, args.output)
    print(json.dumps({"profiles": len(design["showcase_profiles"]),
                      "png": str(args.output.with_suffix('.png')),
                      "svg": str(args.output.with_suffix('.svg'))}))


if __name__ == "__main__":
    main()

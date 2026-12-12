"""Apply the sim2real readiness gates to separated native evaluation files.

The native evaluator intentionally writes ordinary and stress runs separately.
This script keeps those domains separate and refuses to call a policy ready when
an earlier gate is uncertain.  It is a reporting gate, not a trainer and never
connects to a robot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


OBSTACLE_CASES = (
    "threshold",
    "ledge_up",
    "ledge_down",
    "stairs_up",
    "stairs_down",
    "gap",
    "depression",
)


def load_rows(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or len(data) != 1:
        raise ValueError(f"expected one actor key in {path}")
    name, rows = next(iter(data.items()))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty evaluation rows in {path}")
    return name, rows


def summarize(paths: list[Path]) -> dict:
    names: set[str] = set()
    rows: list[dict] = []
    sources = []
    for path in paths:
        name, current = load_rows(path)
        names.add(name)
        rows.extend(current)
        sources.append(str(path))
    if len(names) != 1:
        raise ValueError(f"files contain different actor names: {sorted(names)}")

    obstacle_rows = [row for row in rows if row["obstacle"]]
    per_case = {}
    for case in OBSTACLE_CASES:
        case_rows = [row for row in obstacle_rows if row["case"] == case]
        if not case_rows:
            raise ValueError(f"missing obstacle case {case}")
        per_case[case] = {
            "trials": len(case_rows),
            "falls": sum(int(row["falls"]) for row in case_rows),
            "cleared": sum(bool(row["clear_and_survive"]) for row in case_rows),
            "clear_rate": mean(bool(row["clear_and_survive"]) for row in case_rows),
        }

    falls = sum(int(row["falls"]) for row in rows)
    clear = sum(bool(row["clear_and_survive"]) for row in obstacle_rows)
    stop = [float(row["stop_speed"]) for row in rows if row.get("stop_speed") is not None]
    tracking = mean(float(row["tracking_rmse"]) for row in rows)
    vibration = mean(float(row["angular_accel_xy"]) for row in rows)
    return {
        "actor": next(iter(names)),
        "sources": sources,
        "trials": len(rows),
        "falls": falls,
        "obstacle_trials": len(obstacle_rows),
        "cleared": clear,
        "clear_rate": clear / max(1, len(obstacle_rows)),
        "tracking_rmse": tracking,
        "stop_speed_mean": mean(stop) if stop else None,
        "vibration_proxy": vibration,
        "per_case": per_case,
    }


def gate_ideal(summary: dict) -> dict:
    checks = {
        # A deterministic ideal-domain controller must not need luck to stay up.
        "zero_falls": summary["falls"] == 0,
        # Every requested obstacle class must pass every trial before we widen
        # the domain.  A high aggregate average can hide a broken class.
        "all_obstacle_cases_clear": all(
            value["falls"] == 0 and value["cleared"] == value["trials"]
            for value in summary["per_case"].values()
        ),
        "tracking_rmse_le_0_15": summary["tracking_rmse"] <= 0.15,
        "stop_speed_le_0_10": (summary["stop_speed_mean"] is not None
                                and summary["stop_speed_mean"] <= 0.10),
    }
    return {
        "name": "native_ordinary",
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "reason": "All ideal checks pass" if all(checks.values()) else
                  "Do not add sim2real disturbances until every ideal check passes",
    }


def gate_stress(summary: dict) -> dict:
    checks = {
        "zero_falls": summary["falls"] == 0,
        "clear_rate_ge_0_95": summary["clear_rate"] >= 0.95,
    }
    return {
        "name": "timing_and_dynamics_stress",
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "reason": "Stress checks pass" if all(checks.values()) else
                  "Timing and dynamics mismatch is still too large for sim2real",
    }


def build_report(ordinary: list[Path], stress: list[Path]) -> dict:
    ideal = summarize(ordinary)
    disturbed = summarize(stress)
    if ideal["actor"] != disturbed["actor"]:
        raise ValueError("ordinary and stress trials must use the same actor")
    gates = [gate_ideal(ideal), gate_stress(disturbed)]
    return {
        "protocol": "sim2real-readiness-gates-v1",
        "hardware_tested": False,
        "deployment_allowed": False,  # no training-domain or hardware evidence here
        "native_checks_passed": all(gate["status"] == "pass" for gate in gates),
        "domains": {"ordinary": ideal, "stress": disturbed},
        "gates": gates,
        "next_step": (
            "Calibrate and train timing explicitly after the ideal closed-loop gate passes"
            if gates[0]["status"] == "pass" else
            "Evaluate in the exact training environment, then fix and retrain until the ideal gate passes"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary", nargs="+", type=Path, required=True)
    parser.add_argument("--stress", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.ordinary, args.stress)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["native_checks_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

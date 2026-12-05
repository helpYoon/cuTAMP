"""Build a robot's offline hand reach map: the home stance's, which the landing options carry to each stance (shipped as
each robot's ``step.reach_map``: ``cutamp/robots/assets/t1_29dof/t1-nominal-hand-map.npz`` and
``cutamp/robots/assets/t2_31dof/t2-nominal-hand-map.npz``).

From the repository root, with the cuTAMP environment active:
    python -m cutamp.scripts.build_reach_map build [--robot {t1,t2}]

It draws random postures, grows them with the planner's IK (T1 about 3 minutes, T2 about 4, in all) and writes
``data/<robot>-reachability/<robot>-nominal-hand-map.npz`` unless ``--map`` names another file. Build it again when the
robot's collision spheres, the balance region or the projection IK change.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from cutamp.config import ROBOTS
from cutamp.robots import load_model
from cutamp.task_planning.reachability import ReachMap, canonical_stance


def default_map(robot):
    return Path(f"data/{robot}-reachability/{robot}-nominal-hand-map.npz")


def build_map(path, model, samples, seed, voxel_size, device):
    from cutamp.utils.reachability_fk import GROWTH_VOXEL_M, HandMapSampler

    multiple = round(voxel_size / GROWTH_VOXEL_M)
    if multiple < 1 or not np.isclose(voxel_size, multiple * GROWTH_VOXEL_M):
        raise ValueError(f"the saved cells must be a multiple of the growth's {GROWTH_VOXEL_M} m, or the map has holes")
    sampler = HandMapSampler(model, samples=samples, seed=seed, device=device)
    home = np.asarray(sampler.home_soles)
    atlas = ReachMap(voxel_size, metadata=dict(sampler.metadata, home_soles=home.tolist()))
    start = time.perf_counter()
    local = canonical_stance(home)[0]
    draws = sampler.map_stance(local)
    counts = {f"{row['arm']}:{row['posture']}": len(row["points"]) for row in draws}
    print(f"Home stance: {sum(counts.values())} accepted configurations", flush=True)
    for arm in ("left", "right"):
        available = {row["posture"] for row in draws if row["arm"] == arm and len(row["points"])}
        if "standing" not in available or len(available) < 2:
            raise RuntimeError(f"The {arm} fixed-foot map needs standing and crouching samples")
    grown = sampler.grow(local, draws)
    cells = {row["arm"]: len(row["points"]) for row in grown}
    print(f"Grown to {cells} cells of {GROWTH_VOXEL_M} m", flush=True)
    atlas.add_stance(local, grown)
    atlas.metadata["stance_samples"] = [{"local_soles": local.tolist(), "accepted_samples": counts}]
    atlas.metadata["growth"] = {
        "voxel_m": GROWTH_VOXEL_M, "cells": cells,
        "rule": "one gn_project_balanced call a step, the hand's turn kept; the checks above; the trunk leans no further "
                "back than in the posture the step started from, or than at home",
    }
    atlas.metadata["build_seconds"] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Sample a robot's configurations offline")
    build.add_argument("--robot", choices=ROBOTS, default="t2")
    build.add_argument("--samples", type=int, default=65536, help="Samples per arm, stance and posture")
    build.add_argument("--seed", type=int, default=7)
    build.add_argument("--voxel-size", type=float, default=0.03,
                       help="Edge of the saved cells in meters, a multiple of 0.015")
    build.add_argument("--device", default="cuda", help="CUDA device for offline FK sampling")
    build.add_argument("--map", type=Path, default=None, help="Output NPZ (default: data/<robot>-reachability/)")
    args = parser.parse_args()
    build_map(args.map or default_map(args.robot), load_model(args.robot), args.samples, args.seed, args.voxel_size,
              args.device)


if __name__ == "__main__":
    main()

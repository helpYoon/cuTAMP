"""Build the T2's offline hand reach map, ``cutamp/robots/assets/t2_31dof/t2-nominal-hand-map.npz``, from the
repository root with ``python -m builders.reach_map.reach_map build`` (about 4 minutes on the GPU)."""

import argparse
import time
from pathlib import Path

import numpy as np

from cutamp.robots import load_t2
from cutamp.task_planning.reachability import ReachMap, canonical_stance


def build_map(path, model, samples, seed):
    from builders.reach_map.sampler import GROWTH_VOXEL_M, HandMapSampler

    sampler = HandMapSampler(model, samples=samples, seed=seed)
    home = np.asarray(sampler.home_soles)
    # the saved cells are two growth cells on a side, a whole multiple so that the map has no holes
    atlas = ReachMap(2 * GROWTH_VOXEL_M, metadata=dict(sampler.metadata, home_soles=home.tolist()))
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
    for row in grown:
        atlas.add(row["arm"], row["points"])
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
    build = commands.add_parser("build", help="Sample the robot's configurations offline")
    build.add_argument("--samples", type=int, default=65536, help="Samples per arm, stance and posture")
    build.add_argument("--seed", type=int, default=7)
    build.add_argument("--map", type=Path, default=None, help="Output NPZ (default: the shipped map the planner reads)")
    args = parser.parse_args()
    model = load_t2()
    build_map(args.map or model.step.reach_map, model, args.samples, args.seed)


if __name__ == "__main__":
    main()

"""Build a robot's offline hand reach map: the home stance's, which the landing options carry to each stance (shipped as
each robot's ``step.reach_map``: ``cutamp/robots/assets/t1_29dof/t1-nominal-hand-map.npz`` and
``cutamp/robots/assets/t2_31dof/t2-nominal-hand-map.npz``).

From the repository root, with the cuTAMP environment active:
    python -m cutamp.scripts.build_reach_map build [--robot {t1,t2}]

It writes ``data/<robot>-reachability/<robot>-nominal-hand-map.npz`` unless ``--map`` names another file.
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
    from cutamp.utils.reachability_fk import HandMapSampler

    sampler = HandMapSampler(model, samples=samples, seed=seed, device=device)
    home = np.asarray(sampler.home_soles)
    atlas = ReachMap(voxel_size, metadata=dict(sampler.metadata, home_soles=home.tolist()))
    start = time.perf_counter()
    local = canonical_stance(home)[0]
    batches = sampler.map_stance(local)
    counts = {f"{row['arm']}:{row['posture']}": len(row["points"]) for row in batches}
    atlas.add_stance(local, batches)
    print(f"Home stance: {sum(counts.values())} accepted configurations", flush=True)
    for arm in ("left", "right"):
        available = {layer["posture"] for layer in atlas.layers(home, arm) if len(layer["ijk"])}
        if "standing" not in available or len(available) < 2:
            raise RuntimeError(f"The {arm} fixed-foot map needs standing and crouching samples")
    atlas.metadata["stance_samples"] = [{"local_soles": local.tolist(), "accepted_samples": counts}]
    atlas.metadata["build_seconds"] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Sample a robot's configurations offline")
    build.add_argument("--robot", choices=ROBOTS, default="t1")
    build.add_argument("--samples", type=int, default=65536, help="Samples per arm, stance and posture")
    build.add_argument("--seed", type=int, default=7)
    build.add_argument("--voxel-size", type=float, default=0.015, help="Voxel edge in meters")
    build.add_argument("--device", default="cuda", help="CUDA device for offline FK sampling")
    build.add_argument("--map", type=Path, default=None, help="Output NPZ (default: data/<robot>-reachability/)")
    args = parser.parse_args()
    build_map(args.map or default_map(args.robot), load_model(args.robot), args.samples, args.seed, args.voxel_size,
              args.device)


if __name__ == "__main__":
    main()

"""The Booster T2's planning model, read from the ``cutamp`` block of ``t2_31dof.yml``."""

import math
import os
from functools import lru_cache
from pathlib import Path

from curobo.config_io import load_yaml

from cutamp.robots.model import (
    RobotModel,
    StepFacts,
    joint_span,
    checked_posture_cut,
    posture_path,
    read_comfort,
    read_deepest_bow,
    read_human_posture,
)

T2_31DOF_DIR = Path(__file__).parent / "assets" / "t2_31dof"
SIDES = ("left", "right")

#: The T2's stepping files and the landing commands its step controller may be sent.
T2_STEP = StepFacts(
    # exported by builders/step_model/export.py from the checkpoint land_now_s1/ckpt_004000.pt
    bundle=Path(__file__).resolve().parents[2] / "models" / "t2_landing" / "landing-land-now-s1.pt",
    step_set=T2_31DOF_DIR / "step_set.npz",  # built by python -m builders.step_set.step_set
    step_region=T2_31DOF_DIR / "step_region.npz",  # built by python -m builders.step_set.step_region
    # built by python -m builders.reach_map.reach_map build --map <this file>
    reach_map=T2_31DOF_DIR / "t2-nominal-hand-map.npz",
    x_max=0.43,  # bfm_wm robot/t2.py LANDING_OVERRIDES box_x
    y_range=(0.12, 0.58),  # bfm_wm robot/t2.py LANDING_OVERRIDES box_y
    yaw_range=(math.radians(-20.0), math.radians(100.0)),  # toes-in limit from bfm_wm src/landing.py LandingCfg box_yaw
    travel=(0.05, 0.80),  # bfm_wm robot/t2.py LANDING_OVERRIDES travel
    sole_gap=0.02,  # bfm_wm src/landing.py LandingCfg sole_gap
    lag=2,  # 10 ms from bfm_wm robot/t2_measured.py, in 5 ms physics steps
)


@lru_cache(maxsize=None)
def load_t2() -> RobotModel:
    """Return the T2's planning model, read once per process from ``t2_31dof.yml``."""
    cfg_path = T2_31DOF_DIR / "t2_31dof.yml"
    block = load_yaml(str(cfg_path))["cutamp"]
    names = tuple(block["joint_order"])
    legs = [n for n in names if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))]
    arms = {side: [n for n in names if n.startswith(f"{side}_") and n not in legs] for side in SIDES}
    base = joint_span(names, [n for n in names if n.startswith("base_j_")])
    left_arm, right_arm = joint_span(names, arms["left"]), joint_span(names, arms["right"])
    taken = set(names[base]) | set(arms["left"]) | set(arms["right"])
    home = tuple(float(v) for v in block["home"])
    if len(home) != len(names):
        raise ValueError(f"{cfg_path.name}: {len(home)} home values for {len(names)} joints")
    posture = posture_path(cfg_path)
    return RobotModel(
        name="t2_31dof",
        cfg_path=cfg_path,
        asset_root=T2_31DOF_DIR,
        joint_names=names,
        base=base,
        body=joint_span(names, [n for n in names if n not in taken]),  # the waist and the legs
        legs=joint_span(names, legs),
        left_arm=left_arm,
        right_arm=right_arm,
        home=home,
        home_mid_x=float(block["home_mid_sole"][0]),
        home_sole_y=float(block["sole_y"]),
        support_link="stance",  # the stance link sits at the home mid-sole, on the floor
        sole_frames=tuple(block["sole_frames"]),
        sole_box=tuple(block["sole_box"]),
        step=T2_STEP,
        tool_frames=dict(block["tool_frames"]),
        hand_links={side: tuple(block["hand_links"][side]) for side in SIDES},
        finger_joints={side: tuple(block["finger_joints"][side]) for side in SIDES},
        fingers_open=tuple(block["fingers_open"]),
        fingers_closed=tuple(block["fingers_closed"]),
        head_joints=tuple(block["head_joints"]),
        foot_box=tuple(block["foot_box"]),
        hip_point=tuple(block["hip_point"]),
        hip_chain=tuple((name, tuple(xyz), tuple(axis)) for name, xyz, axis in block["hip_chain"]),
        hip_heights=tuple(block["hip_heights"]),
        sweep_volume={side: T2_31DOF_DIR / f"sweep_volume_{side}.json" for side in SIDES},
        pad_sweeps={side: tuple(tuple(tuple(p) for p in pad) for pad in block["pad_sweeps"][side]) for side in SIDES},
        mesh_root=Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser()
        / "robots" / "T2" / "T2_31dof_Revo2Hand",
        posture_weights=read_human_posture(posture, names, (left_arm, right_arm)),
        posture_cut=checked_posture_cut(posture),
        comfort=read_comfort(posture),
        deepest_bow=read_deepest_bow(posture),
        reaches=T2_31DOF_DIR / "human_reaches.npz",  # built by python -m builders.posture_lookup.build asset
    )

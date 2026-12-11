"""The Booster T2's planning model, ``load_t2()``: a :class:`~cutamp.robots.model.RobotModel` read from the ``cutamp``
block that ``builders/robot_model/build_t2.py`` writes into ``t2_31dof.yml``, the one place a T2 fact is
written. Only its name, the files it is read from and the facts below are this module's own.

The T2 steps as the T1 does: its model carries its stepping facts (``T2_STEP``). No policy's envelope cuts its limits.
"""

import math
import os
from functools import lru_cache
from pathlib import Path

from curobo.config_io import load_yaml

from cutamp.robots.envelope import Envelope
from cutamp.robots.model import (
    RobotModel,
    StepFacts,
    Support,
    joint_span,
    checked_posture_cut,
    read_comfort,
    read_deepest_bow,
    read_human_posture,
)

T2_31DOF_DIR = Path(__file__).parent / "assets" / "t2_31dof"
SIDES = ("left", "right")

#: The T2's stepping facts (its model's ``step``). The command ranges are the box bfm_wm's T2 step controller draws
#: its free commands from in training (bfm_wm e5b476a), but for the turn toes-out. That box is not what the controller
#: can do: half its step training follows the motion clips' own steps, unfiltered (their turns reach 80 degrees at the
#: 95th percentile). A turn is the angle between the feet after the step.
#: Toes-out runs to 100 degrees, where the step tests stop passing from standing (the box's edge is 50). Against
#: bfm_wm's simulator, on 2,048 chains of 3 to 4 legal steps, the step model predicts a step's landing to 2.4 cm at
#: the 95th percentile for turns of 30 to 50 degrees and to 2.9-3.4 cm for 50 to 100 degrees, with no fall; the 12
#: sweep scenes all plan, 8 % sooner than with toes-out at 50 over two seeds.
#: Toes-in stays at the box's 20 degrees: past it the stance is pigeon-toed, and allowed to 50 the sweep scenes
#: planned no sooner (two seeds each).
T2_STEP = StepFacts(
    # builders/step_model/export.py --robot t2, of the checkpoint land_now_s1/ckpt_004000.pt
    # (models/t2_landing/README.md); it takes a command on its first tick
    bundle=Path(__file__).resolve().parents[2] / "models" / "t2_landing" / "landing-land-now-s1.pt",
    step_set=T2_31DOF_DIR / "step_set.npz",  # python -m builders.step_set.step_set --robot t2
    step_region=T2_31DOF_DIR / "step_region.npz",  # python -m builders.step_set.step_region --robot t2
    # python -m builders.reach_map.reach_map build --robot t2 --map <this file> (without --map it writes under data/)
    reach_map=T2_31DOF_DIR / "t2-nominal-hand-map.npz",
    x_max=0.43,  # bfm_wm robot/t2.py LANDING_OVERRIDES box_x
    y_range=(0.12, 0.58),  # bfm_wm robot/t2.py LANDING_OVERRIDES box_y
    yaw_range=(math.radians(-20.0), math.radians(100.0)),  # toes-in: bfm_wm src/landing.py LandingCfg box_yaw; toes-out: above
    travel=(0.05, 0.80),  # bfm_wm robot/t2.py LANDING_OVERRIDES travel
    sole_gap=0.02,  # bfm_wm src/landing.py LandingCfg sole_gap (no T2 override)
    lag=2,  # 10 ms, measured on a real T2 (bfm_wm robot/t2_measured.py), in 5 ms physics steps (bfm_wm src/env.py)
)


@lru_cache(maxsize=None)
def load_t2() -> RobotModel:
    """The T2's model, read once a process when first asked for: cuRobo's joint order and home, the sole frames and
    boxes, the hands, head and hips as the generator wrote them; each hand's GraspGenX description; and the meshes in
    a booster_assets checkout (``$BOOSTER_ASSETS``, else ``~/booster_assets``), which only the viewer reads."""
    cfg_path = T2_31DOF_DIR / "t2_31dof.yml"
    block = load_yaml(str(cfg_path))["cutamp"]
    names = tuple(block["joint_order"])
    legs = [n for n in names if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))]
    arms = {side: [n for n in names if n.startswith(f"{side}_") and n not in legs] for side in SIDES}
    base = joint_span(names, [n for n in names if n.startswith("base_j_")])
    taken = set(names[base]) | set(arms["left"]) | set(arms["right"])
    home = tuple(float(v) for v in block["home"])
    if len(home) != len(names):
        raise ValueError(f"{cfg_path.name}: {len(home)} home values for {len(names)} joints")
    hand_links = {side: tuple(block["hand_links"][side]) for side in SIDES}
    return RobotModel(
        name="t2_31dof",
        cfg_path=cfg_path,
        asset_root=T2_31DOF_DIR,
        joint_names=names,
        base=base,
        body=joint_span(names, [n for n in names if n not in taken]),  # the waist and the legs
        legs=joint_span(names, legs),
        left_arm=joint_span(names, arms["left"]),
        right_arm=joint_span(names, arms["right"]),
        home=home,
        support=Support("stance"),  # the stance link sits at the home mid-sole, on the floor
        sole_frames=tuple(block["sole_frames"]),
        sole_box=tuple(block["sole_box"]),
        envelope=Envelope("none", {}),
        robot="t2",
        step=T2_STEP,
        tool_frames=dict(block["tool_frames"]),
        hand_links=hand_links,
        hand_sphere_links=hand_links,  # the fingers are locked, so every hand link is rigid in the tool frame
        finger_joints={side: tuple(block["finger_joints"][side]) for side in SIDES},
        fingers_open=tuple(block["fingers_open"]),
        fingers_closed=tuple(block["fingers_closed"]),
        head_joints=tuple(block["head_joints"]),
        foot_box=tuple(block["foot_box"]),
        hip_point=tuple(block["hip_point"]),
        hip_chain=tuple((name, tuple(xyz), tuple(axis)) for name, xyz, axis in block["hip_chain"]),
        hip_heights=tuple(block["hip_heights"]),
        sweep_volume={side: T2_31DOF_DIR / f"sweep_volume_{side}.json" for side in SIDES},  # one per hand
        pad_sweeps={side: tuple(tuple(tuple(p) for p in pad) for pad in block["pad_sweeps"][side]) for side in SIDES},
        mesh_root=Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser()
        / "robots" / "T2" / "T2_31dof_Revo2Hand",
        posture_weights=read_human_posture(cfg_path.parent / "human_posture.json", names,
                                           (joint_span(names, arms["left"]), joint_span(names, arms["right"]))),
        posture_cut=checked_posture_cut(cfg_path.parent / "human_posture.json", "t2"),
        comfort=read_comfort(cfg_path.parent / "human_posture.json"),
        deepest_bow=read_deepest_bow(cfg_path.parent / "human_posture.json"),
    )

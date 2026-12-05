"""
T1 Robot Module: the Booster T1's planning model
================================================================================

The planning model of the Booster T1, ``T1`` (a :class:`~cutamp.robots.model.RobotModel`): bfm_wm's
pinned 33-DOF T1
(``assets/t1_29dof``), its legs on six massless base joints whose limits are the legs' reach, standing
on the home stance, its limits cut to route A's envelope (``assets/envelopes``). The 21-DOF simplified
model the paper's ablation arms ran on lives on branch ``ablation-baseline``.

Consumers read names, slices, home and the support region from ``world.model``.

The head (2 DOF) and grippers (4+4 DOF) are construction-time lock_joints in
``t1_29dof.yml``. Both arms expose tool frames ``left_base_link`` and
``right_base_link``.
"""

import logging
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

from curobo.config_io import load_yaml

from cutamp.robots.envelope import load_envelope
from cutamp.robots.model import (  # noqa: F401 (hip_height, hip_height_percent: re-exported)
    RobotModel,
    StepFacts,
    Support,
    joint_span,
    checked_posture_cut,
    read_comfort,
    read_human_posture,
    hip_height,
    hip_height_percent,
    tool_from_ee,
    tool_link_spheres,
    trunk_pose_from_q,
)

_log = logging.getLogger(__name__)

# =============================================================================
# Arms, tool frames and grippers
# =============================================================================

LEFT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw", "Left_Wrist_Pitch",
    "Left_Wrist_Yaw", "Left_Hand_Roll",
)
RIGHT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Right_Wrist_Pitch",
    "Right_Wrist_Yaw", "Right_Hand_Roll",
)

LEFT_TOOL_FRAME = "left_base_link"
RIGHT_TOOL_FRAME = "right_base_link"
TOOL_FRAMES: Tuple[str, str] = (LEFT_TOOL_FRAME, RIGHT_TOOL_FRAME)
TOOL_FRAME_FOR_ARM: Dict[str, str] = {"left": LEFT_TOOL_FRAME, "right": RIGHT_TOOL_FRAME}

# Gripper (4-bar parallel linkage): 4 joints, 1 effective DOF.
GRIPPER_OPEN: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
GRIPPER_CLOSED: Tuple[float, ...] = (1.0, -1.0, -1.0, 1.0)
# Each hand's four gripper joints, in GRIPPER_OPEN's and GRIPPER_CLOSED's order (t1_planner.urdf names them so).
GRIPPER_JOINT_NAMES: Dict[str, Tuple[str, ...]] = {
    side: tuple(f"{side}_{link}" for link in ("Link1", "Link11", "Link2", "Link22")) for side in ("left", "right")
}

# =============================================================================
# Planning models
# =============================================================================

T1_29DOF_DIR = Path(__file__).parent / "assets" / "t1_29dof"
SWEEP_VOLUME_PATH = Path(__file__).parent / "assets" / "t1_description" / "graspgenx" / "sweep_volume.json"

#: The point midway between the two hip pitch joints, in the Trunk frame: the Waist joint's origin in the planner
#: URDF. The hips sit 0.106 m to either side of it and the Waist turns about a vertical axis through it, so the point
#: does not move with the Waist.
HIP_POINT_IN_TRUNK = (0.0625, 0.0, -0.1155)
#: That point's height over the soles, metres: upright (the model's home), and in the deepest squat the legs reach
#: with the soles flat (the knees at their upper limit, the ankle pitch at the value that lowers the hips most).
#: tests/test_functional_stability.py recomputes both.
HIP_HEIGHT_UPRIGHT, HIP_HEIGHT_DEEPEST = 0.5635, 0.2811

#: The T1's stepping facts. The command ranges, its step range, are the box of bfm_wm's src/landing.py ``LandingCfg``
#: (``box_x``, ``box_y``, ``box_yaw``, ``travel``, ``sole_gap``).
T1_STEP = StepFacts(
    bundle=Path(__file__).resolve().parents[2] / "models" / "t1_landing" / "landing-seed3.pt",
    step_set=T1_29DOF_DIR / "step_set.npz",  # cutamp/scripts/build_step_set.py --robot t1
    step_region=T1_29DOF_DIR / "step_region.npz",  # cutamp/scripts/build_step_region.py --robot t1
    # cutamp/scripts/build_reach_map.py build --robot t1 --map <this file> (without --map it writes under data/)
    reach_map=T1_29DOF_DIR / "t1-nominal-hand-map.npz",
    x_max=0.33,
    y_range=(0.14, 0.48),
    yaw_range=(math.radians(-20.0), math.radians(50.0)),
    travel=(0.05, 0.60),
    sole_gap=0.02,
    lag=2,
)


def _foot_box(urdf_path: Path) -> Tuple[float, float, float]:
    """``left_foot_link``'s collision box in ``urdf_path``, full sizes, metres (the right foot's is its mirror)."""
    for link in ET.parse(str(urdf_path)).getroot().findall("link"):
        if link.get("name") == "left_foot_link":
            return tuple(float(v) for v in link.find("collision").find("geometry").find("box").get("size").split())
    raise ValueError(f"{urdf_path.name} has no left_foot_link")


def _load_t1() -> RobotModel:
    """The T1 model, from the ``cutamp`` block that build_planner_model.py writes into
    t1_29dof.yml: cuRobo's joint order for that file's tool frames, home (bfm_wm's default_q, on the base pose
    that stands the soles flat on the floor) and the sole geometry; and the T1's hand, head, foot and hip facts."""
    cfg_path = T1_29DOF_DIR / "t1_29dof.yml"
    block = load_yaml(str(cfg_path))["cutamp"]
    names = tuple(block["joint_order"])
    base = joint_span(names, [n for n in names if n.startswith("base_j_")])
    left_arm, right_arm = joint_span(names, LEFT_ARM_JOINT_NAMES), joint_span(names, RIGHT_ARM_JOINT_NAMES)
    taken = set(names[base] + names[left_arm] + names[right_arm])
    body = joint_span(names, [n for n in names if n not in taken])
    legs = joint_span(names, [n for n in names if any(k in n for k in ("_Hip_", "_Knee_", "_Ankle_"))])
    if (base, left_arm, right_arm, body) != (slice(0, 6), slice(6, 13), slice(13, 20), slice(20, 33)):
        raise ValueError(f"{cfg_path.name}: base, arms and body moved in the joint order {names}")
    home = tuple(float(v) for v in block["home"])
    if len(home) != len(names):
        raise ValueError(f"{cfg_path.name}: {len(home)} home values for {len(names)} joints")
    return RobotModel(
        name="t1_29dof",
        cfg_path=cfg_path,
        asset_root=T1_29DOF_DIR,
        joint_names=names,
        base=base,
        body=body,
        legs=legs,
        left_arm=left_arm,
        right_arm=right_arm,
        home=home,
        # The stance link sits at the home mid-sole, on the floor.
        support=Support("stance"),
        sole_frames=("left_sole_link", "right_sole_link"),
        sole_box=tuple(block["sole_box"]),
        envelope=load_envelope("route_a_start"),  # by name: route A has no checkpoint to pick it by
        robot="t1",
        step=T1_STEP,
        tool_frames=TOOL_FRAME_FOR_ARM,
        # Each hand's own links: the palm (the tool frame), the hand link it is fixed to and the four finger links.
        hand_links={side: (f"{side}_base_link", f"{side}_hand_link",
                           *(f"{side}_{link}" for link in ("Link1", "Link11", "Link2", "Link22")))
                    for side in ("left", "right")},
        # The hand link's spheres and the wrist's (AL6 / AR6): Hand_Roll moves the wrist sphere less than 2 mm in the
        # tool frame across its range, so the set is taken as rigid there (TAMPWorld.hand_spheres).
        hand_sphere_links={"left": ("left_hand_link", "AL6"), "right": ("right_hand_link", "AR6")},
        finger_joints=GRIPPER_JOINT_NAMES,
        fingers_open=GRIPPER_OPEN,
        fingers_closed=GRIPPER_CLOSED,
        head_joints=("AAHead_yaw", "Head_pitch"),  # the URDF's yaw and pitch joints, locked in t1_29dof.yml
        foot_box=_foot_box(T1_29DOF_DIR / "t1_planner.urdf"),
        hip_point=HIP_POINT_IN_TRUNK,
        hip_chain=(),  # the hip point is fixed in the Trunk
        hip_heights=(HIP_HEIGHT_UPRIGHT, HIP_HEIGHT_DEEPEST),
        sweep_volume={"left": SWEEP_VOLUME_PATH, "right": SWEEP_VOLUME_PATH},  # the two grippers are alike
        pad_sweeps=None,
        mesh_root=T1_29DOF_DIR,
        posture_weights=read_human_posture(cfg_path.parent / "human_posture.json", names, (left_arm, right_arm)),
        posture_cut=checked_posture_cut(cfg_path.parent / "human_posture.json", "t1"),
        comfort=read_comfort(cfg_path.parent / "human_posture.json"),
    )


T1 = _load_t1()

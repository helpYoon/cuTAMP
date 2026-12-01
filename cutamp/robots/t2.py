"""The Booster T2's planning model, ``load_t2()``: a :class:`~cutamp.robots.model.RobotModel` read from the ``cutamp``
block that ``assets/t2_31dof/build_planner_model.py`` writes into ``t2_31dof.yml``, the one place a T2 fact is
written. Only its name, the files it is read from and the facts below are this module's own.

The T2 plans standing: it has no step set, reach map or trained stepping model (``can_step`` False), and no policy's
envelope cuts its limits.
"""

import os
from functools import lru_cache
from pathlib import Path

from curobo.config_io import load_yaml

from cutamp.robots.envelope import Envelope
from cutamp.robots.model import RobotModel, Support, _span, checked_posture_cut, read_human_posture

T2_31DOF_DIR = Path(__file__).parent / "assets" / "t2_31dof"
SIDES = ("left", "right")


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
    base = _span(names, [n for n in names if n.startswith("base_j_")])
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
        body=_span(names, [n for n in names if n not in taken]),  # the waist and the legs
        legs=_span(names, legs),
        left_arm=_span(names, arms["left"]),
        right_arm=_span(names, arms["right"]),
        home=home,
        support=Support("stance"),  # the stance link sits at the home mid-sole, on the floor
        sole_frames=tuple(block["sole_frames"]),
        sole_box=tuple(block["sole_box"]),
        envelope=Envelope("none", {}),
        robot="t2",
        can_step=False,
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
                                           (_span(names, arms["left"]), _span(names, arms["right"]))),
        posture_cut=checked_posture_cut(cfg_path.parent / "human_posture.json", "t2"),
    )

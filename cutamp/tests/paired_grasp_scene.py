"""Reproduce a matched grasp, registered standing state and low manipulation scene."""

import json
from pathlib import Path

import torch
from curobo.scene import Cuboid
from curobo.types import DeviceCfg

from cutamp import algorithm
from cutamp.problem import TAMPEnvironment
from cutamp.sampling.grasps import GraspSet
from cutamp.robots import REAL_LEGS
from cutamp.robots.model import tool_from_ee
from cutamp.domain.t1_domain import all_t1_fluents
from cutamp.utils.common import mat4x4_to_grasp_7dof

FIXTURE = Path(__file__).parent / "fixtures/t1_paired_grasps.json"
ROOT = Path(__file__).resolve().parents[2]


def paired_setup(label, monkeypatch):
    """Pick the part off the floor and place it on the pad, from the synthetic standing start; the planner's grasp
    generator returns the label's grasp."""
    dc = DeviceCfg()
    inp = json.loads(FIXTURE.read_text())
    ws = dc.to_device(inp["world_object"])
    world_wrist = ws @ dc.to_device(inp["object_to_wrist"][label])
    ws = ws.clone()
    ws[2, 3] = 0.0365  # shipped scenes give the 5 mm object spheres 1 mm floor clearance
    xyz = ws[:3, 3].tolist()
    part = Cuboid(name="part", pose=xyz + [1.0, 0, 0, 0], dims=[0.075, 0.015, 0.061])
    floor = Cuboid(name="floor", pose=[0.0, 0.0, -0.101, 1.0, 0, 0, 0], dims=[3.0, 3.0, 0.20])
    # A destination patch is a surface label; its top coincides with the floor.
    dest = [xyz[0] - 0.03, xyz[1] + 0.025, xyz[2] + 0.001, 0]
    patch = Cuboid(name="pad", pose=[*dest[:2], -0.005, 1.0, 0, 0, 0], dims=[0.19, 0.11, 0.010])
    goal = next(f for f in all_t1_fluents if f.name == "On")
    env = TAMPEnvironment(
        "paired_ground_pick",
        [part],
        [floor, patch],
        {"Movable": [part], "Surface": [patch]},
        frozenset([goal.ground("part", "pad")]),
        robot_start="synthetic_standing",
    )
    obj_grasp = torch.linalg.inv(ws) @ world_wrist @ torch.linalg.inv(tool_from_ee(REAL_LEGS, dc)["left_base_link"])
    grasps = GraspSet(mat4x4_to_grasp_7dof(obj_grasp)[None], dc.to_device([1.0]))
    monkeypatch.setattr(algorithm, "grasp_sets", lambda objs, device, **kw: {"part": grasps})
    monkeypatch.setattr(algorithm, "start_sampler_load", lambda: None)
    return env

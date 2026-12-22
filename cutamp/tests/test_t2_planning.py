"""End-to-end tests of the viewer, the saved plan, and full planning runs on the blocks scene."""

import copy
import dataclasses
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import cutamp.algorithm as alg
import cutamp.motion.motion_solver as ms
from cutamp.config import TAMPConfiguration
from cutamp.optimization.objective.balance import hand_poses, soles_planted
from cutamp.robots.curobo import model_frames
from cutamp.tests.conftest import (
    actuated,
    column_poses,
    default_checker,
    default_reducer,
    first_schedules,
    left_pick,
    logged_poses,
    needs_cuda,
    needs_graspgenx,
    record,
    yourdfpy_float,
)
from cutamp.utils.common import transform_spheres
from cutamp.utils.shapes import sample_greedy_surface_spheres

#: The Revo2 hand's six driven joint values, open for planning and closed for grasping.
OPEN_CLAMP = (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
CLOSED_CLAMP = (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)


@yourdfpy_float
def test_the_viewer_runs_without_booster_assets(tmp_path, caplog):
    # Without Booster's meshes the viewer warns once, naming the folder, and still shows the robot's frames.
    from cutamp.robots import load_rerun, load_t2

    model = dataclasses.replace(load_t2(), mesh_root=tmp_path / "no-booster-assets")
    robot = record(tmp_path / "viewer.rrd", lambda: load_rerun(model))
    assert caplog.text.count("no-booster-assets") == 1 and "meshes" in caplog.text
    home = torch.tensor(model.home, dtype=torch.float64)
    assert "t2" in robot.get_rr_columns(torch.stack([home, home]), head=torch.zeros(2, 2))


@needs_cuda
@yourdfpy_float
def test_rerun_robot_t2(tmp_path):
    # The viewer's trunk pose, palms and joint values match cuRobo's FK at a tilted, shifted conf.
    import roma
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import DeviceCfg, JointState
    from cutamp.robots import curobo_cfg, load_rerun, load_t2

    model = load_t2()
    names = list(model.joint_names)
    q = torch.tensor(model.home, dtype=torch.float64)
    base = {"base_j_x": 0.05, "base_j_y": -0.03, "base_j_z": -0.02, "base_j_pitch": 0.4, "base_j_roll": -0.3,
            "base_j_yaw": 0.6}
    assert sorted(base) == sorted(names[model.base])
    for joint, delta in base.items():
        q[names.index(joint)] += delta
    others = [i for i, n in enumerate(names) if n not in base]
    q[others] += 0.01 * torch.arange(1, len(others) + 1, dtype=q.dtype)  # every other joint a distinct value

    path = tmp_path / "viewer.rrd"
    robot = record(path, lambda: load_rerun(model, load_mesh=False),
                   lambda r: r.set_grippers(left="closed", right="open"),
                   lambda r: r.set_joint_positions(q.tolist()))
    for wrong in (q.tolist()[:-1], q.tolist() + list(CLOSED_CLAMP)):
        with pytest.raises(ValueError, match="35 joints"):
            robot.set_joint_positions(wrong)

    frames = ["trunk", "left_base_link", "right_base_link"]  # the trunk and the two palms
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(copy.deepcopy(curobo_cfg(model)), tool_frames=frames,
                                                        device_cfg=DeviceCfg()))
    q_kin = q[[names.index(n) for n in kin.joint_names]].float().to(kin.device_cfg.device)
    ks = kin.compute_kinematics(JointState.from_position(q_kin[None]))
    fk = {f: ks.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(4, 4).double().cpu().numpy()
          for f in frames}

    root = logged_poses(path, "t2")[-1]
    np.testing.assert_allclose(root, fk["trunk"], rtol=0, atol=1e-5)
    angle = {axis: q[names.index(joint)].item() for axis, joint in
             (("Y", "base_j_pitch"), ("X", "base_j_roll"), ("Z", "base_j_yaw"))}
    for order in ("XYZ", "XZY", "YZX", "ZXY", "ZYX"):  # the other orders of the same three rotations
        wrong = roma.euler_to_rotmat(order, torch.tensor([angle[a] for a in order], dtype=torch.float64))
        assert np.abs(wrong.numpy() - fk["trunk"][:3, :3]).max() > 0.05, order

    cfg = dict(zip(robot.urdf.actuated_joint_names, robot.urdf.cfg))
    want = {**{names[i]: q[i].item() for i in others}, **dict(zip(model.finger_joints["left"], CLOSED_CLAMP)),
            **dict(zip(model.finger_joints["right"], OPEN_CLAMP)), "aa_head_yaw_joint": 0.0, "head_pitch_joint": 0.0}
    assert sorted(cfg) == sorted(want)
    for joint, value in want.items():
        assert cfg[joint] == pytest.approx(value, abs=1e-9), joint
    for palm in frames[1:]:
        np.testing.assert_allclose(root @ robot.urdf.get_transform(palm), fk[palm], rtol=0, atol=1e-5, err_msg=palm)

    home = torch.tensor(model.home, dtype=torch.float64)
    columns = robot.get_rr_columns(torch.stack([home, q]), head=torch.zeros(2, 2))
    np.testing.assert_allclose(column_poses(columns["t2"])[1], fk["trunk"], rtol=0, atol=1e-5)


def test_the_saved_plan_carries_the_hand_shapes():
    # The saved plan records the hand shapes and each segment's float32 frames in the heading and model joints.
    from curobo.types import JointState
    from cutamp.robots import load_t2
    from cutamp.robots.model import HEADING_JOINT
    from cutamp.utils.plan_processor import raw_motion_plan

    model = load_t2()
    names = list(model.joint_names)[::-1] + list(model.head_joints)  # the model's joints reversed, then the head's

    def frames(n, start):
        x = start + torch.arange(n * len(names), dtype=torch.float32).reshape(1, n, len(names))
        return JointState(position=x, velocity=x + 1000, acceleration=x + 2000, joint_names=names)

    plan = [{"dt": 0.025, "arm": "left", "op_idx": 1, "phase": "insert", "gripper": "close", "plan": frames(4, 0.0),
             "heading": 0.0, "held_objs": {}, "head": torch.zeros(4, 2)},
            {"dt": 0.025, "arm": None, "op_idx": 2, "phase": "retract", "gripper": None, "plan": frames(6, 1e4),
             "heading": 1.25, "held_objs": {}, "head": torch.ones(6, 2)}]
    raw = raw_motion_plan(plan, model)
    assert (raw["schema_version"], raw["model"]) == ("stage4-raw", "t2_31dof")
    assert raw["joint_names"] == [HEADING_JOINT, *model.joint_names] and len(raw["segments"]) == len(plan)
    assert raw["hand_shapes"]["open"] == [1.57, 0.0, 0.35, 0.35, 0.35, 0.35]
    assert raw["hand_shapes"]["closed"] == [1.57, 0.72, 0.81, 0.81, 0.81, 0.81]
    assert raw["hand_shapes"]["joint_names"]["left"][0] == "left_thumb_metacarpal_joint"
    cols = [names.index(n) for n in model.joint_names]
    tags = ("arm", "dt", "op_idx", "phase", "gripper")
    for seg, entry in zip(raw["segments"], plan):
        assert set(seg) == {*tags, "position", "velocity", "acceleration", "head"}
        assert [seg[key] for key in tags] == [entry[key] for key in tags]
        np.testing.assert_array_equal(seg["head"], entry["head"].numpy())
        np.testing.assert_array_equal(seg["position"][:, 0], np.float32(entry["heading"]))
        for key in ("position", "velocity", "acceleration"):
            assert seg[key].dtype == np.float32
            np.testing.assert_array_equal(seg[key][:, 1:], getattr(entry["plan"], key)[0][:, cols].numpy())
        assert not seg["velocity"][:, 0].any() and not seg["acceleration"][:, 0].any()


def _arm_segments(world, plan):
    """Yields ``(k, entry, q, pos, rot)`` for each arm segment of ``plan``, with each sole's pose error against its
    stance."""
    from cutamp.optimization.objective.balance import fk_state
    from cutamp.utils.common import curobo_pose_error

    def soles(q, heading):
        state = fk_state(world, q, heading=heading)
        return torch.stack([state.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix()
                            for f in world.model.sole_frames], dim=1)  # [T, 2, 4, 4]

    stance = world.stance_soles
    for k, entry in enumerate(plan):
        q = model_frames(world.model, entry["plan"]).position
        if "step" in entry:
            end = soles(q[-1:], entry["heading"])[0]
            yaw = torch.atan2(end[:, 1, 0], end[:, 0, 0])
            stance = torch.eye(4, dtype=end.dtype, device=end.device).repeat(2, 1, 1)
            stance[:, :2, :2] = torch.stack((torch.stack((yaw.cos(), -yaw.sin()), -1),
                                             torch.stack((yaw.sin(), yaw.cos()), -1)), -2)
            stance[:, :2, 3] = end[:, :2, 3]
            continue
        at = soles(q, entry["heading"])
        yield (k, entry, q, *curobo_pose_error(at, stance.expand_as(at)))


@needs_cuda
@needs_graspgenx
def test_t2_picks_a_block_from_the_floor(tmp_path, monkeypatch):
    # A left-hand pick of a block from the floor plans, and every arm segment passes the motion checks.
    from cutamp.problem.utils import get_env_dir, load_env
    seen, solve = {}, ms.solve_curobo

    def solve_spy(plan_info, particle, world, *args, **kwargs):
        seen["motion"] = kwargs["step_motion"]  # keeps the last call's motion, the one that passed
        return solve(plan_info, particle, world, *args, **kwargs)

    monkeypatch.setattr(ms, "solve_curobo", solve_spy)
    env = left_pick(load_env(str(Path(get_env_dir()) / "blocks.yml")))
    assert all(obj.pose[2] < 0.1 for obj in env.movables)  # on the floor
    cfg = TAMPConfiguration(curobo_plan=True, num_particles=64, max_loop_dur=120, enable_visualizer=False,
                            cuda_graphs=False, experiment_root=str(tmp_path))
    first_schedules(monkeypatch, 1)
    torch.manual_seed(0)
    plan, n, metrics = alg.run_cutamp(env, cfg, default_reducer(), default_checker(), experiment_id="t2-floor-pick")
    assert plan is not None and metrics["status"] == "model_predicted_motion", metrics.get("motion_plan_failures")
    assert n > 0
    print(f"T2 floor pick: {metrics['total_steps']} step(s), skeleton {metrics['final_plan_skeleton']}")
    assert metrics["traj_com_min_margin"] >= 0 and metrics["traj_zmp_min_margin"] >= 0
    # No posture of the plan leans back past the IK projection's limit.
    from cutamp.optimization.ik.projection import GN_LEAN_BACK

    lean = metrics["forward_lean_rad"]
    assert min(lean) >= -GN_LEAN_BACK, [round(math.degrees(x), 1) for x in lean]
    # Each arm segment is read on the planner's own world at its stance's heading.
    motion = seen["motion"]
    world = motion.neutral_world
    torques = world.segment_torques
    lower, upper = motion.world.kinematics.get_joint_limits().position
    for k, entry, q, pos, rot in _arm_segments(world, plan):
        assert bool(soles_planted(pos, rot).all()), (k, float(pos.max()), float(rot.max()))
        assert entry["heading"] == motion.heading
        assert bool(((q >= lower - 1e-6) & (q <= upper + 1e-6)).all()), k  # the motion stage's joint-limit check
        excess = (torques(entry["plan"], heading=entry["heading"]).abs() - torques.effort).amax(0)
        assert float(excess.max()) <= 0.0, (k, world.model.joint_names[int(excess.argmax())], float(excess.max()))
        speed = (model_frames(world.model, entry["plan"]).velocity.abs() / torques.velocity)[:, actuated(world)]
        assert float(speed.max()) <= 1.0, (k, float(speed.max()))
        if entry["phase"] in ("insert", "lift", "back_out"):  # still on its line from its first frame to its conf
            palm = hand_poses(world, q, entry["arm"], heading=entry["heading"])[:, :3, 3]
            ms.check_line(palm, palm[0], palm[-1])


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_t2_plans_the_blocks_scene_from_the_command_line(tmp_path, monkeypatch):
    # The command line plans the blocks scene's own two-block, two-hand goal, and the plan passes its audit.
    import cutamp.scripts.run_cutamp as rc
    seen, run, solve = {}, rc.run_cutamp, ms.solve_curobo

    def solve_spy(plan_info, particle, world, *args, **kwargs):
        seen["motion"] = kwargs["step_motion"]  # keeps the last call's motion, the one that passed
        return solve(plan_info, particle, world, *args, **kwargs)

    monkeypatch.setattr(rc, "run_cutamp", lambda *a, **kw: seen.setdefault("run", run(*a, **kw)))
    monkeypatch.setattr(ms, "solve_curobo", solve_spy)
    monkeypatch.setattr(sys, "argv", ["run_cutamp", "--env", "blocks", "--surface_height", "0.75",
                                      "--seed", "0", "--disable_visualizer", "--experiment_root", str(tmp_path),
                                      "--experiment_id", "t2_blocks", "--save_plan", "auto"])
    rc.entrypoint()                                          # the scene's own goal
    plan, _, metrics = seen["run"]
    assert metrics["found_solution"] and metrics["motion_plan_success"], metrics.get("motion_plan_failures")
    # The blocks on the table are in comfort from where the robot stands, so it takes no step.
    assert metrics["status"] == "model_predicted_motion" and metrics["total_steps"] == 0
    skeleton = metrics["final_plan_skeleton"]
    picks = sorted(op.split("(")[0] + ":" + op.split("(")[1].split(",")[0] for op in skeleton if "Pick" in op)
    assert [p.split(":")[0] for p in picks] == ["LeftPick", "RightPick"], picks  # one pick by each hand,
    assert {p.split(":")[1] for p in picks} == {"block2", "block3"}, picks       # the two blocks between them
    assert sum("Place" in op for op in skeleton) == 2 and len(plan) == 16
    assert metrics["traj_com_min_margin"] >= 0 and metrics["traj_zmp_min_margin"] >= 0
    world = seen["motion"].neutral_world  # each segment is read on the planner's own world, at its own heading
    torques = world.segment_torques
    # Every arm segment: both soles planted, every torque within its effort, every speed within its limit.
    for k, entry, _, pos, rot in _arm_segments(world, plan):
        assert bool(soles_planted(pos, rot).all()), (k, float(pos.max()), float(rot.max()))
        excess = (torques(entry["plan"], heading=entry["heading"]).abs() - torques.effort).amax(0)
        assert float(excess.max()) <= 0.0, (k, world.model.joint_names[int(excess.argmax())], float(excess.max()))
        speed = (model_frames(world.model, entry["plan"]).velocity.abs() / torques.velocity)[:, actuated(world)]
        assert float(speed.max()) <= 1.0, (k, float(speed.max()))
    # From its lift to its insert, a carried block's whole surface spheres stay off the scene.
    for k, entry in enumerate(plan):
        for name, poses in entry["held_objs"].values() if entry["phase"] not in ("lift", "insert") else ():
            spheres = transform_spheres(sample_greedy_surface_spheres(world.get_object(name)).to(poses), poses)
            depth = float(world.collision_fn(spheres[None].contiguous()).max())
            assert depth == 0, f"{name} is {1000 * depth:.1f} mm into the scene in segment {k}, {entry['phase']}"
    with open(tmp_path / "t2_blocks" / "motion_plan.pkl", "rb") as f:
        raw = pickle.load(f)
    assert (raw["model"], len(raw["joint_names"]), len(raw["segments"])) == ("t2_31dof", 36, 16)
    assert raw["hand_shapes"]["closed"] == list(CLOSED_CLAMP)
    for seg in raw["segments"]:  # each straight segment still on its line from its first frame to its conf
        if seg["phase"] in ("insert", "lift", "back_out"):
            q = torch.as_tensor(seg["position"], device=world.device)
            palm = hand_poses(world, q[:, 1:], seg["arm"], heading=float(q[0, 0]))[:, :3, 3]
            ms.check_line(palm, palm[0], palm[-1])

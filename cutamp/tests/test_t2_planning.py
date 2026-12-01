"""The T2 end to end: the viewer shows the run's robot, the saved plan carries its hand's shapes, and through
``run_cutamp`` the T2 picks a block standing, opens no T1 file, has no plan for a target out of standing reach, and
plans the blocks scene's own two-block, two-hand task from the command line.
Each ``run_cutamp`` call builds its own planning world, so no test here holds a module-scoped world: two at once run a
24 GiB card out of memory."""

import copy
import dataclasses
import gc
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import cutamp.algorithm as alg
import cutamp.motion.motion_solver as ms
from cutamp.config import TAMPConfiguration
from cutamp.domain.t1_domain import all_t1_fluents
from cutamp.optimization.objective.balance import hand_poses, soles_planted
from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.task_planning import landing_options
from cutamp.tests.conftest import first_schedules, needs_cuda, needs_graspgenx
from cutamp.tests.t2_scene import _boom, t2_blocks_env
from cutamp.tests.test_motion_anchor import _sole_errors
from cutamp.tests.test_real_legs_motion import _actuated
from cutamp.tests.test_t1_robot_module import _column_poses, _logged_poses, _record, yourdfpy_float

#: The Revo2 hand's two shapes, each hand's six driven joints (thumb turn, thumb curl, the four fingers' curl): the
#: open clamp it plans with and the closed one it grasps with (the design's "The hand").
OPEN_CLAMP = (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
CLOSED_CLAMP = (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)


@yourdfpy_float
def test_the_viewer_runs_without_booster_assets(tmp_path, caplog):
    # Booster's meshes are not in the repository. Without them the viewer warns once, naming the folder it looked in,
    # and still shows the robot's frames under the robot's own entity.
    from cutamp.robots import load_model, load_rerun

    model = dataclasses.replace(load_model("t2"), mesh_root=tmp_path / "no-booster-assets")
    robot = _record(tmp_path / "viewer.rrd", lambda: load_rerun(model))
    assert caplog.text.count("no-booster-assets") == 1 and "meshes" in caplog.text
    home = torch.tensor(model.home, dtype=torch.float64)
    assert "t2" in robot.get_rr_columns(torch.stack([home, home]), head=torch.zeros(2, 2))


@needs_cuda
@yourdfpy_float
def test_rerun_robot_t2(tmp_path):
    # test_rerun_robot_real_legs on the T2. The "t2" entity's pose is cuRobo's trunk pose at a tilted, shifted conf,
    # and both palms land where cuRobo puts them. Every actuated URDF joint gets a value by name: the model's from q,
    # the head's two at their locked 0, each hand's six driven finger joints from its shape (the coupled ones follow
    # by the URDF). A conf takes exactly the model's joints. The trajectory path (get_rr_columns) logs the same root.
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import DeviceCfg, JointState
    from cutamp.robots import curobo_cfg, load_model, load_rerun

    model = load_model("t2")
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
    robot = _record(path, lambda: load_rerun(model, load_mesh=False),
                    lambda r: r.set_grippers(left="closed", right="open"),
                    lambda r: r.set_joint_positions(q.tolist()))
    with pytest.raises(ValueError, match="35 joints"):
        robot.set_joint_positions(q.tolist()[:-1])

    frames = ["trunk", "left_base_link", "right_base_link"]  # the trunk and the two palms
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(copy.deepcopy(curobo_cfg(model)), tool_frames=frames,
                                                        device_cfg=DeviceCfg()))
    q_kin = q[[names.index(n) for n in kin.joint_names]].float().to(kin.device_cfg.device)
    ks = kin.compute_kinematics(JointState.from_position(q_kin[None]))
    fk = {f: ks.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(4, 4).double().cpu().numpy()
          for f in frames}

    root = _logged_poses(path, "t2")[-1]
    np.testing.assert_allclose(root, fk["trunk"], rtol=0, atol=1e-5)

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
    np.testing.assert_allclose(_column_poses(columns["t2"])[1], fk["trunk"], rtol=0, atol=1e-5)


def test_the_saved_plan_carries_the_hand_shapes():
    # The saved plan records, for whoever executes it, each hand's driven finger joints and the open and closed
    # shapes in their order, beside the plan in the model's 35 joints.
    from curobo.types import JointState
    from cutamp.robots import load_model
    from cutamp.utils.plan_processor import raw_motion_plan

    model = load_model("t2")
    names = list(model.joint_names)[::-1] + list(model.head_joints)  # cuRobo's order, as test_t1_robot_module's

    def frames(n, start):
        x = start + torch.arange(n * len(names), dtype=torch.float32).reshape(1, n, len(names))
        return JointState(position=x, velocity=x + 1000, acceleration=x + 2000, joint_names=names)

    plan = [{"dt": 0.025, "arm": "left", "op_idx": 1, "phase": "insert", "gripper": "close", "plan": frames(4, 0.0),
             "held_objs": {}, "head": torch.zeros(4, 2)},
            {"dt": 0.025, "arm": None, "op_idx": 2, "phase": "retract", "gripper": None, "plan": frames(6, 1e4),
             "held_objs": {}, "head": torch.ones(6, 2)}]
    raw = raw_motion_plan(plan, model)
    assert raw["model"] == "t2_31dof" and raw["joint_names"] == list(model.joint_names)
    assert raw["hand_shapes"]["open"] == [1.57, 0.0, 0.35, 0.35, 0.35, 0.35]
    assert raw["hand_shapes"]["closed"] == [1.57, 0.72, 0.81, 0.81, 0.81, 0.81]
    assert raw["hand_shapes"]["joint_names"]["left"][0] == "left_thumb_metacarpal_joint"
    cols = [names.index(n) for n in model.joint_names]
    np.testing.assert_array_equal(raw["segments"][1]["position"], plan[1]["plan"].position[0][:, cols].numpy())


def _left_pick(env):
    """``env`` with its goal narrowed to the left hand holding block3, the scene's left block."""
    env.goal_state = frozenset([next(f for f in all_t1_fluents if f.name == "LeftHolding").ground("block3")])
    return env


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("with_motion", [False, True])
def test_t2_pick_only_checks_bound_configuration_and_returns_its_row(tmp_path, monkeypatch, with_motion):
    # The T2 twin of test_real_pick_only_checks_bound_configuration_and_returns_its_row (test_search_loop): a left-hand
    # pick of block3 from the scene's 0.75 m table, standing. No object is moved; T1's test settings.
    env = _left_pick(t2_blocks_env())
    cfg = TAMPConfiguration(robot="t2", curobo_plan=with_motion, num_particles=16, num_opt_steps=20,
                            enable_visualizer=False, cuda_graphs=False, experiment_root=str(tmp_path))
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    first_schedules(monkeypatch, 1)
    torch.manual_seed(1)
    motion, n, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult),
                                        ConstraintChecker(default_constraint_to_tol), experiment_id="t2-standing-pick")
    assert n > 0 and metrics["total_steps"] == 0
    if with_motion:
        assert motion is not None and metrics["status"] == "standing_motion"
        assert "max_predicted_landing_xy_m" not in metrics and metrics["traj_com_min_margin"] >= 0
    else:
        assert motion is None and metrics["status"] == "model_feasible"
    assert metrics["min_com_margin_m"] == min(metrics["com_margins_m"]) > 0
    assert metrics["selected_particle"]["left_q1"] != metrics["selected_particle"]["left_q0"]
    assert metrics["row_index"] < cfg.num_particles and metrics["best_soft_cost"] >= 0
    assert metrics["grasp_candidates"]["block3:left"][3] > 0
    # The returned row's human cost: its worst pick or place posture's.
    assert metrics["human_cost"] == max(metrics["human_costs"].values()) and metrics["human_cost"] >= 0
    assert metrics["grasp_choice"]
    for record in metrics["grasp_choice"].values():
        assert {"given", "gate", "hand_checks", "reached", "under_cut", "cut_exceeded"} <= set(record)


# A fresh process, cwd this tree's root, so ``-c`` imports this tree's cutamp. After cutamp.algorithm's own imports,
# an audit hook records every file opened under one of the T1's asset folders (its robot files, its URDF and meshes,
# its grasp description, its reach map, its stepping model), and the child runs the pick above with the motion check
# (the run's default). A file opened by compiled code raises no audit event: TorchScript's loader, which reads the
# stepping model, opens its file in C++, so torch.jit.load reports its path to the same record. The hook cannot see
# files read at import time (it is installed after ``import cutamp.algorithm``, and importing ``cutamp.robots.t1``
# builds T1's model and parses T1's URDF) nor files opened from C code other than torch.jit.load's.
_NO_T1_FILE = """
import os, sys
import cutamp.algorithm as alg
T1_FOLDERS = ("/t1_29dof/", "/t1_description/", "/t1_landing/")
opened = []
def record(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if any(folder in path for folder in T1_FOLDERS):
            opened.append(path)
sys.addaudithook(record)
import torch
jit_load = torch.jit.load
def recorded_jit_load(f, *args, **kwargs):
    record("open", (f,))
    return jit_load(f, *args, **kwargs)
torch.jit.load = recorded_jit_load
import pytest
import cutamp
from cutamp.config import TAMPConfiguration
from cutamp.domain.t1_domain import all_t1_fluents
from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.tests.conftest import first_schedules
from cutamp.tests.t2_scene import t2_blocks_env
assert os.path.realpath(cutamp.__file__).startswith(os.getcwd() + os.sep), cutamp.__file__
env = t2_blocks_env()
env.goal_state = frozenset([next(f for f in all_t1_fluents if f.name == "LeftHolding").ground("block3")])
cfg = TAMPConfiguration(robot="t2", curobo_plan=True, num_particles=16, num_opt_steps=20, enable_visualizer=False,
                        cuda_graphs=False, experiment_root=sys.argv[1])
first_schedules(pytest.MonkeyPatch(), 1)
torch.manual_seed(1)
motion, n, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult),
                                    ConstraintChecker(default_constraint_to_tol), experiment_id="t2-no-t1-file")
assert n > 0 and motion is not None, metrics["step_attempts"]  # the whole standing path ran, through its motion
assert not opened, opened
print("no T1 file")
"""


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_a_t2_run_opens_no_t1_file(tmp_path):
    gc.collect()
    torch.cuda.empty_cache()  # the child plans on the same card: hand it what this process holds cached
    child = subprocess.run([sys.executable, "-B", "-c", _NO_T1_FILE, str(tmp_path)], capture_output=True, text=True,
                           cwd=Path(__file__).resolve().parents[2], timeout=900, check=False)
    assert child.returncode == 0 and "no T1 file" in child.stdout, child.stderr[-2000:]


@needs_cuda
@needs_graspgenx
def test_a_target_out_of_standing_reach_has_no_plan_on_the_t2(tmp_path, monkeypatch, caplog):
    # The pick above with block3, in this test's own copy of the scene, moved to 1.5 m ahead of the robot (x 1.5 m, at
    # its height on the table, which stays as it is), far past the T2's standing reach (its arm is about 0.55 m long).
    # The run ends with no plan, no particle's hand on its target, never asks for the stepping model or a reach map,
    # and says that the t2 plans standing only. The search would offer every standing plan (four), each optimized
    # before the run ends: its first only (first_schedules) bounds the test.
    import cutamp.scripts.run_cutamp as rc

    env = _left_pick(t2_blocks_env())
    block = next(obj for obj in env.movables if obj.name == "block3")
    block.pose[0] = 1.5
    cfg = TAMPConfiguration(robot="t2", curobo_plan=True, num_particles=16, num_opt_steps=20,
                            enable_visualizer=False, cuda_graphs=False, experiment_root=str(tmp_path))
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    first_schedules(monkeypatch, 1)
    runs = []
    run = rc.run_cutamp
    monkeypatch.setattr(rc, "run_cutamp", lambda *a, **kw: runs.append(run(*a, **kw)) or runs[-1])
    torch.manual_seed(1)
    rc.cutamp_demo(env, cfg, experiment_id="t2-out-of-reach")
    (motion, n, metrics), = runs
    assert motion is None and n == 0 and not metrics["found_solution"]
    assert metrics["step_search"]["map"] is None
    (attempt,) = metrics["step_attempts"]
    assert attempt["diagnostics"]["failure_counts"]["KinematicConstraint.pos_err"] == cfg.num_particles
    assert "The t2 plans standing only: a target out of standing reach has no plan." in caplog.text


@needs_cuda
@needs_graspgenx
def test_t2_picks_a_block_from_the_floor(tmp_path, monkeypatch):
    # The left-hand pick of block3 above, in blocks_t1 as the scene ships it (`--env blocks_t1`): the block on the
    # floor, no table. The T2 plans it standing, with the motion check, within the 120 s the scene runs allow. Its two
    # motion defects made this fail: the direct path's leg closure pushed a leg joint on its limit past it, so the
    # limit check rejected the floor insert, and cuRobo's fallback held the soles too softly on a plan without steps,
    # so they drifted past the balance gate's tolerance on the long motions to the floor. 64 particles at seed 0 (the
    # optimizer's own step count) is the smallest of the settings tried on which the code before the two fixes found
    # no plan (2026-12-01: all four candidates left the stance; 16 particles at T1's test settings planned). Then
    # test_t2_plans_the_blocks_scene_from_the_command_line's checks of every segment, and every frame inside the
    # planner's joint limits at the motion stage's tolerance.
    from cutamp.problem.utils import get_env_dir, load_env
    seen, solve = {}, ms.solve_curobo

    def solve_spy(plan_info, particle, world, *args, **kwargs):
        seen["world"] = world  # the last call's: the motion that passed
        return solve(plan_info, particle, world, *args, **kwargs)

    monkeypatch.setattr(ms, "solve_curobo", solve_spy)
    env = _left_pick(load_env(str(Path(get_env_dir()) / "blocks_t1.yml")))
    assert all(obj.pose[2] < 0.1 for obj in env.movables)  # on the floor
    cfg = TAMPConfiguration(robot="t2", curobo_plan=True, num_particles=64, max_loop_dur=120, enable_visualizer=False,
                            cuda_graphs=False, experiment_root=str(tmp_path))
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    first_schedules(monkeypatch, 1)
    torch.manual_seed(0)
    plan, n, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult),
                                      ConstraintChecker(default_constraint_to_tol), experiment_id="t2-floor-pick")
    assert plan is not None and metrics["status"] == "standing_motion", metrics.get("motion_plan_failures")
    assert n > 0 and metrics["total_steps"] == 0
    assert metrics["traj_com_min_margin"] >= 0 and metrics["traj_zmp_min_margin"] >= 0
    # No posture of the plan leans back more than 30 degrees (step_costs.forward_lean; positive is a bow). With the
    # weights before the 2026-12-01 joint-data fit the T2 folded back about 130 degrees to reach the floor; with them it
    # bows forward 103 to 109. The 30 degrees is a choice: far from both, not a limit on the robot.
    lean = metrics["forward_lean_rad"]
    assert min(lean) >= math.radians(-30), [round(math.degrees(x), 1) for x in lean]
    world = seen["world"]
    torques = world.segment_torques
    lower, upper = world.kinematics.get_joint_limits().position
    for k, entry in enumerate(plan):
        q = ms._full_positions(world, entry["plan"])
        pos, rot = _sole_errors(world, q)
        assert bool(soles_planted(pos, rot).all()), (k, float(pos.max()), float(rot.max()))
        assert bool(((q >= lower - 1e-6) & (q <= upper + 1e-6)).all()), k  # _check_supported_path_geometry's
        excess = (torques(entry["plan"]).abs() - torques.effort).amax(0)
        assert float(excess.max()) <= 0.0, (k, world.model.joint_names[int(excess.argmax())], float(excess.max()))
        speed = (ms._model_frames(world, entry["plan"]).velocity.abs() / torques.velocity)[:, _actuated(world)]
        assert float(speed.max()) <= 1.0, (k, float(speed.max()))
        if entry["phase"] in ("insert", "lift", "back_out"):  # still on its line from its first frame to its conf
            palm = hand_poses(world, q, entry["arm"])[:, :3, 3]
            ms.check_line(palm, palm[0], palm[-1])


@needs_cuda
@needs_graspgenx
@pytest.mark.slow
def test_t2_plans_the_blocks_scene_from_the_command_line(tmp_path, monkeypatch):
    # The test of done (the design's "Done means both blocks with both hands"): `run_cutamp --robot t2 --env blocks_t1
    # --surface_height 0.75` at the command line's own settings, with the motion check, plans the scene's own goal (no
    # test edits it): both blocks on the pad, one picked by each hand, which hand takes which block left to the
    # planner. Then test_real_legs_plan_audit's checks (test_motion_anchor) on the world solve_curobo saw, and the
    # --save_plan auto pickle in the T2's 35 joints with the hand's closed shape.
    import cutamp.scripts.run_cutamp as rc
    seen, run, solve = {}, rc.run_cutamp, ms.solve_curobo

    def solve_spy(plan_info, particle, world, *args, **kwargs):
        seen["world"] = world  # the last call's: the motion that passed
        return solve(plan_info, particle, world, *args, **kwargs)

    monkeypatch.setattr(rc, "run_cutamp", lambda *a, **kw: seen.setdefault("run", run(*a, **kw)))
    monkeypatch.setattr(ms, "solve_curobo", solve_spy)
    monkeypatch.setattr(sys, "argv", ["run_cutamp", "--robot", "t2", "--env", "blocks_t1", "--surface_height", "0.75",
                                      "--seed", "0", "--disable_visualizer", "--experiment_root", str(tmp_path),
                                      "--experiment_id", "t2_blocks", "--save_plan", "auto"])
    rc.entrypoint()                                          # the scene's own goal: no test edits it
    plan, _, metrics = seen["run"]
    assert metrics["found_solution"] and metrics["motion_plan_success"], metrics.get("motion_plan_failures")
    assert metrics["status"] == "standing_motion" and metrics["total_steps"] == 0
    skeleton = metrics["final_plan_skeleton"]
    picks = sorted(op.split("(")[0] + ":" + op.split("(")[1].split(",")[0] for op in skeleton if "Pick" in op)
    assert [p.split(":")[0] for p in picks] == ["LeftPick", "RightPick"], picks  # one pick by each hand,
    assert {p.split(":")[1] for p in picks} == {"block2", "block3"}, picks       # the two blocks between them
    assert sum("Place" in op for op in skeleton) == 2 and len(plan) == 16
    assert metrics["traj_com_min_margin"] >= 0 and metrics["traj_zmp_min_margin"] >= 0
    world = seen["world"]
    torques = world.segment_torques
    for k, entry in enumerate(plan):  # both soles planted, every torque within its effort, every speed within its limit
        pos, rot = _sole_errors(world, ms._full_positions(world, entry["plan"]))
        assert bool(soles_planted(pos, rot).all()), (k, float(pos.max()), float(rot.max()))
        excess = (torques(entry["plan"]).abs() - torques.effort).amax(0)
        assert float(excess.max()) <= 0.0, (k, world.model.joint_names[int(excess.argmax())], float(excess.max()))
        speed = (ms._model_frames(world, entry["plan"]).velocity.abs() / torques.velocity)[:, _actuated(world)]
        assert float(speed.max()) <= 1.0, (k, float(speed.max()))
    with open(tmp_path / "t2_blocks" / "motion_plan.pkl", "rb") as f:
        raw = pickle.load(f)
    assert (raw["model"], len(raw["joint_names"]), len(raw["segments"])) == ("t2_31dof", 35, 16)
    assert raw["hand_shapes"]["closed"] == list(CLOSED_CLAMP)
    for seg in raw["segments"]:  # each straight segment still on its line from its first frame to its conf
        if seg["phase"] in ("insert", "lift", "back_out"):
            palm = hand_poses(world, torch.as_tensor(seg["position"], device=world.device), seg["arm"])[:, :3, 3]
            ms.check_line(palm, palm[0], palm[-1])

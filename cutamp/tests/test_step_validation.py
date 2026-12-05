"""State conversion and checked handoffs for the trained landing controllers (the T1's, and the T2's adapter)."""

from pathlib import Path

import pytest
import torch

from cutamp.robots.t1 import REAL_LEGS
from cutamp.stepping.step_validation import StepStateAdapter
from cutamp.tests.conftest import needs_cuda

T2_BUNDLE = Path(__file__).resolve().parents[2] / "models" / "t2_landing" / "landing-all-s1-landC.pt"


@pytest.fixture(scope="module")
def t2_predictor():
    from cutamp.stepping.landing_predictor import LandingPredictor

    return LandingPredictor(T2_BUNDLE)


def test_the_t1s_derived_links_are_the_typed_ones():
    """The links the step checks read from the T1's URDF are the ones they typed: per leg, the three its knee and
    ankle joints move; the head, H2, turned by the yaw joint then the pitch joint at their offsets."""
    from cutamp.stepping.step_validation import foot_links, head_chain

    assert foot_links(REAL_LEGS) == (("Shank_Left", "Ankle_Cross_Left", "left_foot_link"),
                                     ("Shank_Right", "Ankle_Cross_Right", "right_foot_link"))
    yaw, pitch = head_chain(REAL_LEGS)
    assert (yaw.name, pitch.name, pitch.child) == ("AAHead_yaw", "Head_pitch", "H2")
    assert (yaw.xyz, pitch.xyz) == ((0.0625, 0.0, 0.243), (0.0, 0.0, 0.06185))
    assert (yaw.axis, pitch.axis) == ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


@needs_cuda
def test_the_adapter_round_trips_a_t2_posture(t2_predictor):
    """The T2's planner coordinates go to the controller's state and come back: its home (pitched back 0.05 rad) and a
    random posture inside its joint limits on a moved base, both moving."""
    from cutamp.robots.t2 import load_t2
    from cutamp.stepping.step_set import hard_joint_limits

    model = load_t2()
    adapter = StepStateAdapter(t2_predictor, model)
    g = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor([hard_joint_limits(model)[n] for n in model.joint_names[6:]], dtype=torch.float64).T
    q = torch.tensor(model.home, dtype=torch.float64).repeat(2, 1)
    q[1, :6] += torch.rand(6, generator=g, dtype=torch.float64) - 0.5
    q[1, 6:] = lo + (hi - lo) * torch.rand(len(lo), generator=g, dtype=torch.float64)
    qd = torch.randn(q.shape, generator=g, dtype=torch.float64)
    physical = adapter.physical(q, qd)
    restored, restored_qd = adapter.planner(physical)
    torch.testing.assert_close(restored, q, atol=1e-6, rtol=0)
    torch.testing.assert_close(restored_qd, qd, atol=1e-6, rtol=0)
    assert physical[4].shape == (2, 31) and torch.count_nonzero(physical[4][..., adapter.columns]) == 0


@needs_cuda
def test_the_adapter_refuses_a_model_of_another_robot(t2_predictor):
    """The T2's controller cannot drive the T1's model: the controller's joints the T1 lacks are not its head joints."""
    with pytest.raises(ValueError, match="not its head joints"):
        StepStateAdapter(t2_predictor, REAL_LEGS)


def test_named_state_and_noncommuting_angular_velocity():
    from types import SimpleNamespace

    meta = {"joint_names": ["AAHead_yaw", "Head_pitch", *reversed(REAL_LEGS.joint_names[6:])]}
    adapter = StepStateAdapter(SimpleNamespace(metadata=meta), REAL_LEGS)
    q = torch.tensor(REAL_LEGS.home).double().repeat(3, 1)
    q[1:, :6] += torch.tensor([0.03, -0.04, 0.01, 0.19, -0.33, 0.52])
    q[1, 10] += 0.1
    q[2, 16] -= 0.12
    v = torch.linspace(-0.06, 0.09, 33).double().expand_as(q)
    physical = adapter.physical(q, v)
    restored, restored_v = adapter.planner(physical)
    torch.testing.assert_close(restored, q)
    torch.testing.assert_close(restored_v, v)
    assert physical[4].shape == (3, 29) and torch.count_nonzero(physical[4][..., :2]) == 0
    eps = 1e-6
    rot = physical[1]
    drdt = (adapter.physical(q + eps * v)[1] - adapter.physical(q - eps * v)[1]) / (2 * eps)
    skew = drdt @ rot.transpose(-1, -2)
    w_fd = skew[:, [2, 0, 1], [1, 2, 0]]
    torch.testing.assert_close(w_fd, physical[3])
    adapter.head = torch.tensor([0.1, -0.2])
    torch.testing.assert_close(adapter.physical(q)[4][..., adapter.columns], adapter.head.to(q).expand(len(q), -1))
    adapter.head = None
    assert torch.count_nonzero(adapter.physical(q)[4][..., adapter.columns]) == 0


@needs_cuda
def test_source_sole_frames_and_observed_handoffs():
    from curobo.types import DeviceCfg, JointState

    from cutamp.robots.t1 import get_t1_kinematics
    from cutamp.stepping.landing_predictor import LandingPredictor

    pred = LandingPredictor(REAL_LEGS.step.bundle)
    adapter = StepStateAdapter(pred, REAL_LEGS)
    q = torch.tensor(REAL_LEGS.home, device="cuda").repeat(3, 1)
    q[1:, :6] += q.new_tensor([0.07, 0.04, -0.02, 0.11, 0.09, 0.19])
    q[1, 6] += 0.23
    q[2, 21] -= 0.10
    fk = get_t1_kinematics(REAL_LEGS, DeviceCfg()).compute_kinematics(JointState.from_position(q))
    T = torch.stack(
        [
            fk.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(-1, 4, 4)
            for f in REAL_LEGS.sole_frames
        ],
        dim=1,
    )
    sole = torch.stack((T[..., 0, 3], T[..., 1, 3], torch.atan2(T[..., 1, 0], T[..., 0, 0])), -1)
    torch.testing.assert_close(pred.model.feet(adapter.physical(q))[0], sole, atol=0.00006, rtol=0)
    ctx = q.new_zeros(3, 38)
    state = pred.standing_start(ctx)
    start_q, start_qd = adapter.planner(state.tensors[:6])
    same = adapter.initialize(start_q, ctx, start_qd, observed=state)
    assert same.state is state and same.compatible.all()
    wrong = start_q.clone()
    wrong[1, 0] += 0.1
    wrong[2, 9] += 0.2
    assert adapter.initialize(wrong, ctx, start_qd, observed=state).compatible.tolist() == [True, False, False]
    drifting = start_qd.clone()
    drifting[0, 0] += 0.25
    assert not adapter.initialize(start_q, ctx, drifting, observed=state).compatible[0]

    # The measured head is present in the controller state and history, even though cuRobo locks it.
    from dataclasses import replace

    raw = [x.clone() for x in state.tensors]
    head = adapter.names.index("Head_pitch")
    raw[4][1, head] = 1.5
    raw[7][1, -1, head] = raw[4][1, head] - pred.model.home_joints.reshape(-1)[head]
    measured = replace(state, tensors=tuple(raw))
    assert adapter.initialize(start_q, ctx, start_qd, observed=measured).compatible.tolist() == [True, False, True]


@pytest.fixture(scope="module")
def rollout_scene():
    from curobo.types import DeviceCfg

    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import get_env_dir, load_env
    from cutamp.robots import load_t1_container
    from cutamp.stepping.landing_predictor import LandingPredictor

    predictor = LandingPredictor(REAL_LEGS.step.bundle)
    dc = DeviceCfg()
    q = dc.to_device(REAL_LEGS.home)
    world = TAMPWorld(
        load_env(str(Path(get_env_dir()) / "blocks_t1.yml")), dc, load_t1_container(REAL_LEGS, dc), q, grasps={}
    )
    adapter = StepStateAdapter(predictor, REAL_LEGS)
    context = q.new_zeros(1, 38)
    context[:, 0] = 0.25 / 0.45
    context[:, -5:] = -1
    supplied = predictor.standing_start(context)
    command = q.new_tensor([[[0.12, 0.21, 0]]])
    return predictor, adapter, world, context, supplied, command


@needs_cuda
@torch.no_grad()
def test_the_t1s_head_spheres_move_as_its_typed_head_moved_them(rollout_scene):
    """The head's sphere centres moved by the chain read from the URDF land where the T1's typed head put them (the
    function the chain replaced: H2's spheres turned by the yaw then the pitch about one combined offset), to float32
    rounding, and no other sphere moves."""
    import roma
    from curobo.types import JointState

    from cutamp.stepping.step_set import hard_joint_limits
    from cutamp.stepping.step_validation import _moving_head, head_spheres

    def typed(spheres, p, R, joints, adapter, inds, offset):  # step_validation._moving_head at 06977c3
        y = joints[..., adapter.names.index("AAHead_yaw")]
        pitch = joints[..., adapter.names.index("Head_pitch")]
        rot = roma.euler_to_rotmat("ZY", torch.stack((y, pitch), dim=-1))
        origin = p + (R @ offset).squeeze(-1)
        local = (spheres[:, inds, :3] - origin[:, None]) @ R
        moving = (local @ (R @ rot).transpose(-1, -2)) + origin[:, None]
        spheres = spheres.clone()
        spheres[:, inds, :3] = moving
        return spheres

    _, adapter, world, _, _, _ = rollout_scene
    g = torch.Generator().manual_seed(0)
    q = world.q_init.repeat(64, 1)
    q[:, :6] += (torch.rand(64, 6, generator=g) - 0.5).to(q)
    p, R, _, _, joints, _ = adapter.physical(q)
    for column, name in zip(adapter.columns, REAL_LEGS.head_joints):
        lo, hi = hard_joint_limits(REAL_LEGS)[name]
        joints[:, column] = (lo + (hi - lo) * torch.rand(64, generator=g, dtype=torch.float64)).to(q)
    spheres = world.kinematics.compute_kinematics(JointState.from_position(q)).robot_spheres.reshape(64, -1, 4)
    h2 = world.kinematics.kinematics_config.get_sphere_index_from_link_name("H2").long()
    offset = q.new_tensor([0.0625, 0, 0.243 + 0.06185]).reshape(3, 1)
    before = typed(spheres, p, R, joints, adapter, h2, offset)
    after = _moving_head(spheres, p, R, joints[:, adapter.columns], head_spheres(world))
    torch.testing.assert_close(after, before, atol=1e-6, rtol=0)
    assert (after[:, h2, :3] - spheres[:, h2, :3]).norm(dim=-1).amax() > 0.01  # the head did turn
    others = torch.ones(spheres.shape[1], dtype=torch.bool, device=q.device)
    others[h2] = False
    assert torch.equal(after[:, others], spheres[:, others])


@needs_cuda
def test_checked_hold_prepares_actual_home_without_instantaneous_pose_reset(rollout_scene):
    _, adapter, world, context, _, _ = rollout_scene
    initial = adapter.initialize(world.q_init[None], context, world=world)
    assert initial.compatible.all()
    assert initial.preparation.steps[0].valid_ticks.sum().item() == 51
    trace = initial.preparation.steps[0].trajectory
    q, qd = adapter.planner(trace)
    torch.testing.assert_close(q[:, 0], world.q_init[None])
    torch.testing.assert_close(qd[:, 0], torch.zeros_like(qd[:, 0]))
    t, v = adapter.planner(initial.state.tensors[:6])
    torch.testing.assert_close(q[:, -1], t)
    torch.testing.assert_close(qd[:, -1], v)
    assert not torch.allclose(t, world.q_init[None], atol=1.0e-4)


@needs_cuda
@torch.no_grad()
def test_a_hold_whose_feet_do_not_stay_fails_its_geometry(rollout_scene):
    """A hold's ``tracking_ok`` (contact and drift) still decides the hold."""
    from dataclasses import replace

    from cutamp.stepping.step_validation import validate_step_geometry

    _, adapter, world, context, _, _ = rollout_scene
    preparation = adapter.initialize(world.q_init[None], context, world=world).preparation
    hold = preparation.steps[0]
    assert hold.side == "HOLD" and hold.tracking_ok.all()
    assert validate_step_geometry(world, adapter, preparation)["valid"].all()
    drifted = replace(preparation, steps=(replace(hold, tracking_ok=torch.zeros_like(hold.tracking_ok)),))
    assert drifted.tracking_ok.all() and not validate_step_geometry(world, adapter, drifted)["valid"].any()


@needs_cuda
@torch.no_grad()
def test_a_hold_keeps_its_mass_centre_in_the_functional_region(rollout_scene):
    """A hold's mass centre is checked against its stance's functional stability region at each tick's hip height:
    the same hold on soles 8.5 cm further ahead leaves its mass centre more than 2 cm inside the soles' outline, but
    behind the region, and fails."""
    from dataclasses import replace

    from cutamp.optimization.objective.balance import (
        _fk_state,
        functional_region_planes,
        margin_from_support_planes,
        physical_support_margin,
    )
    from cutamp.robots.model import hip_height_percent
    from cutamp.stepping.step_validation import validate_step_geometry

    _, adapter, world, context, _, _ = rollout_scene
    preparation = adapter.initialize(world.q_init[None], context, world=world).preparation
    hold = preparation.steps[0]
    ahead = hold.sole_trace.clone()
    ahead[..., 0] += 0.085
    q = adapter.planner(hold.trajectory)[0][0]
    com = _fk_state(world, q).robot_com[..., :2].reshape(-1, 2)
    stance = ahead[0, 0].expand(len(q), 2, 3)
    assert float(physical_support_margin(com, stance, world.model.sole_box).min()) > 0.02
    region = functional_region_planes(stance, world.model.sole_box, hip_height_percent(world.model, q))
    assert float(margin_from_support_planes(com, *region).min()) < 0
    moved = replace(preparation, steps=(replace(hold, sole_trace=ahead),))
    assert not validate_step_geometry(world, adapter, moved)["valid"].any()


@needs_cuda
def test_swing_geometry_clearance(rollout_scene):
    from cutamp.stepping.step_validation import validate_step_geometry

    p, adapter, world, _, start, command = rollout_scene
    result = p.rollout(start, "L", command)
    assert validate_step_geometry(world, adapter, result)["valid"].all()
    # The previously distant movable now intersects the leading edge of the swing foot.
    pose = torch.eye(4, device=command.device)
    pose[:3, 3] = command.new_tensor([0.273, 0.094, 0.024])
    fixed = {"block2": pose}
    checked = validate_step_geometry(world, adapter, result, object_poses=fixed)
    assert not checked["valid"].any() and checked["penetration"]["left_sole_link_block2"] > 0
    # A carried block grazes a foreign arm/body; the exemption applies to its holding hand only.
    body_at_trunk = pose.clone()
    body_at_trunk[:3, 3] = 0
    held = {"left": ("block2", body_at_trunk)}
    loaded = validate_step_geometry(world, adapter, result, held=held)
    assert "payload_robot_left" in loaded["penetration"] and "payload_robot_right" not in loaded["penetration"]


@needs_cuda
@torch.no_grad()
def test_dense_collision_chunks_keep_each_particles_peaks(rollout_scene):
    from dataclasses import fields, is_dataclass

    from cutamp.stepping.step_validation import validate_step_geometry

    def select(value, indices):
        """Select complete particles, including their physical traces and policy histories."""
        if torch.is_tensor(value):
            return value.index_select(0, indices)
        if is_dataclass(value):
            return type(value)(**{f.name: select(getattr(value, f.name), indices) for f in fields(value)})
        if isinstance(value, tuple):
            return tuple(select(v, indices) for v in value)
        return value

    predictor, adapter, world, _, start, command = rollout_scene
    trace = predictor.rollout(start, "L", command)
    clear = world.get_object_pose("block2")
    blocked = clear.clone()
    blocked[:3, 3] = command.new_tensor([0.273, 0.094, 0.024])
    poses = torch.stack((clear, blocked))
    expected = [
        validate_step_geometry(world, adapter, trace, object_poses={"block2": pose})
        for pose in poses
    ]
    assert expected[0]["valid"].item() and not expected[1]["valid"].item()
    # More than 2048 frames, with the chunk boundary inside a particle trajectory.
    rows = torch.arange(21, device=command.device) % 2
    repeated = select(trace, torch.zeros_like(rows))
    actual = validate_step_geometry(world, adapter, repeated, object_poses={"block2": poses[rows]})
    assert torch.equal(actual["valid"], rows == 0)
    for name, peak in actual["penetration"].items():
        reference = torch.cat([case["penetration"][name] for case in expected])[rows]
        torch.testing.assert_close(peak, reference, atol=1.0e-7, rtol=0)


@needs_cuda
def test_supported_motion_optimizer_moves_cost_with_realized_stance(rollout_scene):
    from types import SimpleNamespace

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    _, _, world, _, _, _ = rollout_scene
    q = world.q_init
    s = q.new_tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=world.device_cfg)
    cost = ComOverAchievedStanceCost(cfg, s, world.model)
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=q.new_zeros(1, 1, 4)),
                            joint_state=SimpleNamespace(position=q.reshape(1, 1, -1)))
    before = [buffer.data_ptr() for buffer in cost.sides]
    assert float(cost.forward(state)) == 0
    shifted = s + q.new_tensor([0.30, 0.05, 0])
    cost.set_stance(shifted)
    assert float(cost.forward(state)) > 0.01
    state.cuda_robot_model_state.robot_com[0, 0, :2] = shifted[:, :2].mean(0)
    assert float(cost.forward(state)) == 0
    assert [buffer.data_ptr() for buffer in cost.sides] == before  # a captured cuRobo CUDA graph reads these


@needs_cuda
def test_clear_shift_lifts_a_ball_out_of_the_real_floor(rollout_scene):
    """cuRobo's sign and gradient on a real scene: a ball 3 mm into blocks_t1's floor (top at z = 0), a metre from the
    goal pad, moves straight up until it is the margin clear."""
    from cutamp.motion.approach import clear_shift

    world = rollout_scene[2]
    ball = world.device_cfg.to_device([[0.0, 1.0, 0.017, 0.02]])
    assert float(world.collision_fn(ball[None, None].contiguous())) > 0
    shift = clear_shift(world.collision_fn, ball, 0.005)
    assert shift is not None and shift[2] > 0.007 and shift[:2].abs().max() < 1e-3
    moved = ball.clone()
    moved[:, :3] += shift
    moved[:, 3] += 0.005
    assert float(world.collision_fn(moved[None, None].contiguous())) == 0


@needs_cuda
def test_approach_takes_the_posture_and_solves_its_approach_postures_on_the_landing(rollout_scene):
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.optimization.objective.judging import IKTol
    from cutamp.motion.step_preview import PredictedSteppedMotion
    from cutamp.domain.t1_domain import LeftPick, LeftPlace
    from cutamp.utils.common import mat4x4_to_grasp_7dof

    predictor, adapter, world, _, start, command = rollout_scene
    with torch.no_grad():
        step = predictor.rollout(start, "L", command).steps[0]
    motion = object.__new__(PredictedSteppedMotion)  # the state approach reads: no deadline, no step taken yet
    motion.world = motion.neutral_world = world
    motion.deadline = motion.last_state = None
    # The loop's last refresh leaves the pick or place posture on the landing; the motion stage takes it as it is.
    motion.stance = step.achieved[0].clone()
    q = adapter.planner(step.terminal.tensors[:6])[0]
    tool = world.tool_from_ee[world.tool_frame_for_arm("left")]
    wrist = hand_poses(world, q, "left")[0]
    grasp = mat4x4_to_grasp_7dof(wrist @ torch.linalg.inv(tool))
    stance = {"sole_l": "sole0", "sole_r": "sole1", "q_stand": "left_q0"}  # the initial stance
    for op in (LeftPick, LeftPlace):
        action = op.ground({p.name: p.name for p in op.parameters} | {"obj": "block2"} | stance)
        posture = q[0].clone()
        particle = {"q": posture, "grasp": grasp.clone(), "placement": q.new_zeros(4)}
        pre, post, _, _ = motion.approach(action, particle, IKTol(0.005, 0.05, 0.005, 0.05))
        assert particle["q"] is posture and torch.equal(posture, q[0])
        for pose in (pre, post):
            soles = predictor.model.feet(adapter.physical(pose[None]))[0][0]
            torch.testing.assert_close(soles, motion.stance, atol=0.002, rtol=0)
        torch.testing.assert_close(particle["grasp"], grasp)
    # A pre or post posture in contact that no move of its target clears (a depth with no gradient) fails here: the
    # motion stage accepts no frame in contact.
    scene = world.collision_fn
    try:
        world.collision_fn = lambda spheres: scene(spheres) + 1.0
        with pytest.raises(ValueError, match="in collision"):
            motion.approach(action, particle, IKTol(0.005, 0.05, 0.005, 0.05))
    finally:
        world.collision_fn = scene


def _approach_case(rollout_scene, object_along_hand=0.20):
    """A pick or place posture on a landing, as the approach test above makes it, with a real object: block2, its
    frame turned as the world's, ``object_along_hand`` m from the wrist along the hand's approach (0.20 m is past the
    fingertips, clear of the open hand and the floor). Returns ``(motion, world, q, wrist, tol, make)``:
    ``make(op) -> (action, particle)``. The fixture's hand points 29 degrees off straight down, so its pre and post
    targets are both 5 cm back along the hand. ``world.get_object_pose`` raises: the approach must take the object's
    pose from the hand and the grasp."""
    from cutamp.motion.step_preview import PredictedSteppedMotion
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.optimization.objective.judging import IKTol
    from cutamp.utils.common import mat4x4_to_grasp_7dof

    predictor, adapter, world, _, start, command = rollout_scene
    with torch.no_grad():
        step = predictor.rollout(start, "L", command).steps[0]
    motion = object.__new__(PredictedSteppedMotion)
    motion.world = motion.neutral_world = world
    motion.deadline = motion.last_state = None
    motion.stance = step.achieved[0].clone()
    q = adapter.planner(step.terminal.tensors[:6])[0]
    wrist = hand_poses(world, q, "left")[0]
    world_from_obj = torch.eye(4).to(wrist)
    world_from_obj[:3, 3] = wrist[:3, 3] + object_along_hand * wrist[:3, 0]
    tool = world.tool_from_ee[world.tool_frame_for_arm("left")]
    grasp = mat4x4_to_grasp_7dof(torch.linalg.inv(world_from_obj) @ wrist @ torch.linalg.inv(tool))
    names = {"sole_l": "sole0", "sole_r": "sole1", "q_stand": "left_q0"}

    def make(op):
        action = op.ground({p.name: p.name for p in op.parameters} | {"obj": "block2"} | names)
        return action, {"q": q[0].clone(), "grasp": grasp.clone(), "placement": q.new_zeros(4)}

    def no_world_pose(name):
        raise AssertionError("the approach read the object's pose from the world")

    world.get_object_pose = no_world_pose
    return motion, world, q, wrist, IKTol(0.005, 0.05, 0.005, 0.05), make


def _box(frame, lo, hi):
    """A made-up obstacle's depth function: the box from corner ``lo`` to corner ``hi`` (3 floats each) in the frame
    of pose ``frame`` ``[4, 4]``, fixed in the world; a sphere's depth is its radius less its centre's distance."""
    lo, hi = frame.new_tensor(lo), frame.new_tensor(hi)
    centre, half = (lo + hi) / 2, (hi - lo) / 2

    def depth(spheres):
        d = (((spheres[..., :3] - frame[:3, 3]) @ frame[:3, :3]) - centre).abs() - half
        distance = d.clamp_min(0).norm(dim=-1) + d.max(dim=-1).values.clamp_max(0)
        return torch.relu(spheres[..., 3] - distance).sum(-1)

    return depth


def _box_by_the_hand(wrist):
    """A box given in the grasp hand's frame (x the approach): x -115 to -75 mm, y 58 to 130 mm, z -60 to 60 mm. It
    sits beside the forearm, 11 mm clear of the hand at the grasp; 5 cm back along the hand, the back of the hand is
    10 mm inside its near face."""
    return _box(wrist, [-0.115, 0.058, -0.06], [-0.075, 0.13, 0.06])


@needs_cuda
def test_approach_keeps_todays_postures_and_lines_where_nothing_is_in_contact(rollout_scene):
    from cutamp.domain.t1_domain import LeftPick, LeftPlace
    from cutamp.motion.approach import approach_targets, line_directions
    from cutamp.motion.step_preview import APPROACH_ITERS
    from cutamp.optimization.ik import held
    from cutamp.optimization.ik.projection import gn_project_balanced

    get_pose = rollout_scene[2].get_object_pose
    try:
        motion, world, q, wrist, tol, make = _approach_case(rollout_scene)
        for op, kind in ((LeftPick, "pick"), (LeftPlace, "place")):
            pre, post, insert, leave = motion.approach(*make(op), tol)
            assert (insert, leave) == line_directions(wrist, kind) == (None, None)
            # The solve as it was before a pose in contact was guided: the same targets, the same two calls.
            targets = torch.stack(approach_targets(wrist, kind))
            stances = motion.stance.reshape(1, 2, 3).expand(2, -1, -1).to(q)
            was = gn_project_balanced(world, q.expand(2, -1), targets, "left", stances, iters=APPROACH_ITERS,
                                      preferences=False).to(q)
            was = held.put_back(world, was, stances, targets, "left")[0]
            torch.testing.assert_close(torch.stack((pre, post)), was, atol=1e-6, rtol=0)
    finally:
        rollout_scene[2].get_object_pose = get_pose


@needs_cuda
def test_approach_moves_poses_a_box_blocks_clear_of_it(rollout_scene):
    import cutamp.motion.approach as approach_module
    from curobo.types import JointState
    from cutamp.domain.t1_domain import LeftPick, LeftPlace
    from cutamp.optimization.ik.projection import collision_penetration
    from cutamp.optimization.objective.balance import hand_poses

    world = rollout_scene[2]
    scene, get_pose, shift_fn = world.collision_fn, world.get_object_pose, approach_module.clear_shift
    counts = []

    def counted(collision_fn, spheres, margin):
        counts.append(spheres.shape[0])
        return shift_fn(collision_fn, spheres, margin)

    try:
        motion, world, q, wrist, tol, make = _approach_case(rollout_scene)
        box = _box_by_the_hand(wrist)
        world.collision_fn = lambda spheres: scene(spheres) + box(spheres)
        approach_module.clear_shift = counted
        hand_n, obj_n = world.hand_spheres("left").shape[0], world.get_collision_spheres("block2").shape[0]
        for op, carried in ((LeftPick, (False, True)), (LeftPlace, (True, False))):
            counts.clear()
            pre, post, insert, leave = motion.approach(*make(op), tol)
            # Both poses are moved; the one that carries the object is shifted with the object's spheres.
            assert counts == [hand_n + obj_n * c for c in carried]
            postures = torch.stack((pre, post))
            spheres = world.kinematics.compute_kinematics(JointState.from_position(postures.contiguous())).robot_spheres
            assert (collision_penetration(world, spheres) == 0).all()
            # The box pushes the hand sideways, away from its near face (the hand's -y), by its 10 mm depth and
            # the 5 mm margin; each segment's line is the solved pose's own, 17 degrees off the hand's axis.
            palms = hand_poses(world, postures, "left")[:, :3, 3]
            for k, direction in enumerate((insert, leave)):
                moved = palms[k] - (wrist[:3, 3] - 0.05 * wrist[:3, 0])
                assert 0.010 < moved.norm() < 0.020 and float(moved @ -wrist[:3, 1]) > 0.8 * moved.norm()
                line = wrist[:3, 3] - palms[k] if k == 0 else palms[k] - wrist[:3, 3]
                was = wrist[:3, 0] if k == 0 else -wrist[:3, 0]  # the default line
                angle = torch.acos((line @ was / line.norm()).clamp(-1, 1))
                assert 0.045 < line.norm() < 0.060 and 0.15 < angle < 0.45
                torch.testing.assert_close(direction, (line / line.norm()).cpu(), atol=1e-5, rtol=0)
                assert direction.device.type == "cpu" and direction.dtype == torch.float32
    finally:
        world.collision_fn, world.get_object_pose, approach_module.clear_shift = scene, get_pose, shift_fn


@needs_cuda
def test_approach_shifts_the_pose_that_carries_the_object_for_the_objects_spheres(rollout_scene):
    """A pick's pre and post targets are the same pose here (5 cm back along the hand), and the box by the hand
    blocks both. The object is 0.30 m along the hand, and a plate lies across the hand's axis between the fingertips
    and it (made up: 0.13 to 0.23 m along the hand, 6 cm to each side): 27 mm clear of the object at the grasp, and
    23 mm into it 5 cm back. Only the post pose carries the object, so only it is also pushed back along the hand,
    by those 23 mm and the 5 mm margin."""
    from cutamp.domain.t1_domain import LeftPick
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.utils.common import transform_spheres

    world = rollout_scene[2]
    scene, get_pose = world.collision_fn, world.get_object_pose
    try:
        motion, world, q, wrist, tol, make = _approach_case(rollout_scene, object_along_hand=0.30)
        box, plate = _box_by_the_hand(wrist), _box(wrist, [0.13, -0.06, -0.06], [0.23, 0.06, 0.06])
        world.collision_fn = lambda spheres: scene(spheres) + box(spheres) + plate(spheres)
        pre, post, _, _ = motion.approach(*make(LeftPick), tol)
        palms = hand_poses(world, torch.stack((pre, post)), "left")[:, :3, 3]
        # The empty hand's pose moves for the box alone; the carrying pose also comes 28 mm back toward the grasp.
        along = float((palms[1] - palms[0]) @ wrist[:3, 0])
        lines = (palms - wrist[:3, 3]).norm(dim=-1)  # each straight segment's length
        assert 0.023 < along < 0.033 and 0.020 < lines[0] - lines[1] < 0.035
        held = torch.eye(4).to(wrist)
        held[:3, 3] = wrist[:3, 3] + 0.30 * wrist[:3, 0] + (palms[1] - wrist[:3, 3])  # the object, carried to post
        carried = transform_spheres(world.get_collision_spheres("block2"), held)
        assert float(plate(carried[None, None]).sum()) == 0
        carried[:, :3] += (wrist[:3, 3] - 0.05 * wrist[:3, 0]) - palms[1]  # and at the default post pose
        assert float(plate(carried[None, None]).sum()) > 0
    finally:
        world.collision_fn, world.get_object_pose = scene, get_pose


@needs_cuda
def test_approach_fails_named_where_guiding_cannot_help(rollout_scene):
    import cutamp.motion.approach as approach_module
    from cutamp.domain.t1_domain import LeftPick

    world = rollout_scene[2]
    scene, get_pose, shift_fn = world.collision_fn, world.get_object_pose, approach_module.clear_shift
    try:
        motion, world, q, wrist, tol, make = _approach_case(rollout_scene)
        box = _box_by_the_hand(wrist)
        world.collision_fn = lambda spheres: scene(spheres) + box(spheres)
        # The moved pose is out of the arm's reach.
        approach_module.clear_shift = lambda fn, spheres, margin: spheres.new_tensor([0.0, 0.0, 1.5])
        with pytest.raises(ValueError, match="cannot reach"):
            motion.approach(*make(LeftPick), tol)
        # The moved pose is the grasp pose itself: no line is left.
        approach_module.clear_shift = lambda fn, spheres, margin: 0.05 * wrist[:3, 0]
        with pytest.raises(ValueError, match="no line"):
            motion.approach(*make(LeftPick), tol)
        # The line that carries the object runs more sideways than up: the shift, then 8 cm forward.
        forward = wrist.new_tensor([1.0, 0.0, 0.0])
        approach_module.clear_shift = lambda fn, spheres, margin: shift_fn(fn, spheres, margin) + 0.08 * forward
        with pytest.raises(ValueError, match="drag the carried object"):
            motion.approach(*make(LeftPick), tol)
        # The object sits in the open hand's way: at the wrist.
        approach_module.clear_shift = shift_fn
        motion, world, q, wrist, tol, make = _approach_case(rollout_scene, object_along_hand=0.0)
        with pytest.raises(ValueError, match="open hand meets the object"):
            motion.approach(*make(LeftPick), tol)
    finally:
        world.collision_fn, world.get_object_pose, approach_module.clear_shift = scene, get_pose, shift_fn


@needs_cuda
def test_selected_model_evidence_replays_synthetic_preparation_from_its_true_first_frame(rollout_scene):
    from cutamp.optimization.loop.plan_result import _evidence, _take
    from cutamp.stepping.landing_predictor import prediction_precision

    predictor, adapter, world, context, _, command = rollout_scene
    q = world.q_init.repeat(2, 1)
    q[1, 0] += 0.03
    dynamics = context.expand(2, -1)
    with torch.no_grad(), prediction_precision():
        start = adapter.initialize(q, dynamics, world=world)
        cmds = command.expand(2, -1, -1)
        result = predictor.rollout(start.state, "L", cmds)
        selected = _take((start.state, cmds, result, start.preparation), 1, "cpu")
        record = _evidence(adapter, {1: selected})()["1"][0]
        prep = record["preparation"]
        assert prep["history_source"] == "synthetic_hold_issue"
        assert prep["hold_ticks"] == 50 and len(prep["actions"]) == 50 and len(prep["sole_trace"]) == 51
        assert prep["trajectory"]["root_position"][0] == q[1, :3].tolist()
        assert prep["terminal"] == record["initial"]
        values = tuple(q.new_tensor(x)[None] for x in prep["initial"].values())
        for _ in range(prep["hold_ticks"]):
            values = predictor.model(values, q.new_zeros(1, 5), context)
        for v, target in zip(values, record["initial"].values()):
            torch.testing.assert_close(v[0], q.new_tensor(target), atol=1.0e-4, rtol=1.0e-4)

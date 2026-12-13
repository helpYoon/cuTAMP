"""Everything cuTAMP changes in NVlabs cuRobo v0.9.0 (``CUROBO_COMMIT``), and the helpers that reach past its public
surface to do it.

Every helper and patch here fixes a cuRobo bug or works around a missing API. They are gathered in one module so a
cuRobo upgrade has one place to audit for them. ``install_curobo_patches`` (run on ``import cutamp``) first checks that
the cuRobo functions the patches wrap, and those whose behavior cuTAMP relies on (``_PINNED_SOURCES``), still have the
v0.9.0 source they were written against, so an upgrade fails loudly instead of running with half-applied fixes.

Other modules import, unchanged, a few private names that v0.9.0 exports nowhere public: ``BaseCost`` and
``BaseCostCfg`` (balance), ``SelfCollisionCost`` and ``SelfCollisionCostCfg`` (cost_function, motion_solver, and
builders/reach_map/sampler), ``Dynamics``, ``DynamicsCfg`` and ``torch_quaternion_to_matrix`` (floor_wrench; the last
also balance), ``SceneCollision`` and ``SceneCollisionCfg`` (utils/collision, step_preview), ``CollisionBuffer``
(utils/collision, motion_solver), ``AttachmentManager`` (step_preview), and ``init_warp`` and
``get_warp_device_stream`` (motion/wp_balance, whose Warp kernels are launched the way cuRobo's own cost kernels are).
This module's own are ``RobotState``, ``UrdfRobotParser`` and ``launch_kinematics_link_wrench_backward``.

Documented public-API constraints (no helper needed; noted here so the next
upgrade audit catches them):

* CUDA graphs are not re-captured: cuRobo's graph reset is an opt-in runtime switch, off by default
  (``curobo.runtime.cuda_graph_reset``; with it off a reset raises "CUDA graph reset is not available."), so
  a solver whose call structure changes after its first solve must run
  without them; the motion planner sees one fixed call shape and uses them. The one exception is
  ``reset_planner``'s, which drops one graph of the same shape so that it is captured again.
  cuRobo captures in CUDA's global mode, where another thread's allocations
  and syncs fail mid-capture, so captures run only on the main thread, after
  GraspGenX's background load has ended (``grasps.wait_for_sampler_load``).
* cspace.velocity_scale is applied twice (open PR NVlabs/curobo#729), so the robot model builders (builders/robot_model)
  write the square root of each cap's scale, and the planner reads joint limits back from cuRobo.
* timeopt (on by default) bounds torque on its own RNEA, without the floor's push, so get_motion_planner turns it
  off and keeps trajopt's own timing.
"""

import copy
import functools
import hashlib
import importlib
import inspect
import os
import pickle
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from curobo._src.state.state_robot import RobotState

CUROBO_COMMIT = "42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83"
"""NVlabs cuRobo v0.9.0, the version the patches below were written against."""

_PINNED_SOURCES = {
    # sha1[:12] of the source at CUROBO_COMMIT of each cuRobo function a patch here wraps or whose behavior cuTAMP
    # relies on: the parser's link parameters (_patch_mass_floor); the transition's augmented state and its Dynamics
    # factory (set_external_wrench_fn); cuRobo's warp stream per launch (_patch_warp_streams); FK reads compute_com on
    # every call (install_floor_wrench flips it); FK's link-wrench backward kernel and its arguments
    # (sphere_position_vjp); RNEA's f_ext layout, reused torque buffer, lazy f_ext gradient buffer
    # and buffer sizing, and the transition's resizing of its Dynamics (set_external_wrench_fn); the solver's rollout
    # list (install_floor_wrench); the cost manager's six hardcoded costs (add_extra_cost); the metrics rollouts'
    # constraint managers, a positive constraint failing its frame, and success needing both rollouts' feasibility
    # (add_success_constraint); the attachment, which disables the obstacles it names, and its fit, whose world-frame
    # centres it writes as link-local (motion_solver._attach_object); the kernel compile, which imports
    # cuda.core.Program on each call and compiles to a cubin (_patch_kernel_disk_cache); the graph capture's warm-up
    # runs, the executors an optimizer makes (none when eager), the executor reset, the optimizer's carried iteration
    # state and the planner's and its RRT's seed resets (reset_planner); the seed fit and the interval it needs, the
    # solver's first interval and the judged one, and plan_cspace, which fits before every solve (time_moving_starts);
    # the RRT's sample draw, the growth loop that calls it once a step with each lane's start, goal and the step
    # counted through the extension steps, and the uniform batch it hands on, [B, S, D] inside the joint limits
    # (set_rrt_draw); the seed request plan_cspace makes once a try from its second on, skipping a try whose request
    # returns None, which appends one record per RRT call, the record's success meaning a path on any lane, and the
    # reset that starts each planning call with a new list of those records (skip_pathless_rrt); the constraint
    # manager's two costs by name, the self-collision weight divided in place (match_self_collision_weight).
    "curobo._src.robot.parser.parser_urdf:UrdfRobotParser.get_link_parameters": "7da2bd10430b",
    "curobo._src.util.cuda_graph_util:GraphExecutor._initialize_cuda_graph": "613616213d47",
    "curobo._src.util.cuda_graph_util:GraphExecutor.reset": "ca8f3e8198aa",
    "curobo._src.optim.components.gradient_opt_core:GradientOptCore.reset_cuda_graph": "40d20cdb0418",
    "curobo._src.optim.components.gradient_opt_core:GradientOptCore._optimize_impl": "1634e63a7e35",
    "curobo._src.motion.motion_planner:MotionPlanner.reset_seed": "f32bf99454e3",
    "curobo._src.optim.components.gradient_opt_core:GradientOptCore.finish_init": "fc3f9cfeb449",
    "curobo._src.graph_planner.rrt.planner_bi_rrt:BiRRTPlanner.reset_seed": "bdde359ca6c5",
    "curobo._src.graph_planner.rrt.planner_bi_rrt:BiRRTPlanner.reset_buffer": "9725f68ee367",
    "curobo._src.transition.robot_state_transition:RobotStateTransition.compute_augmented_state": "b850477475b9",
    "curobo._src.transition.robot_state_transition:RobotStateTransition._create_dynamics": "35ecd3d908e1",
    "curobo._src.util.warp:get_warp_device_stream": "ba0736c58155",
    "curobo._src.robot.kinematics.kinematics:Kinematics._forward": "c77db1c18ed6",
    "curobo._src.curobolib.backends.cuda_core_backend.kinematics:launch_kinematics_link_wrench_backward": "21403a994f1a",
    "curobo._src.robot.dynamics.dynamics:Dynamics.compute_inverse_dynamics": "88bc59d7b638",
    "curobo._src.robot.dynamics.dynamics:Dynamics.setup_batch_size": "97ad5363c514",
    "curobo._src.transition.robot_state_transition:RobotStateTransition.update_batch_size": "3bc6845a9d94",
    "curobo._src.solver.solver_trajopt:TrajOptSolver.get_all_rollout_instances": "284a926d8db7",
    "curobo._src.solver.solver_core:SolverCore.get_all_rollout_instances": "87a2594a222f",
    "curobo._src.rollout.cost_manager.cost_manager_robot:RobotCostManager.compute_costs": "06ce73fe202f",
    "curobo._src.rollout.cost_manager.cost_manager_robot:RobotCostManager.initialize_from_config": "ec3eec69c8a9",
    "curobo._src.rollout.rollout_robot:RobotRollout._compute_costs_and_constraints_metrics_impl": "3d118af0e36e",
    "curobo._src.rollout.metrics:CostsAndConstraints.get_feasible": "8cdb036e3dde",
    "curobo._src.solver.processor_trajopt_result:TorchTrajOptResultProcessor._process_candidate_metrics": "1f27e7bc8857",
    "curobo._src.collision.attachment_manager:AttachmentManager.attach": "decf92a8d1f3",
    "curobo._src.collision.attachment_manager:AttachmentManager._obstacles_to_trimesh": "db3f10e800cf",
    "curobo._src.collision.attachment_manager:AttachmentManager.update": "70e3f1f9c584",
    "curobo._src.curobolib.backends.cuda_core_backend.kernel_cache:CudaCoreKernelCache._compile_kernel": "b7e2fc3d8b5f",
    "curobo._src.trajectory.trajectory_seed_fitter:BSplineTimeOptimalSeedFitter.fit": "78d1e8060f8b",
    "curobo._src.trajectory.trajectory_seed_fitter:BSplineTimeOptimalSeedFitter._fit_fixed_shape": "c2546d5ca902",
    "curobo._src.solver.solver_trajopt:TrajOptSolver._solve_impl": "096e8b248271",
    "curobo._src.solver.solver_trajopt:TrajOptSolver._process_optimization_result": "0dd0487620a0",
    "curobo._src.motion.motion_planner:MotionPlanner.plan_cspace": "77951b145742",
    "curobo._src.motion.motion_planner:MotionPlanner._get_graph_seed_trajectories": "58aad5fbb859",
    "curobo._src.motion.motion_planner:MotionPlanner._reset_graph_telemetry": "632a35475dbd",
    "curobo._src.motion.motion_planner:GraphCallTelemetry.from_result": "137ec47c56a5",
    "curobo._src.graph_planner.rrt.planner_bi_rrt:BiRRTPlanner._generate_proposal_batch": "45e7337ef284",
    "curobo._src.graph_planner.rrt.planner_bi_rrt:BiRRTPlanner._run_growth_steps": "e623d3db40d7",
    "curobo._src.graph_planner.rrt.planner_bi_rrt:BiRRTPlanner._sample_batched": "ccf5ed03dc40",
    # The sphere-pair table kept per distinct input (_patch_self_collision_table): it reads its arguments alone.
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg.create_from_link_pairs": "f5bb80e1a9c0",
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg"
    ".compute_sphere_pair_distance_with_link_pair_ignores": "8deb12b76adf",
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg"
    ".create_from_sphere_pair_distances": "e6ecd56d6a2b",
}

_KERNEL_CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "cutamp", "nvrtc")


def sphere_position_vjp(kin, grad_spheres: torch.Tensor) -> torch.Tensor:
    """Map sphere forces from the latest default-environment FK to joint gradients with one warp per frame.

    The default multi-warp kernel adds forces on each link with unordered float atomics.
    A single warp gives GN the same collision row during eager execution and graph replay.
    """
    from curobo._src.curobolib.backends.cuda_core_backend.kinematics import launch_kinematics_link_wrench_backward

    cfg, buf = kin.kinematics_config, kin._buffers
    batch, horizon, num_spheres, _ = grad_spheres.shape
    grad_q = torch.empty_like(buf["grad_out_q"])
    # FK allocates the fallback pose and CoM cotangents once as zeros. Its backward only reads them.
    launch_kinematics_link_wrench_backward(
        grad_q, buf["grad_in_link_pos"], buf["grad_in_link_quat"], grad_spheres.contiguous(), buf["grad_in_com"],
        buf["batch_com"], buf["batch_cumul_mat"], cfg.link_spheres, cfg.link_masses_com, cfg.joint_map_type,
        cfg.joint_link_influence_words, cfg.joint_links_data, cfg.joint_links_offsets, cfg.joint_offset_map,
        cfg.tool_frame_map, cfg.link_sphere_idx_map, buf["idxs_env"], batch * horizon, horizon, cfg.num_envs,
        cfg.num_dof, num_spheres, compute_com=False, backward_threads=32,
    )
    return grad_q


# TODO: file upstream issue against cuRobo. RobotCostManager.compute_costs (cost_manager_robot.py) evaluates only its
# six hardcoded costs (tool_pose, tool_relative_transform, tool_velocity_limit, cspace, self_collision,
# scene_collision); register_cost adds to the registry but compute_costs never calls the new cost, and the cost
# config forces the manager's class. Until cuRobo grows a generic dispatch loop, wrap each manager's compute_costs.
def add_extra_cost(planner, name: str, cost) -> None:
    """Add ``cost`` as ``name`` to the cost manager of each trajopt optimizer rollout of the MotionPlanner ``planner``,
    evaluated after cuRobo's own costs on the full state. Their metrics cost managers never run (nothing calls an
    optimizer's compute_metrics), so they keep cuRobo's six."""
    for manager in (rollout.cost_manager for rollout in planner.trajopt_solver.optimizer_rollouts):
        def with_extra(state, cost_collection=None, goal=None, _compute=manager.compute_costs, **kwargs):
            cc = _compute(state, cost_collection=cost_collection, goal=goal, **kwargs)
            if cost.enabled:
                cc.add(cost.forward(state), name)
            return cc

        manager.compute_costs = with_extra


def add_success_constraint(planner, name: str, fn: Callable) -> None:
    """Add ``fn(state)`` ``[B, H]`` (zero on a frame that passes, positive on one that fails) as the constraint
    ``name`` of trajopt's success test on the interpolated frames (``interpolated_rollout``'s constraint manager): the
    frames ``plan_cspace`` returns (``get_interpolated_plan``; ``TrajOptSolver._finalize_result`` interpolates the
    same knots at the same dt as the test) and the balance gate checks. cuRobo calls a frame feasible only when every
    constraint is at most 0 (``CostsAndConstraints.get_feasible``), and a seed a success only when every frame of
    both its own trajectory and its interpolated one is (``TrajOptResultProcessor._process_candidate_metrics``); it
    ranks seeds and retries attempts on that, so ``plan_cspace`` goes on to its next attempt. The test on trajopt's
    own frames (``metrics_rollout``) does not get it: those are not what is executed, and held to it, the shelf's
    place approach failed 20 attempts on own frames up to 3 mm outside while its interpolated frames were inside."""
    manager = planner.trajopt_solver.additional_metrics_rollouts["interpolated_rollout"].metrics_constraint_manager

    def with_constraint(state, cost_collection=None, goal=None, _compute=manager.compute_costs, **kwargs):
        cc = _compute(state, cost_collection=cost_collection, goal=goal, **kwargs)
        cc.add(fn(state).unsqueeze(-1), name)  # [batch, horizon, 1], as cuRobo's metrics stack them
        return cc

    manager.compute_costs = with_constraint


def time_moving_starts(planner) -> None:
    """Time the ``plan_cspace`` trajectories of the MotionPlanner ``planner`` that start while the robot still moves (an
    arm motion after a step) at their own interval, the start's speed and acceleration kept in the solve, its costs and
    its success tests.

    A B-spline's first knots stand off a moving start by its speed times the knot interval, four sample intervals.
    cuRobo takes the sample interval at a wrong value in three places, which a start at rest never shows: 1.0 s where
    it fits the seeds (``BSplineTimeOptimalSeedFitterCfg.trajectory_dt``) and where it first estimates their pace
    (``_solve_impl``'s ``_seed_dt_buffer``), and the interval of the optimization where it re-times the result
    (``_process_optimization_result``, which corrects that for a moving start only with timeopt on, and
    get_motion_planner turns that off). The trajectories' own sample interval is 0.045-0.14 s. So, unpatched, joint
    jerk, acceleration and position limits fail near the start. The seeds are fitted from rest, whose first knots are
    the same at any interval; each solve's first pace is estimated at the interval the fit needs (``plan_cspace`` fits
    before every solve); and a result's interval is lengthened to what it needs at that interval's own first knots.
    With joints at 0.05-0.15 rad/s and three attempts, 12 of 12 arm moves from home planned on the T2 (2 without the
    last part) and 11 of 12 on the T1 (5); of 19 pick approaches recorded right after a step on the T2, all failing
    unpatched, 12 plan."""
    from curobo.types import JointState

    fitter, solver = planner.graph_seed_fitter, planner.trajopt_solver
    fit, judge, cfg = fitter.fit, solver._process_optimization_result, solver.config
    solver._seed_dt_buffer = fitter.last_required_dt.view(1, -1)  # [1, lanes], written in place by every fit

    def from_rest(target_position, start_state, goal_position):
        return fit(target_position, JointState(position=start_state.position), goal_position)

    def at_own_boundary(actions, batch_size, num_seeds, *, dt=None):
        def needed():  # cuRobo's own call there; it returns one reused buffer
            return solver.metrics_rollout.compute_time_scaled_dt_from_action(
                actions.detach(), solver.transition_model.get_state_bounds(), epsilon=1e-3,
                minimum_dt=cfg.minimum_trajectory_dt, maximum_dt=cfg.maximum_trajectory_dt,
            ).view(batch_size, num_seeds).clone()

        if dt is None:
            dt = needed()
            solver._update_trajectory_dt(dt)
            dt = torch.maximum(dt, needed())
        return judge(actions, batch_size, num_seeds, dt=dt)

    fitter.fit = from_rest
    solver._process_optimization_result = at_own_boundary


def match_self_collision_weight(planner) -> None:
    """Give trajopt's self-collision cost its scene-collision weight on every optimizer of the MotionPlanner
    ``planner``: a robot link is as solid as a table.

    cuRobo's settings say 1e4 for the robot's own links and 1e5 for the scene (``lbfgs_bspline_trajopt.yml``), and
    ``RobotCostManager.initialize_from_config`` divides the first by trajopt's interpolation steps (4) in place, on
    the settings object every manager built from it shares: the two optimizers hold 2500 and 156.25. There the
    optimum trades a few millimetres of overlap for a smoother path: on three recorded arm motions it left the idle
    thumb 4 to 8 mm inside the hip's sphere, or the hand 19 mm inside the knee's, and the success test refused them.
    Replays of those solves with one weight on both optimizers: none planned at 2500, one at 1e4, two at 2.5e4, all
    three at 1e5, at the first attempt. The success test's own managers judge overlap at any weight and stay."""
    for rollout in planner.trajopt_solver.optimizer_rollouts:
        manager = rollout.constraint_manager
        manager.get_cost("self_collision")._weight.copy_(manager.get_cost("scene_collision")._weight)


def set_rrt_draw(planner, draw: Callable) -> None:
    """Make the RRT of the MotionPlanner ``planner`` grow toward ``draw(samples, starts, goals, step)`` (``[B, S, D]``)
    instead of cuRobo's own ``samples``: its uniform batch ``[B, S, D]`` for the growth step ``step`` (from 0, counted
    on through the extension steps), with each lane's start and goal ``[B, D]``. cuRobo offers two draws by name
    (``BiRRTConfig.sampling_policy``: uniform over the joint limits, or an ellipsoid that turns uniform wherever a
    sample leaves the limits) and no hook for another."""
    rrt = planner.graph_planner
    own = rrt._generate_proposal_batch

    def generate(batch_size, starts, goals, iteration):
        return draw(own(batch_size, starts, goals, iteration), starts, goals, iteration)

    rrt._generate_proposal_batch = generate


def skip_pathless_rrt(planner) -> None:
    """Make a planning call of the MotionPlanner ``planner`` stop once an RRT call of it has found no path on any
    lane: that try still solves, from the seeds cuRobo fits to the straight line for a lane without a path, and every
    later try of the planning call is skipped (``plan_cspace`` skips a try whose seed request returns None).

    The near-line draw (``cutamp.motion.near_line``) is a fixed schedule around a fixed line, so a repeat draws new
    points from the same places: in 33 recorded planning calls the RRT found a path on every call or on none, 0 paths
    in the 126 repeats after a pathless call. The later tries would then solve again from the same
    seeds, and such a solve returns the same trajectory: on the sweep and raised scenes no planning call planned on
    a later try than its pathless one, 19 solves a failing call for nothing. The pathless try's own solve stays: a
    planner's first solve after it is built or reset (the try before it) can fail where the same solve then plans.

    cuRobo appends one record per RRT call and starts every planning call with a new list of them
    (``_reset_graph_telemetry``), so a pathless record is the list's last only within the planning call that made it.

    This holds only where every try of a planning call asks with the same start and goals, as ``plan_cspace`` does,
    the one planning call cuTAMP makes. ``plan_pose`` solves its IK again each try, so its goals change, and a
    search that found nothing for one try's goals says nothing of the next."""
    own = planner._get_graph_seed_trajectories

    def seeds(*args, **kwargs):
        calls = planner._last_graph_call_telemetry
        return None if calls and not calls[-1].success else own(*args, **kwargs)

    planner._get_graph_seed_trajectories = seeds


def reset_planner(planner) -> None:
    """Make the used MotionPlanner ``planner`` plan what a fresh one would: cuRobo's own seed reset (the IK's and
    trajopt's seeds, the RRT's tree and samples), and each trajopt optimizer's graph of its iterations dropped, so the
    next solve captures it again.

    That capture's three warm-up runs move the optimizer's best tracker, L-BFGS history and line search before the
    first real iteration, so a fresh planner's first solve is not a warm one's (0.02-0.04 rad apart on blocks
    reaches). cuRobo guards its initial-state graph against this (``GradientOptCore.reinitialize``), not this one. The
    executor is reset directly, with the iteration state ``GradientOptCore.reset_cuda_graph`` drops with it: that
    method would re-capture every graph, and the runtime switch it sits behind is off. Every other graph, and the
    planner's other state, leaves a plan as a fresh planner's (test_approach_segments' reuse tests)."""
    planner.reset_seed()
    for optimizer in planner.trajopt_solver.optimizer.optimizers:
        core = optimizer._core
        core._continuation_state = core._iteration_state = None
        executor = core._executors.get("_opt_iters")  # none on an eager optimizer (GradientOptCore.finish_init)
        if executor is not None:
            executor.reset()


@dataclass
class FloorRobotState(RobotState):
    """cuRobo's ``RobotState`` with RNEA's first-pass torques, ``free_joint_torque``, beside the second pass's
    ``joint_torque`` (``set_external_wrench_fn``). A CUDA graph that takes a state as input (the interpolated
    trajectory's success test) clones it and copies each call's into it by the state's own ``clone`` and ``copy_``, so
    these carry the field."""

    free_joint_torque: torch.Tensor | None = None

    def clone(self):
        return FloorRobotState(**vars(super().clone()), free_joint_torque=self.free_joint_torque.clone())

    def copy_(self, other):
        super().copy_(other)
        self.free_joint_torque.copy_(other.free_joint_torque)
        return self

    def detach(self):
        return FloorRobotState(**vars(super().detach()), free_joint_torque=self.free_joint_torque.detach())


def set_external_wrench_fn(transition, fn: Callable) -> None:
    """Make one ``RobotStateTransition`` run RNEA twice, the second time with the links' external wrenches.

    ``compute_augmented_state`` first runs as cuRobo wrote it (free RNEA on ``transition.robot_dynamics``, FK); then
    ``f_ext = fn(joint_state, kinematics_state, tau_free)`` ``[B, H, n_links, 6]`` (Dynamics' layout), and the torques
    of ``compute_inverse_dynamics(joint_state, f_ext=f_ext)`` on a second Dynamics replace the free ones, which the
    state keeps as ``free_joint_torque`` (a :class:`FloorRobotState`; the floor's wrench: the ZMP cost reads it).
    Gradients flow through both passes and ``f_ext``, so the torques' slope counts the floor's push and the ZMP's is
    exact. The second pass has its own Dynamics because a Dynamics keeps one torque buffer and one forward cache, which
    a second call on it overwrites before the first call's backward reads them; read that way the ZMP's slope is 5.8
    times off. It is made as cuRobo makes the first (``_create_dynamics``, at the transition's batch size),
    kept as ``transition.floor_dynamics``, and sized with the first wherever cuRobo sizes that one
    (``update_batch_size`` calls its ``setup_batch_size``) or grows it (a call larger than its buffers), its ``f_ext``
    gradient buffer included: a call that fits the first's buffers fits its, so it never reallocates a buffer a
    captured graph reads unless the first does too.
    cuRobo has the ``f_ext`` argument but no hook for it in the transition."""
    compute = type(transition).compute_augmented_state
    first, second = transition.robot_dynamics, transition._create_dynamics()

    def size_second(batch_size, horizon):
        # Dynamics would allocate it on the first call whose f_ext needs a gradient: inside a capture, or after one.
        second._grad_f_ext_buffer = torch.zeros((batch_size * horizon, second._n_links, 6),
                                                device=second._tau_buffer.device, dtype=torch.float32)

    def setup_both(batch_size, horizon=1):
        type(first).setup_batch_size(first, batch_size, horizon)
        second.setup_batch_size(batch_size, horizon)
        size_second(batch_size, horizon)

    size_second(transition.batch_size, transition.config.horizon)
    first.setup_batch_size = setup_both
    transition.floor_dynamics = second

    def two_pass(state_seq, idxs_env=None):
        state = compute(transition, state_seq, idxs_env)
        rows = first._tau_buffer.shape[0]
        if second._grad_f_ext_buffer.shape[0] < rows:  # the first grew on this call, the second grows on it too
            size_second(rows, 1)
        f_ext = fn(state.joint_state, state.cuda_robot_model_state, state.joint_torque)
        return FloorRobotState(joint_state=state.joint_state, cuda_robot_model_state=state.cuda_robot_model_state,
                               joint_torque=second.compute_inverse_dynamics(state.joint_state, f_ext=f_ext),
                               free_joint_torque=state.joint_torque)

    transition.compute_augmented_state = two_pass


def _patch_mass_floor() -> None:
    """cuRobo's URDF parser weighs a link with no inertial at 0.01 kg, and scales its default inertia to that mass. The
    T1 has 11 such links (``world`` and 10 gripper links), 0.11 kg that the CoM and RNEA would count. Here they weigh 0,
    with zero inertia; YAML extra links keep cuRobo's values. An inertial with mass <= 0, which no URDF here has, keeps
    cuRobo's 0.01 kg floor."""
    from curobo._src.robot.parser.parser_urdf import UrdfRobotParser

    get_link_parameters = UrdfRobotParser.get_link_parameters

    def no_mass_floor(self, link_name: str, base=False):
        params = get_link_parameters(self, link_name, base)
        if self.extra_links and link_name in self.extra_links:
            return params
        if self._robot.link_map[link_name].inertial is None:
            params.link_mass, params.link_inertia = 0.0, np.zeros(6)
        return params

    no_mass_floor.__wrapped__ = get_link_parameters  # what _check_curobo_sources fingerprints
    UrdfRobotParser.get_link_parameters = no_mass_floor


def _patch_warp_streams() -> None:
    """One ``wp.Stream`` per CUDA stream. cuRobo calls ``wp.stream_from_torch`` on every kernel launch
    (``get_warp_device_stream``), and in warp 1.16.0 each call makes a new wrapper that registers its stream in the
    process-global native map ``g_streams`` (warp.cu), which has no lock, and whose ``__del__`` erases it; warp's
    ctypes calls release the GIL, so two threads launching at once race on that map (heap corruption: "malloc():
    unaligned tcache chunk detected", SIGSEGV). Kept wrappers are never erased mid-run."""
    import warp as wp

    stream_from_torch = wp.stream_from_torch
    streams, lock = {}, threading.Lock()

    def cached(stream_or_device=None):
        if not isinstance(stream_or_device, torch.cuda.Stream):
            return stream_from_torch(stream_or_device)
        key = (stream_or_device.device_index, stream_or_device.cuda_stream)
        stream = streams.get(key)
        if stream is None:
            with lock:
                stream = streams.get(key)
                if stream is None:
                    stream = streams[key] = stream_from_torch(stream_or_device)
        return stream

    wp.stream_from_torch = cached


@functools.lru_cache(maxsize=None)
def _tree_digest(path: str) -> str:
    """sha256 of the names and contents of every file under ``path``."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            file = os.path.join(root, name)
            h.update(file.encode())
            with open(file, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def _patch_kernel_disk_cache() -> None:
    """Keep the cubins cuRobo compiles on disk, in ``_KERNEL_CACHE_DIR``. cuRobo keeps its NVRTC kernels in memory only
    (``CudaCoreKernelCache.compiled_kernels``), so every process recompiles its ~29 on the first plan, 3.35-3.9 s.
    ``_compile_kernel`` imports ``cuda.core.Program`` on each call, so a subclass takes its place there. A cubin is
    keyed on all that goes into it: the source, every ProgramOptions field (its repr shows only name and arch), the
    kernel names, every file under the include paths, and the cuda.core and NVRTC versions, so an edited header or a
    new toolchain compiles afresh. The cache never fails a compile: a key it can't build compiles uncached, and an entry
    whose kernels don't load is compiled again and replaced. Deleting the directory clears it."""
    import cuda.core

    def include_digests(options, digest):
        includes = options.include_path or ()
        return [digest(str(inc)) for inc in ([includes] if isinstance(includes, (str, os.PathLike)) else includes)]

    class CachedProgram(cuda.core.Program):
        def __init__(self, code, code_type, options=None):
            super().__init__(code, code_type, options=options)
            self._args = (code, code_type, options)

        def compile(self, target_type, name_expressions=(), logs=None):
            code, code_type, options = self._args
            if target_type != "cubin" or not name_expressions:  # a hit is checked by loading its named kernels
                return super().compile(target_type, name_expressions, logs)
            try:
                from cuda.bindings import nvrtc

                digests = include_digests(options, _tree_digest)
                key = (code, code_type, sorted(vars(options).items()), tuple(name_expressions), digests,
                       cuda.core.__version__, nvrtc.nvrtcVersion()[1:])
                path = os.path.join(_KERNEL_CACHE_DIR, hashlib.sha256(repr(key).encode()).hexdigest() + ".pkl")
            except Exception:  # an unreadable file under an include path, say
                return super().compile(target_type, name_expressions, logs)
            try:
                with open(path, "rb") as f:
                    cubin, symbols = pickle.load(f)
                mod = cuda.core.ObjectCode.from_cubin(cubin, symbol_mapping=symbols)
                for name in name_expressions:
                    mod.get_kernel(name)  # from_cubin loads lazily: a bad entry fails here, not in cuRobo
                return mod
            except Exception:  # not cached yet, or unusable
                pass
            mod = super().compile(target_type, name_expressions, logs)
            try:
                # _tree_digest keeps the first digest a process takes; a header edited since then went into this cubin,
                # which the key would misdescribe, so it isn't stored.
                if include_digests(options, _tree_digest.__wrapped__) == digests:
                    os.makedirs(_KERNEL_CACHE_DIR, exist_ok=True)
                    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump((bytes(mod.code), dict(mod.symbol_mapping)), f)
                    os.replace(tmp, path)  # atomic: a process compiling the same kernel never reads half a file
            except Exception:  # an unwritable cache costs the next process this compile, nothing more
                pass
            return mod

    cuda.core.Program = CachedProgram


def _patch_self_collision_table() -> None:
    """Compute cuRobo's sphere-pair table once per distinct input. Every Kinematics build makes it again
    (``SelfCollisionKinematicsCfg.create_from_link_pairs``: Python loops over the link pairs), 0.34 s on the T2, and it
    is a function of the collision spheres, the ignored pairs and the padding alone, which a stance does not change:
    the motion stage's rebuild after each step (``PredictedSteppedMotion.configure_stance``) and each fallback planner
    built made the same table, 40 times over the 19 benchmark scenes (12.9 s). A build with inputs seen before gets a
    deep copy, its own tensors."""
    from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg

    create = SelfCollisionKinematicsCfg.create_from_link_pairs
    tables, lock = {}, threading.Lock()  # ponytail: never emptied; one small table per robot and padding

    def kept(collision_link_names, link_name_to_sphere_index, self_collision_link_pair_ignores,
             self_collision_link_padding, all_link_spheres, link_index_to_sphere_index, device_cfg):
        args = (collision_link_names, link_name_to_sphere_index, self_collision_link_pair_ignores,
                self_collision_link_padding, all_link_spheres, link_index_to_sphere_index, device_cfg)
        key = pickle.dumps((list(collision_link_names), sorted(link_name_to_sphere_index.items()),
                            sorted((k, list(v)) for k, v in self_collision_link_pair_ignores.items()),
                            sorted(self_collision_link_padding.items()), str(device_cfg.device), str(device_cfg.dtype),
                            *((str(t.dtype), tuple(t.shape), t.detach().cpu().numpy().tobytes())
                              for t in (all_link_spheres, link_index_to_sphere_index))))
        with lock:
            if key not in tables:
                tables[key] = create(*args)
            return copy.deepcopy(tables[key])

    kept.__wrapped__ = create  # what _check_curobo_sources fingerprints
    SelfCollisionKinematicsCfg.create_from_link_pairs = staticmethod(kept)


def _check_curobo_sources() -> None:
    for path, digest in _PINNED_SOURCES.items():
        module, qualname = path.split(":")
        obj = importlib.import_module(module)
        for name in qualname.split("."):
            obj = getattr(obj, name)
        found = hashlib.sha1(inspect.getsource(inspect.unwrap(obj)).encode()).hexdigest()[:12]
        if found != digest:
            raise RuntimeError(
                f"cuTAMP patches NVlabs cuRobo v0.9.0 ({CUROBO_COMMIT[:7]}), and this cuRobo's {qualname} is not that "
                f"version's (source sha1 {found}, expected {digest}). Install cuRobo v0.9.0, or re-audit "
                "cutamp/_curobo_internals.py against this version and update _PINNED_SOURCES.")


def _keep_tuned_kernels() -> None:
    """Make a process use the Triton configs an earlier one tuned for cuRobo's compiled functions instead of tuning
    them again.

    cuRobo compiles with coordinate-descent tuning (``get_torch_compile_options``), and inductor saves each kernel's
    tuned config. On a hit in inductor's graph cache, torch 2.9.1 reloads each kernel as a static autotuner whose
    recheck of those configs (``CachingAutotuner.recheck_autotune_cache``) keeps a saved config only for a kernel
    with more than one candidate, so cuRobo's single-candidate kernels are tuned again in every process: 11 on the
    T2's first motion-stage solve, 2.3 s. With static launching off, inductor loads each kernel from its source,
    where the saved config is read (``check_autotune_cache``). Tuning times its candidates, so its pick can change
    from process to process (3 of those 11 kernels did between two runs); with this, a process keeps the last pick.

    The price: a kernel launched outside a captured CUDA graph goes through Triton's launcher, not the static one.
    On the T2 (blocks at 0.75 m, seed 0) the two kernel launches of trajopt's eager rollout took 24.1 us
    per warm call against 22.9 us with static launching (300 calls), and the run's 248 uncaptured launches after each
    kernel's first took 3.7 ms against 3.4 ms; the first calls, where tuning happens, took 2.08 s against 3.02 s."""
    import torch._inductor.config

    torch._inductor.config.use_static_cuda_launcher = False


def install_curobo_patches() -> None:
    """Check the cuRobo sources, then apply the warp-stream, parser, kernel-cache and self-collision-table patches and
    keep the tuned kernels (``import cutamp`` runs it once)."""
    _check_curobo_sources()
    _patch_warp_streams()
    _patch_mass_floor()
    _patch_kernel_disk_cache()
    _patch_self_collision_table()
    _keep_tuned_kernels()

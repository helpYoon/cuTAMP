"""Every change cuTAMP makes to NVlabs cuRobo v0.9.0, and the helpers that reach past its public API."""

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
    # sha1[:12] of the source at CUROBO_COMMIT of each cuRobo function a patch here wraps or relies on.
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
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg.create_from_link_pairs": "f5bb80e1a9c0",
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg"
    ".compute_sphere_pair_distance_with_link_pair_ignores": "8deb12b76adf",
    "curobo._src.robot.types.self_collision_params:SelfCollisionKinematicsCfg"
    ".create_from_sphere_pair_distances": "e6ecd56d6a2b",
}

_KERNEL_CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "cutamp", "nvrtc")


def sphere_position_vjp(kin, grad_spheres: torch.Tensor) -> torch.Tensor:
    """Return the joint gradients of sphere forces at the latest FK, summed in a fixed order by one warp per frame."""
    from curobo._src.curobolib.backends.cuda_core_backend.kinematics import launch_kinematics_link_wrench_backward

    cfg, buf = kin.kinematics_config, kin._buffers
    batch, horizon, num_spheres, _ = grad_spheres.shape
    grad_q = torch.empty_like(buf["grad_out_q"])
    # The pose and CoM cotangents are FK's zero buffers, which the backward only reads.
    launch_kinematics_link_wrench_backward(
        grad_q, buf["grad_in_link_pos"], buf["grad_in_link_quat"], grad_spheres.contiguous(), buf["grad_in_com"],
        buf["batch_com"], buf["batch_cumul_mat"], cfg.link_spheres, cfg.link_masses_com, cfg.joint_map_type,
        cfg.joint_link_influence_words, cfg.joint_links_data, cfg.joint_links_offsets, cfg.joint_offset_map,
        cfg.tool_frame_map, cfg.link_sphere_idx_map, buf["idxs_env"], batch * horizon, horizon, cfg.num_envs,
        cfg.num_dof, num_spheres, compute_com=False, backward_threads=32,
    )
    return grad_q


# TODO: file a cuRobo issue that RobotCostManager.compute_costs runs only its six hardcoded costs.
def add_extra_cost(planner, name: str, cost) -> None:
    """Add ``cost`` as ``name`` to the cost manager of each trajopt optimizer rollout of ``planner``."""
    for manager in (rollout.cost_manager for rollout in planner.trajopt_solver.optimizer_rollouts):
        def with_extra(state, cost_collection=None, goal=None, _compute=manager.compute_costs, **kwargs):
            cc = _compute(state, cost_collection=cost_collection, goal=goal, **kwargs)
            if cost.enabled:
                cc.add(cost.forward(state), name)
            return cc

        manager.compute_costs = with_extra


def add_success_constraint(planner, name: str, fn: Callable) -> None:
    """Add ``fn(state)`` ``[B, H]``, positive on a failing frame, to trajopt's success test on interpolated frames."""
    manager = planner.trajopt_solver.additional_metrics_rollouts["interpolated_rollout"].metrics_constraint_manager

    def with_constraint(state, cost_collection=None, goal=None, _compute=manager.compute_costs, **kwargs):
        cc = _compute(state, cost_collection=cost_collection, goal=goal, **kwargs)
        cc.add(fn(state).unsqueeze(-1), name)  # [batch, horizon, 1], as cuRobo's metrics stack them
        return cc

    manager.compute_costs = with_constraint


def time_moving_starts(planner) -> None:
    """Make ``planner``'s ``plan_cspace`` time a trajectory that starts in motion at its own sample interval."""
    from curobo.types import JointState

    fitter, solver = planner.graph_seed_fitter, planner.trajopt_solver
    fit, judge, cfg = fitter.fit, solver._process_optimization_result, solver.config
    solver._seed_dt_buffer = fitter.last_required_dt.view(1, -1)  # [1, lanes], written in place by every fit

    def from_rest(target_position, start_state, goal_position):
        return fit(target_position, JointState(position=start_state.position), goal_position)

    def at_own_boundary(actions, batch_size, num_seeds, *, dt=None):
        def needed():  # cuRobo's own interval estimate, cloned out of its reused buffer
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
    """Give trajopt's self-collision cost its scene-collision weight on every optimizer of ``planner``."""
    for rollout in planner.trajopt_solver.optimizer_rollouts:
        manager = rollout.constraint_manager
        manager.get_cost("self_collision")._weight.copy_(manager.get_cost("scene_collision")._weight)


def set_collision_margin(planner, margin: float) -> None:
    """Set the scene-collision margin [m] of each trajopt optimizer rollout of ``planner``."""
    for rollout in planner.trajopt_solver.optimizer_rollouts:
        rollout.constraint_manager.config.update_collision_activation_distance(margin)


def set_rrt_draw(planner, draw: Callable) -> None:
    """Make ``planner``'s RRT grow toward ``draw(samples, starts, goals, step)`` instead of cuRobo's uniform samples."""
    rrt = planner.graph_planner
    own = rrt._generate_proposal_batch

    def generate(batch_size, starts, goals, iteration):
        return draw(own(batch_size, starts, goals, iteration), starts, goals, iteration)

    rrt._generate_proposal_batch = generate


def skip_pathless_rrt(planner) -> None:
    """Make a planning call of ``planner`` skip its later tries once one of its RRT calls finds no path on any lane."""
    own = planner._get_graph_seed_trajectories

    def seeds(*args, **kwargs):
        calls = planner._last_graph_call_telemetry
        return None if calls and not calls[-1].success else own(*args, **kwargs)

    planner._get_graph_seed_trajectories = seeds


def reset_planner(planner) -> None:
    """Make the used MotionPlanner ``planner`` plan as a fresh one would, by resetting its seeds and graphs."""
    planner.reset_seed()
    for optimizer in planner.trajopt_solver.optimizer.optimizers:
        core = optimizer._core
        core._continuation_state = core._iteration_state = None
        executor = core._executors.get("_opt_iters")  # None on an eager optimizer
        if executor is not None:
            executor.reset()


@dataclass
class FloorRobotState(RobotState):
    """cuRobo's ``RobotState`` plus ``free_joint_torque``, RNEA's torques without the links' external wrenches."""

    free_joint_torque: torch.Tensor | None = None

    def clone(self):
        return FloorRobotState(**vars(super().clone()), free_joint_torque=self.free_joint_torque.clone())

    def copy_(self, other):
        super().copy_(other)
        self.free_joint_torque.copy_(other.free_joint_torque)
        return self


def set_external_wrench_fn(transition, fn: Callable) -> None:
    """Make ``transition`` run RNEA a second time, on its own Dynamics, with the link wrenches ``fn`` returns."""
    compute = type(transition).compute_augmented_state
    first, second = transition.robot_dynamics, transition._create_dynamics()

    def size_second(batch_size, horizon):
        # Sizes the second Dynamics' f_ext gradient buffer ahead of any graph capture.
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
        if second._grad_f_ext_buffer.shape[0] < rows:  # grow the second's buffer with the first's
            size_second(rows, 1)
        f_ext = fn(state.joint_state, state.cuda_robot_model_state, state.joint_torque)
        return FloorRobotState(joint_state=state.joint_state, cuda_robot_model_state=state.cuda_robot_model_state,
                               joint_torque=second.compute_inverse_dynamics(state.joint_state, f_ext=f_ext),
                               free_joint_torque=state.joint_torque)

    transition.compute_augmented_state = two_pass


def _patch_mass_floor() -> None:
    """Make cuRobo's URDF parser give a URDF link with no inertial zero mass and inertia instead of 0.01 kg."""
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
    """Reuse one ``wp.Stream`` per CUDA stream so that threads do not race on warp's unlocked stream map."""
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
    """Keep the cubins cuRobo compiles on disk in ``_KERNEL_CACHE_DIR``, keyed on everything that goes into them."""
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
            except Exception:  # a key that cannot be built compiles uncached
                return super().compile(target_type, name_expressions, logs)
            try:
                with open(path, "rb") as f:
                    cubin, symbols = pickle.load(f)
                mod = cuda.core.ObjectCode.from_cubin(cubin, symbol_mapping=symbols)
                for name in name_expressions:
                    mod.get_kernel(name)  # from_cubin loads lazily, so a bad entry fails here
                return mod
            except Exception:  # not cached yet, or unusable
                pass
            mod = super().compile(target_type, name_expressions, logs)
            try:
                # A cubin built from headers edited since the key's digest is not stored.
                if include_digests(options, _tree_digest.__wrapped__) == digests:
                    os.makedirs(_KERNEL_CACHE_DIR, exist_ok=True)
                    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump((bytes(mod.code), dict(mod.symbol_mapping)), f)
                    os.replace(tmp, path)  # atomic, so no process reads half a file
            except Exception:  # an unwritable cache only costs a recompile
                pass
            return mod

    cuda.core.Program = CachedProgram


def _patch_self_collision_table() -> None:
    """Make cuRobo compute its self-collision sphere-pair table once per distinct input and hand out deep copies."""
    from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg

    create = SelfCollisionKinematicsCfg.create_from_link_pairs
    tables, lock = {}, threading.Lock()  # ponytail: never emptied, as it holds one small table per robot and padding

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
    """Raise RuntimeError unless every pinned cuRobo source matches its digest."""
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
    """Make a process reuse the Triton configs an earlier one tuned for cuRobo's kernels instead of tuning again."""
    import torch._inductor.config

    torch._inductor.config.use_static_cuda_launcher = False


def install_curobo_patches() -> None:
    """Check the cuRobo sources, then apply this module's process-wide patches."""
    _check_curobo_sources()
    _patch_warp_streams()
    _patch_mass_floor()
    _patch_kernel_disk_cache()
    _patch_self_collision_table()
    _keep_tuned_kernels()

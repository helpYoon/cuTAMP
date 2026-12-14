# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Modifications copyright (c) 2026 Yoonwoo Kim.

"""The planner's outer loop, which searches plans, optimizes each and checks its arm motions."""

import atexit
import gc
import logging
from threading import local
from time import monotonic
from typing import List, Optional

import torch
from curobo.types import DeviceCfg

from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.problem.utils import TAMPEnvironment
from cutamp.utils.experiment_logger import ExperimentLogger
from cutamp.sampling.grasps import GRASP_PROPOSALS, grasp_sets, start_sampler_load, wait_for_sampler_load
from cutamp.motion.motion_solver import play_curobo_motion
from cutamp.robots import load_container, load_t2
from cutamp.robots.model import RobotModel, load_sweep_volume
from cutamp.domain.domain import ARM_OPERATORS
from cutamp.stepping.chart import ROOM, room_postures
from cutamp.stepping.stance import planar
from cutamp.problem.tamp_world import TAMPWorld, check_tamp_world_not_in_collision
from cutamp.task_planning import PlanSkeleton
from cutamp.utils.common import file_version
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import RerunVisualizer, Visualizer

_log = logging.getLogger(__name__)
# Unfreeze the heap at exit so frozen garbage is freed before module teardown.
atexit.register(gc.unfreeze)


def ungrasped(world: TAMPWorld, plan_skeleton: PlanSkeleton, arm: str) -> list:
    """Return the objects ``plan_skeleton`` picks with ``arm`` that have no grasps yet, once each in plan order."""
    names = {}
    for op in plan_skeleton:
        meta = op.operator.metadata
        if meta.action_type != "pick" or meta.arm != arm:
            continue
        name = op.values[0]
        if (name, meta.arm) not in world.grasps:
            names.setdefault(name)
    return [world.get_object(name) for name in names]


def setup_cutamp(
    env: TAMPEnvironment,
    config: TAMPConfiguration,
    q_init: Optional[List[float]] = None,
    *,
    experiment_id: str,
    model: RobotModel,
):
    """Return the run's experiment logger, visualizer, timer and world on ``model``, starting at ``q_init`` or home."""
    # Freeze the heap so the gc.collect() cuRobo runs before each CUDA graph capture skips it.
    gc.unfreeze()
    gc.collect()
    gc.freeze()

    exp_logger = ExperimentLogger(name=experiment_id, config=config)
    exp_logger.save_env(env)

    device_cfg = DeviceCfg()
    robot_container = load_container(model, device_cfg=device_cfg)

    if q_init is None:
        q_init = model.home
    q_init = device_cfg.to_device(q_init)

    # The world starts with no grasps, which run_cutamp makes for each skeleton.
    timer = TorchTimer()
    with timer.time("load_tamp_world", log_callback=_log.info):
        world = TAMPWorld(
            env=env,
            device_cfg=device_cfg,
            robot=robot_container,
            q_init=q_init,
            cuda_graphs=config.cuda_graphs,
        )
        check_tamp_world_not_in_collision(world)
    gc.collect()
    gc.freeze()  # freeze the world too, before the first graph capture

    visualizer = (
        RerunVisualizer(q_init, application_id=env.name, recording_id=experiment_id, model=model)
        if config.enable_visualizer
        else Visualizer(None)
    )
    visualizer.log_tamp_world(world)
    return exp_logger, visualizer, timer, world


def run_cutamp(
    env: TAMPEnvironment,
    config: TAMPConfiguration,
    cost_reducer: CostReducer,
    constraint_checker: ConstraintChecker,
    *,
    experiment_id: str,
):
    """Plan for ``env`` and return the winning motion, its plan's accepted row count and the run's metrics."""
    # The run's seed, read once so the plan search and the sampler share it.
    seed = torch.initial_seed()
    preload = config.curobo_plan
    if preload:
        # Load the grasp sampler in the background during world setup and search.
        start_sampler_load()
    raised = True
    try:
        result = _run_planner(env, config, cost_reducer, constraint_checker, experiment_id, seed=seed)
        raised = False
        return result
    finally:
        if preload:
            wait_for_sampler_load()  # also when no skeleton was reached or setup raised
        try:
            free_cublas_workspaces()  # frees nothing while a captured graph is alive
        except Exception:
            if not raised:
                raise
            # The run's own error is the one to surface, so this one is only logged.
            _log.warning("Freeing cuBLAS workspaces failed after the run raised", exc_info=True)


def free_cublas_workspaces() -> bool:
    """Free torch's cuBLAS workspaces and return True if no captured CUDA graph is alive, else return False."""
    gc.unfreeze()
    gc.collect()
    # type() avoids isinstance's __class__ read, which warns on torch.distributed.reduce_op.
    if any(issubclass(type(obj), torch._C._CUDAGraph) for obj in gc.get_objects()):
        return False
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    return True


_PREDICTOR_CACHE = local()  # each worker thread's landing predictor, since its graph's buffers are its own


def _load_predictor(config, model):
    """Return ``model``'s landing predictor, cached per worker and stream when CUDA graphs are on."""
    from cutamp.stepping.landing_predictor import LandingPredictor

    path = model.step.bundle
    version = file_version(path)
    if version[1] is None or not path.is_file():
        raise FileNotFoundError(f"Landing bundle is unavailable at {path}")
    if config.cuda_graphs:
        stream = torch.cuda.current_stream()
        key = (version, stream.device, stream.cuda_stream)
        if getattr(_PREDICTOR_CACHE, "key", None) == key:
            return _PREDICTOR_CACHE.model
    predictor = LandingPredictor(path, use_cuda_graph=config.cuda_graphs)
    if config.cuda_graphs:
        _PREDICTOR_CACHE.model = predictor
        _PREDICTOR_CACHE.key = key
    return predictor


def _refine_step_schedule(proposal, world, config, reducer, checker, *, initial_state, predictor, timer, visualizer,
                          deadline,
                          lift_cut=False):
    """Optimize a proposed plan and, with ``curobo_plan``, check the arm motions of its valid rows."""
    from cutamp.optimization.loop.plan_optimization import optimize_plan
    from cutamp.motion.step_preview import check_arm_motion

    result = optimize_plan(proposal, world, config, reducer, checker, initial_state=initial_state, predictor=predictor,
                           timer=timer, visualizer=visualizer, deadline=deadline, lift_cut=lift_cut)
    if config.curobo_plan and result.rows:
        result.diagnostics.update(
            check_arm_motion(result.rows, proposal.skeleton, world, checker, timer=timer, deadline=deadline))
    return result


def _run_planner(env, config, reducer, checker, experiment_id, *, seed):
    """Search and refine plans, and return the winning motion, its plan's accepted row count and the metrics."""
    start = monotonic()
    from cutamp.optimization.loop.plan_result import PlanResult, furthest_endpoint

    validate_tamp_config(config)
    model = load_t2()
    initial_state, q_init, predictor = None, None, None
    if env.robot_start == "synthetic_standing":
        from cutamp.stepping.landing_predictor import nominal_landing_dynamics
        from cutamp.stepping.step_validation import StepStateAdapter

        predictor = _load_predictor(config, model)
        context = nominal_landing_dynamics(predictor, 1, model.step.lag)
        initial_state = predictor.standing_start(context)
        q, _ = StepStateAdapter(predictor, model).planner(initial_state.tensors[:6], heading=ROOM)  # the start posture
        q_init = q[0].tolist()
    budget = config.max_loop_dur
    logger, visualizer, timer, world = setup_cutamp(env, config, q_init, experiment_id=experiment_id, model=model)
    deadline = start + budget if budget is not None else None
    timer.start("start_optimization")

    def proposals():
        from cutamp.task_planning.reachability_tests import load_reachability_tests
        from cutamp.task_planning.plan_search import plan_search

        load_start = monotonic()
        options, cache_info = load_reachability_tests(model)
        metrics["step_search"].update(cache_info, load_seconds=monotonic() - load_start, seed=seed)
        if deadline is not None and monotonic() >= deadline:
            return
        incoming = planar(world.stance_soles).detach().cpu().tolist()
        yield from plan_search(options, world, ARM_OPERATORS, incoming, seed=seed, deadline=deadline)

    metrics = {
        "found_solution": False,
        "status": "unresolved",
        "num_satisfying_final": 0,
        "num_optimized_plans": 0,
        "step_attempts": [],
        "step_search": {},
        "search_budget_s": budget,
        "grasp_generation_calls": 0,
        "grasp_proposals_by_object": {},
        "best_soft_cost": None,
        "time_to_first_accepted_s": None,
    }
    if config.curobo_plan:
        metrics.update(motion_plan_success=False, motion_plan_failures=[], motion_plan_attempts=0)
    incumbent = None

    def plan_key(row, step_count):
        return row.max_center_distance_m, step_count, row.soft_cost

    winning_motion = None
    winning_evidence = None
    selected_metrics = {}
    unavailable = None

    def make_grasps(skeleton):
        # Make each hand's grasps for the objects it picks and has none of.
        made = False
        try:
            for arm, path in model.sweep_volume.items():
                objs = ungrasped(world, skeleton, arm)
                if not objs:
                    continue
                counts = {}
                with timer.time("generate_grasps"):
                    sets = grasp_sets(objs, world.device, max_grasps=GRASP_PROPOSALS, counts=counts,
                                      sweep_volume=load_sweep_volume(path))
                    world.grasps.update({(name, arm): s for name, s in sets.items()})
                metrics["grasp_proposals_by_object"].update({f"{name}:{arm}": c for name, c in counts.items()})
                metrics["grasp_generation_calls"] += 1
                made = True
        finally:
            # No background CUDA work may run while the solve captures graphs.
            wait_for_sampler_load()
        if made:
            gc.collect()
            gc.freeze()

    # Plans retried with the grasp cut lifted if the search ends with no plan accepted.
    held = []

    def tries():
        for proposal in proposals():
            yield proposal, False
        if incumbent is None and (deadline is None or monotonic() < deadline):
            for proposal in held:
                yield proposal, True

    candidates = tries()
    while True:
        if deadline is not None and monotonic() >= deadline:
            break
        rank_start = monotonic()
        proposal, lift_cut = next(candidates, (None, False))
        if proposal is None:
            break
        if deadline is not None and monotonic() >= deadline:
            break
        attempt = {
            "skeleton": [op.name for op in proposal.skeleton],
            "orders": list(proposal.orders),
            "step_count": proposal.step_count,
            "rank_seconds": monotonic() - rank_start,
            "arm_approach_m": proposal.arm_approach_m,
            "map_reaches": list(proposal.reach),  # per pick and place, False without a map answer
            "reach_pairs": list(proposal.pairs),  # per pick and place, the stances the search kept
            "reach_distance_m": list(proposal.reach_m),  # None without a target box
            "long_reaches": proposal.long_reaches,  # the picks and places beyond the comfort region
            "cut_lifted": lift_cut,
        }
        metrics["step_attempts"].append(attempt)
        # Every plan needs the landing model.
        if predictor is None and unavailable is None:
            try:
                predictor = _load_predictor(config, model)
            except (FileNotFoundError, RuntimeError, ValueError, KeyError, OSError) as e:
                unavailable = str(e)
        if unavailable is not None:
            result = PlanResult([], None, "unavailable", unavailable)
        else:
            if deadline is not None and monotonic() >= deadline:
                attempt["status"] = "budget_exhausted"
                break
            make_grasps(proposal.skeleton)
            if deadline is not None and monotonic() >= deadline:
                attempt["status"] = "budget_exhausted"
                break
            metrics["num_optimized_plans"] += 1
            result = _refine_step_schedule(
                proposal,
                world,
                config,
                reducer,
                checker,
                initial_state=initial_state,
                predictor=predictor,
                timer=timer,
                visualizer=visualizer,
                deadline=deadline,
                lift_cut=lift_cut,
            )
        attempt.update(
            status=result.status,
            reason=result.reason,
            diagnostics=result.diagnostics,
            furthest_endpoint=furthest_endpoint(result.endpoint_ok),
            particle_rows=len(result.rows),
        )
        if config.curobo_plan:
            metrics["motion_plan_attempts"] += result.diagnostics.get("motion_plan_attempts", 0)
            metrics["motion_plan_failures"] += result.diagnostics.get("motion_plan_failures", [])
        accepted = [
            row
            for row in result.rows
            if result.status == "model_feasible" and (not config.curobo_plan or row.motion_plan is not None)
        ]
        attempt["accepted_rows"] = len(accepted)
        if not accepted:
            choice = result.diagnostics.get("adam", {}).get("grasp_choice", {})
            if not lift_cut and any(r["reached"] > r["dealt"] for r in choice.values()):
                held.append(proposal)
            if result.rows:
                # Keep evidence for a feasible model prediction whose subsequent motion was unavailable.
                best_model = min(result.rows, key=lambda row: row.order)  # picked as the accepted rows are, below
                attempt["particle_candidate"] = dict(
                    best_model.metrics, row_index=best_model.index, soft_cost=best_model.soft_cost
                )
            continue
        row = min(accepted, key=lambda r: r.order)  # the best accepted row of this plan
        key = plan_key(row, proposal.step_count)
        if incumbent is None or key < incumbent:
            if incumbent is None:
                metrics["time_to_first_accepted_s"] = monotonic() - start
            incumbent = key
            winning_motion = row.motion_plan
            winning_evidence = row.evidence
            selected = {
                name: value.detach().cpu().tolist() if torch.is_tensor(value) else value
                for name, value in room_postures(row.particle).items()  # the saved plan's format
            }
            selected_metrics = dict(row.metrics)
            selected_metrics["max_center_distance_m"] = row.max_center_distance_m
            # With curobo_plan an accepted row's motion is the model-predicted one.
            status = "model_predicted_motion" if config.curobo_plan else result.status
            selected_metrics.update(
                found_solution=True,
                status=status,
                row_index=row.index,
                best_soft_cost=row.soft_cost,
                num_satisfying_final=len(accepted),
                gap_schedule=list(proposal.orders),
                # each costed pick's grasp choice
                grasp_choice=result.diagnostics.get("adam", {}).get("grasp_choice", {}),
                total_steps=proposal.step_count,
                final_plan_skeleton=attempt["skeleton"],
                selected_particle=selected,
            )
            if config.curobo_plan:
                metrics["motion_plan_success"] = True
                break
    search_end = monotonic()
    timer.stop("start_optimization")
    metrics.update(selected_metrics)
    if winning_evidence is not None:
        artifact = logger.log_dict("model_evidence", winning_evidence())
        metrics["model_evidence_path"] = str(artifact.resolve())
        del winning_evidence
    metrics["time_limit_reached"] = deadline is not None and search_end >= deadline
    if not metrics["time_limit_reached"] and metrics["step_attempts"] and all(
        a["status"] == "unavailable" for a in metrics["step_attempts"]
    ):
        metrics["status"] = "unavailable"
    metrics["search_elapsed_s"] = search_end - start
    if world.grasp_counts:  # each (object, arm)'s grasp counts
        metrics["grasp_candidates"] = {f"{obj}:{arm}": list(n) for (obj, arm), n in world.grasp_counts.items()}
    metrics["elapsed_s"] = monotonic() - start
    logger.log_dict("overall_metrics", metrics)
    logger.log_dict("timer_metrics", timer.get_summaries())
    if winning_motion is not None:
        play_curobo_motion(world, winning_motion, visualizer)
    return winning_motion, metrics["num_satisfying_final"], metrics

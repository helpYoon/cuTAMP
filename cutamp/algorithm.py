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

"""Core cuTAMP algorithm implementation."""

import atexit
import gc
import logging
from dataclasses import replace
from threading import local
from time import monotonic
from typing import List, Optional, Sequence

import torch
from curobo.types import DeviceCfg

from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.problem.utils import TAMPEnvironment
from cutamp.utils.experiment_logger import ExperimentLogger
from cutamp.sampling.grasps import GRASP_PROPOSALS, grasp_sets, start_sampler_load, wait_for_sampler_load
from cutamp.motion.motion_solver import play_curobo_motion
from cutamp.robots import load_container, load_model
from cutamp.robots.model import RobotModel, load_sweep_volume
from cutamp.domain.t1_domain import all_t1_operators, all_t1_step_operators
from cutamp.stepping.stance import planar
from cutamp.problem.tamp_world import TAMPWorld, check_tamp_world_not_in_collision, grasp_key
from cutamp.task_planning import PlanSkeleton
from cutamp.utils.common import file_version
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import RerunVisualizer, Visualizer

_log = logging.getLogger(__name__)
# setup_cutamp freezes the heap. Unfrozen at exit, the interpreter's collection before module teardown frees what frozen
# garbage still holds: a MotionPlanner, whose __del__ raises ImportError ("Exception ignored") once teardown has begun.
atexit.register(gc.unfreeze)


def ungrasped(
    world: TAMPWorld,
    plan_skeleton: PlanSkeleton,
    *,
    model: Optional[RobotModel] = None,
    arms: Optional[Sequence[str]] = None,
) -> list:
    """The objects ``plan_skeleton`` picks that have no grasps in ``world.grasps`` yet, each once, in plan order. A
    sampler runs for the parameters of a skeleton, so a movable that no skeleton picks never gets grasps.

    ``model``: the run's planning model, whose world keeps a pick's grasps under ``grasp_key(model, object, arm)``,
    the arm being the pick's (None: under the object's name, as T1's world does). ``arms``: only the picks made with
    one of these arms (None: every pick)."""
    names = {}
    for op in plan_skeleton:
        meta = op.operator.metadata
        if meta.action_type != "pick" or (arms is not None and meta.arm not in arms):
            continue
        name = op.values[0]
        if (name if model is None else grasp_key(model, name, meta.arm)) not in world.grasps:
            names.setdefault(name)
    return [world.get_object(name) for name in names]


def _metric_key(key) -> str:
    """A grasp key (``tamp_world.grasp_key``) as a metrics key: the object's name, or ``"<object>:<arm>"``."""
    return key if isinstance(key, str) else ":".join(key)


def setup_cutamp(
    env: TAMPEnvironment,
    config: TAMPConfiguration,
    q_init: Optional[List[float]] = None,
    *,
    experiment_id: str,
    model: Optional[RobotModel] = None,
):
    """The run's experiment logger, visualizer, timer and planning world, on ``model``, the robot's planning model
    (None: ``config.robot``'s, ``load_model``), starting at ``q_init`` (None: the model's home)."""
    # cuRobo runs a full gc.collect() before every CUDA graph capture (cuda_graph_util.py:197), 11-27 per problem, and
    # each walks the whole heap: 2.2-2.6 s per problem. Frozen here, once the world is built, and once a skeleton's
    # grasps are made (run_cutamp; GraspGenX's import and grasps are most of the heap), those collections skip it.
    # Frozen objects are still freed by refcount, but frozen garbage, and what it holds, waits for the next problem's
    # unfreeze below or for the one at exit (atexit, above).
    gc.unfreeze()
    gc.collect()
    gc.freeze()

    # The experiment logger (the caller validated the config)
    exp_logger = ExperimentLogger(name=experiment_id, config=config)
    exp_logger.save_env(env)

    # Loading robot can be done offline, so doesn't count towards timing
    device_cfg = DeviceCfg()
    if model is None:
        model = load_model(config.robot)
    robot_container = load_container(model, device_cfg=device_cfg)

    # Single-MotionPlanner: q_init is a single full-DOF vector of the model's cspace.
    if q_init is None:
        q_init = model.home
    q_init = device_cfg.to_device(q_init)

    # Load TAMP world. It starts with no grasps: run_cutamp makes them for the objects a skeleton picks.
    timer = TorchTimer()
    with timer.time("load_tamp_world", log_callback=_log.info):
        world = TAMPWorld(
            env=env,
            device_cfg=device_cfg,
            robot=robot_container,
            q_init=q_init,
            grasps={},
        )
        check_tamp_world_not_in_collision(world)
    gc.collect()
    gc.freeze()  # the world too, before the first graph capture

    # Setup visualizer (doesn't count towards timing)
    visualizer = (
        RerunVisualizer(config, q_init, application_id=env.name, recording_id=experiment_id, spawn=True, model=model)
        if config.enable_visualizer
        else Visualizer(config, None)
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
    """Return the highest-ranked feasible motion from the first successful skeleton.

    Keyframe-only searches can compare feasible solutions across skeletons.
    """
    # The run's seed, which the plan search draws its steps' landings by. Read once, here, and carried as a value, so
    # the search and the sampler use the same number whatever touches torch's generator in between.
    seed = torch.initial_seed()
    preload = config.curobo_plan
    if preload:
        # Only sampler construction overlaps world setup and search. Grasp generation itself
        # changes process-wide CUDA settings and runs synchronously for the selected objects.
        start_sampler_load()
    raised = True
    try:
        result = _run_step_planner(env, config, cost_reducer, constraint_checker, experiment_id, seed=seed)
        raised = False
        return result
    finally:
        if preload:
            wait_for_sampler_load()  # also when no skeleton was reached or setup raised
        try:
            free_cublas_workspaces()  # frees nothing once a fallback planner is kept (step_preview.run_planners)
        except Exception:
            if not raised:
                raise
            # After a sticky CUDA error the clear's synchronize raises too: the run's own error is the one to surface.
            _log.warning("Freeing cuBLAS workspaces failed after the run raised", exc_info=True)


def free_cublas_workspaces() -> bool:
    """Free torch's cuBLAS workspaces, and return True, when no captured CUDA graph is alive; else leave them and
    return False.

    torch keeps an 8.125 MiB workspace for each CUDA stream a matrix multiply has run on, until the process ends, and
    cuRobo records each CUDA graph on a new stream from torch's pool (``GraphExecutor._initialize_cuda_graph``), so
    each T2 plan of blocks at 0.75 m kept 33-49 MiB more than the last (2026-12-01). A captured graph bakes in the
    workspace of the stream it was captured on, so any live one keeps them all: the cuRobo fallback planner a worker
    keeps between plans (``cutamp.motion.step_preview.run_planners``) does, and the workspaces then stop at one for
    each of torch's 32 pooled streams and each of the two threads that multiply on them, 520 MiB. The heap is
    unfrozen and collected first: ``setup_cutamp`` freezes it, and the scan does not see frozen objects; the next
    setup freezes it again."""
    gc.unfreeze()
    gc.collect()
    # type(), not isinstance: isinstance reads __class__, which warns on torch.distributed.reduce_op.
    if any(issubclass(type(obj), torch._C._CUDAGraph) for obj in gc.get_objects()):
        return False
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    return True


_PREDICTOR_CACHE = local()  # A captured graph's mutable replay buffers belong to its worker.


def _load_predictor(config, model):
    """The landing predictor of ``model``'s step model (``model.step.bundle``). With CUDA graphs a worker keeps one,
    keyed by the bundle's path and version and the stream: another robot's bundle replaces it, never shares it."""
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


def _refine_step_schedule(proposal, world, config, reducer, checker, *, inputs, predictor, timer, visualizer, deadline,
                          lift_cut=False):
    """A proposed plan through the optimization and, with ``curobo_plan``, the arm-motion check on its valid rows.
    ``lift_cut``: the try with the cut lifted (:func:`cutamp.sampling.grasp_choice.deal`)."""
    from cutamp.optimization.loop.plan_optimization import optimize_plan
    from cutamp.motion.step_preview import check_arm_motion

    result = optimize_plan(proposal, world, config, reducer, checker, inputs=inputs, predictor=predictor, timer=timer,
                           visualizer=visualizer, deadline=deadline, lift_cut=lift_cut)
    if config.curobo_plan and result.rows:
        result.diagnostics.update(
            check_arm_motion(result.rows, proposal.skeleton, world, config, checker, timer=timer, deadline=deadline))
    return result


def _run_step_planner(env, config, reducer, checker, experiment_id, *, seed):
    start = monotonic()
    from cutamp.optimization.loop.plan_result import PlanInputs, PlanResult, furthest_endpoint

    validate_tamp_config(config)
    model = load_model(config.robot)  # the world is built on it; T1's search tests hand the planner a bare world
    if not model.can_step and getattr(env, "robot_start", "home") == "synthetic_standing":
        raise ValueError("the scene starts from the stepping model's standing state (robot_start synthetic_standing), "
                         f"and the {model.robot} cannot step")
    inputs, q_init, predictor = PlanInputs(), None, None
    if getattr(env, "robot_start", "home") == "synthetic_standing":
        from cutamp.stepping.landing_predictor import nominal_landing_dynamics
        from cutamp.stepping.step_validation import StepStateAdapter

        predictor = _load_predictor(config, model)
        lag = config.step_lag if config.step_lag is not None else model.step.lag
        context = nominal_landing_dynamics(predictor, 1, lag)
        state = predictor.standing_start(context)
        q, _ = StepStateAdapter(predictor, model).planner(state.tensors[:6])
        q_init = q[0].tolist()
        inputs = replace(inputs, initial_state=state)
    budget = config.max_loop_dur
    logger, visualizer, timer, world = setup_cutamp(env, config, q_init, experiment_id=experiment_id, model=model)
    deadline = start + budget if budget is not None else None
    timer.start("start_optimization")

    def proposals():
        from cutamp.task_planning.plan_search import plan_search

        if model.can_step:
            from cutamp.task_planning.landing_options import load_landing_options

            load_start = monotonic()
            options, cache_info = load_landing_options(model)
            metrics["step_search"].update(cache_info, load_seconds=monotonic() - load_start, seed=seed)
            step_operators = all_t1_step_operators
        else:
            # A robot that cannot step plans standing: no reach map (the record names none) and no step operators, so
            # the start's stance is kept or dropped by the sole rule alone.
            from cutamp.task_planning.landing_options import StandingOptions

            options, step_operators = StandingOptions(model), ()
            metrics["step_search"].update(map=None, seed=seed)
        if deadline is not None and monotonic() >= deadline:
            return
        incoming = planar(world.stance_soles).detach().cpu().tolist()
        admitted = {}
        for proposal in plan_search(options, world, all_t1_operators, incoming, admitted=admitted, seed=seed,
                                    deadline=deadline, step_operators=step_operators):
            metrics["num_symbolic_skeletons"] = len(admitted)
            yield proposal

    metrics = {
        "found_solution": False,
        "status": "unresolved",
        "num_satisfying_final": 0,
        "num_particles": config.num_particles,
        "num_optimized_plans": 0,
        "num_symbolic_skeletons": 0,
        "step_attempts": [],
        "step_search": {},
        "search_budget_s": budget,
        "grasp_generation_calls": 0,
        "grasp_proposals_by_object": {},
        "best_cost": None,
        "best_soft_cost": None,
        "time_to_first_accepted_s": None,
    }
    if config.curobo_plan:
        metrics.update(motion_plan_success=False, motion_plan_failures=[], motion_plan_attempts=0,
                       motion_plan_skipped_identical=0)
    incumbent = None

    def plan_key(row, step_count):
        return row.max_center_distance_m, step_count, row.soft_cost

    winning_motion = None
    winning_evidence = None
    selected_metrics = {}
    unavailable = None

    def make_grasps(skeleton):
        # One grasp_sets call per distinct hand description (model.sweep_volume) among the arms that pick: the T1's
        # arms share one, the T2's hands have one each. Each call's sets and counts are kept under grasp_key for the
        # arms that share its description: the object's name on the T1, as before.
        made = False
        try:
            for path in dict.fromkeys(model.sweep_volume.values()):
                arms = [arm for arm, description in model.sweep_volume.items() if description == path]
                objs = ungrasped(world, skeleton, model=model, arms=arms)
                if not objs:
                    continue
                counts = {}
                with timer.time("generate_grasps"):
                    sets = grasp_sets(objs, world.device, max_grasps=GRASP_PROPOSALS, counts=counts,
                                      sweep_volume=load_sweep_volume(path))
                    world.grasps.update({grasp_key(model, name, arm): s for name, s in sets.items() for arm in arms})
                metrics["grasp_proposals_by_object"].update(
                    {_metric_key(grasp_key(model, name, arm)): c for name, c in counts.items() for arm in arms})
                metrics["grasp_generation_calls"] += 1
                made = True
        finally:
            # No background CUDA work when the selected solve captures graphs; a caller may have already started a
            # process-wide preload.
            wait_for_sampler_load()
        if made:
            gc.collect()
            gc.freeze()

    # The cut is lifted last (the user's ruling, 2026-11-30): natural grasp, then step, then awkward grasp. A plan tried
    # with the cut that gave no accepted row, where a costed pick reached grasps the cut left out, is held; only when
    # the search has run out with no plan accepted and the deadline not passed is each held plan tried once more, in
    # the order held, with the cut lifted (sampling.grasp_choice.deal). It is not a second search.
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
            "heuristic_cost": proposal.cost,
            "rank_seconds": monotonic() - rank_start,
        }
        attempt["arm_approach_m"] = proposal.arm_approach_m
        attempt["map_reaches"] = list(proposal.reach)  # per pick and place: False without a map answer
        attempt["reach_pairs"] = list(proposal.pairs)  # per pick and place: the stances of the search's set it kept
        attempt["reach_distance_m"] = list(proposal.reach_m)  # None without a target box or a comfort region
        attempt["long_reaches"] = proposal.long_reaches  # the picks and places beyond the comfort region
        attempt["missing_reach_evidence"] = not all(proposal.reach)
        attempt["search_priority"] = [proposal.arm_approach_m, *proposal.cost]
        attempt["cut_lifted"] = lift_cut
        metrics["step_attempts"].append(attempt)
        # On a robot that can step, every plan, with or without steps, runs the stepped route, which needs the landing
        # model. A robot that cannot step has none: its predictor stays None.
        if model.can_step and predictor is None and unavailable is None:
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
                inputs=inputs,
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
            metrics["motion_plan_skipped_identical"] += result.diagnostics.get("motion_plan_skipped_identical", 0)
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
        row = min(accepted, key=lambda r: r.order)  # within a task plan
        key = plan_key(row, proposal.step_count)
        if incumbent is None or key < incumbent:
            if incumbent is None:
                metrics["time_to_first_accepted_s"] = monotonic() - start
            incumbent = key
            winning_motion = row.motion_plan
            winning_evidence = row.evidence
            selected = {
                name: value.detach().cpu().tolist() if torch.is_tensor(value) else value
                for name, value in row.particle.items()
            }
            selected_metrics = dict(row.metrics)
            selected_metrics["max_center_distance_m"] = row.max_center_distance_m
            # Under curobo_plan an accepted row's motion is the model-predicted one (step_preview), or, on a robot that
            # cannot step, the standing one.
            motion_status = "model_predicted_motion" if model.can_step else "standing_motion"
            status = motion_status if config.curobo_plan else result.status
            selected_metrics.update(
                found_solution=True,
                status=status,
                row_index=row.index,
                best_cost=row.metrics.get("cost", row.soft_cost),
                best_soft_cost=row.soft_cost,
                num_satisfying_final=len(accepted),
                gap_schedule=list(proposal.orders),
                # Each costed pick's grasp choice (sampling.grasp_choice.choose_grasps), from the plan's stats.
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
    # Each (object, arm)'s grasps: given, over the score gate, kept by the hand's spheres, kept in the end
    # (TAMPWorld.grasp_counts), where the world has them (T1's search tests hand the planner a bare world).
    grasp_counts = getattr(world, "grasp_counts", None)
    if grasp_counts:
        metrics["grasp_candidates"] = {f"{obj}:{arm}": list(n) for (obj, arm), n in grasp_counts.items()}
    metrics["elapsed_s"] = monotonic() - start
    logger.log_dict("overall_metrics", metrics)
    logger.log_dict("timer_metrics", timer.get_summaries())
    if winning_motion is not None:
        play_curobo_motion(world, winning_motion, visualizer)
    return winning_motion, metrics["num_satisfying_final"], metrics

# cuTAMP for the Booster T2

cuTAMP plans pick-and-place tasks for the Booster **T2** humanoid. Given a scene
(objects, surfaces and a goal such as "both blocks on the pad"), it chooses which hand does what, where the feet step,
the grasps, the placements and the whole-body postures, and then the full motion. Every posture and every motion frame
is balanced on the feet. It runs on the GPU with NVIDIA [cuRobo](https://github.com/NVlabs/curobo) v0.9.0 and builds
on [cuTAMP](https://cutamp.github.io), a task-and-motion planner (TAMP: choosing the actions and the continuous values
that make them work) that optimizes many candidates at once. The planning code reads every robot fact from the
robot's model ([The robot](#the-robot)).

## Terms

The method's terms are the paper's; its section or equation is given where the code implements it.

- **Plan skeleton**: a sequence of actions (picks, places, steps, and cuTAMP's moves and retracts) with their discrete
  parameters: which arm, which foot. Its continuous values (grasps, placements, step commands and postures) are not
  part of it.
- **Plan search** (§III-A): the A* search over actions that proposes plan skeletons, cheapest first.
- **Candidate stances**: the sole pairs a skeleton's steps could produce, each with the step commands that give it.
  The plan search keeps them for each skeleton, and the particles' step commands start from them.
- **Reachability tests** (§III-A a): the tests that screen candidate stances: from which stances the hand reaches a
  pick or place target, and how far the reach is.
- **Particle** (§III-A): one set of a skeleton's continuous values. The planner optimizes 128 of them at once by
  default.
- **Step model**: the robot's frozen step controller (a step-and-hold command encoder on a whole-body policy) and its
  learned dynamics model. Given step commands (where the swung sole should land: x, y and yaw in the planted sole's
  frame), it predicts the motion and where both soles land (§III-B).
- **Block of steps**: the consecutive steps before a pick or place. Its landings are predicted together, in the frame
  of the sole planted before its first step (the anchor frame).
- **Landing Jacobian** (Eq. 6) and **local landing model** (Eq. 7): how a block's landings change with its step
  commands, measured by finite differences at each refresh, and the straight-line model of the landings built from it
  that the costs read between refreshes. The code calls the Jacobian the slope.
- **CoM**: the robot's centre of mass. **ZMP** (zero moment point): the point on the floor through which the floor's
  push acts; cuTAMP takes it from cuRobo's inverse dynamics (RNEA) with the floor's push on the soles.
- **Functional stability region** (§III-C, Eq. 8): the hull of the two soles with each side pulled in toward its
  centre, by an amount set from human data for the posture's hip height. It is the only balance region: every
  posture's CoM, and every motion frame's CoM and ZMP, must stay inside it.
- **IK projection**: the hierarchical Gauss–Newton projection (§III-C, Eq. 9), the planner's only IK. It takes a
  posture to its hand target with balance, the feet and collision first.
- **Constraint projection** and **gradient transfer** (§III-D, Eqs. 11 and 12): before each evaluation, every pick
  and place posture is projected back onto its hand target and both soles onto its stance. After the backward pass,
  the part of its gradient that would move the hand or the feet is passed on to the step commands and placements
  that set those targets.
- **Joint refinement** (§III-D): the Adam loop over the particles that moves the postures, the placements and the
  step commands together, refreshing the step model's predictions every K = 5 steps.

## Installation

You need Linux on x86_64 (planning needs GraspGenX, below), an NVIDIA GPU that
[cuRobo supports](https://github.com/NVlabs/curobo/blob/v0.9.0/docs/getting-started/installation.rst) (newer than
Turing, with a driver >= 580.65.06), and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
# cuRobo comes as the curobo/ submodule and GraspGenX as GraspGenX/; the variable skips GraspGenX's git-LFS files
GIT_LFS_SKIP_SMUDGE=1 git clone --recursive https://github.com/helpYoon/cuTAMP.git
cd cuTAMP
uv sync
```

`uv sync` builds `.venv` from `uv.lock`: Python 3.10, PyTorch 2.9.1 for CUDA 12.8, warp-lang 1.16.0, and both
submodules, installed editable: cuRobo (NVlabs `v0.9.0`, commit 42498cf, with its `cu12` extra) and GraspGenX (commit
`b9429097`, with its `serve` extra). The exact pins are in [`pyproject.toml`](pyproject.toml). Run commands with
`uv run ...` or after `source .venv/bin/activate`. Both put `.venv/bin`, which holds the Rerun viewer the planner
spawns, on `PATH`.

A clone made without `--recursive`, or a pull that adds a submodule, needs
`GIT_LFS_SKIP_SMUDGE=1 git submodule update --init`. Until then the submodule's folder is empty and `uv sync` and
`uv run` fail. Both submodules are shallow (`shallow = true` in `.gitmodules`): each fetches its pinned commit only.

cuRobo compiles its kernels the first time they run. cuTAMP keeps the compiled kernels in
`${XDG_CACHE_HOME:-~/.cache}/cutamp/nvrtc`, and Warp keeps the balance kernels cuTAMP adds to cuRobo's trajectory
optimizer ([`cutamp/motion/wp_balance.py`](cutamp/motion/wp_balance.py)) in its own cache, so only the first run
compiles them.

### GraspGenX

Every picked object's grasps come from [GraspGenX](https://github.com/NVlabs/GraspGenX) (6-DoF grasps), so planning a
pick needs it. `uv sync` installs it on x86_64 only: on aarch64 it is left out (its scene tools need `usd-core`), and
planning stops at the first plan that picks with a `RuntimeError` that names the platform. One of its dependencies,
sharedarray, builds from source and needs a C compiler. Its pins on torch, torchvision, numpy, trimesh and yourdfpy are
overridden to cuTAMP's (`override-dependencies` in `pyproject.toml`).

GraspGenX needs its model, `adithyamurali/GraspGenXModel` at `7c834043` (1.69 GB). Its gripper meshes and sample data
are not needed: cuTAMP gives it each hand as a swept volume. Before anything imports `graspgenx`, two variables must
point at existing folders: `GRASPGENX_CHECKPOINT_DIR` at the model and `GRASPGENX_GRIPPER_CFG_DIR` at any folder,
which may be empty. Otherwise its first import clones the newest heads of two Hugging Face repositories, about 2 GB,
into `GraspGenX/ext/`.

```bash
M=~/graspgenx-model/7c834043; SHA=7c834043c11a11417e31d6d5ea9355801e40a2c1
for f in release/gen/config.yaml release/gen/epoch_736.pth release/dis/config.yaml release/dis/epoch_1056.pth; do
  curl -fL --create-dirs -o $M/$f https://huggingface.co/adithyamurali/GraspGenXModel/resolve/$SHA/$f
done
sha256sum -c <<EOF
8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44  $M/release/gen/epoch_736.pth
cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e  $M/release/dis/epoch_1056.pth
EOF
mkdir -p ~/graspgenx-model/no-gripper-descriptions
export GRASPGENX_CHECKPOINT_DIR=$M GRASPGENX_GRIPPER_CFG_DIR=~/graspgenx-model/no-gripper-descriptions
```

The planner sets either variable that is unset or empty to its folder above (`~/graspgenx-model/7c834043`,
`~/graspgenx-model/no-gripper-descriptions`), and stops with an error naming this paragraph if a folder is missing.
Any other script that imports `graspgenx` must set both variables itself. The planner runs GraspGenX in its own
process; there is no grasp server and no grasp file. The model loads once per process: on a background thread when
planning starts with motion planning on (`start_sampler_load`), else at the first `grasp_sets` call
([`cutamp/sampling/grasps.py`](cutamp/sampling/grasps.py)). An object's grasps are made once, the first time a plan
picks it; an object no plan picks gets none.

### Step models and robot data

The step model ships in the repository: [`models/t2_landing/`](models/t2_landing/). Its README gives the file's
provenance and its `sha256`. The step model runs on logical CUDA device 0 and needs no simulator.

> **bfm_wm is not public yet.** The step model is a frozen export from bfm_wm, the repository that trains the
> controllers and their world models. That code is not released, so the models cannot be rebuilt or re-exported from
> this repository. cuTAMP loads the export without importing bfm_wm. The scripts that export
> (`builders/step_model/`) and check (`experiments/check_landing_vs_sim.py`) the model need bfm_wm and local data.

The robot's assets folder also ships the data the plan search and the sampler read: the hand reach map
(`*-nominal-hand-map.npz`: the cells each hand reaches from the home stance with the CoM inside the functional
stability region), the step set (`step_set.npz`: the relative stances the legs can stand in) and the step region
(`step_region.npz`: the step commands the step model accepts from standing).
[Rebuilding the robot data](#rebuilding-the-robot-data) says when and how to rebuild them.

### cuRobo

cuTAMP runs on unmodified NVlabs cuRobo v0.9.0. Everything cuTAMP changes in cuRobo lives in
[`cutamp/_curobo_internals.py`](cutamp/_curobo_internals.py) and is applied on `import cutamp`. That module first
checks the source of every cuRobo function it patches or relies on, and refuses to run on any cuRobo but v0.9.0. Its
docstring lists each change: for example, a URDF link with no inertial weighs 0 rather than cuRobo's 0.01 kg, trajopt
runs RNEA a second time with the floor's push on the soles, and extra trajopt costs get dispatched. Two cuRobo
behaviours shape the planner: cuRobo applies `velocity_scale` twice (open PR NVlabs/curobo#729), so the planner reads
joint limits back from cuRobo; and cuRobo's time optimization bounds torque without the floor's push, so the planner
turns it off and checks every torque itself.

## How it works

```mermaid
graph LR
    A["Plan search<br/>(skeletons: picks, places, steps)"] --> B
    B["Particle sampling<br/>(grasps, placements, step commands)"]
    B --> C["Joint refinement<br/>(Adam, step model, IK projection)"]
    C --> D["Motion generation<br/>(direct path or cuRobo, balance gate)"]
    D --> E["Viewer, saved plan, run records"]
```

[`cutamp/algorithm.py`](cutamp/algorithm.py) runs these stages. `setup_cutamp` builds the planning world (`TAMPWorld`)
on the robot's model, and `run_cutamp` asks the plan search for one skeleton at a time and takes it through the other
stages. With motion planning on (the default), the first plan whose motion passes every check is returned. With
`--no-motion_plan`, the planner keeps going until the plan search runs out or `--max_duration` passes, and records the
best plan's values (keyframes, `selected_particle` in `overall_metrics.json`): the smallest worst CoM distance from the
support's centre, then fewer steps, then the lower preference cost.

1. **Plan search** (§III-A; [`cutamp/task_planning/plan_search.py`](cutamp/task_planning/plan_search.py),
   `plan_search`). An A* search over the actions of the domain
   ([`cutamp/domain/domain.py`](cutamp/domain/domain.py)): each arm's move, pick, place and retract, and a step of
   either foot. The arms take turns: an arm's retract after its pick or place frees the other. Skeletons come out
   cheapest first.
   - A step costs 1. A pick or place costs its *stretch*: how far its reach goes beyond the robot's comfort region,
     priced as people price a lean (a metre leaned as 11 metres walked: Rosenbaum 2012), over the metres of reach one
     step is worth (`stepping/step_region.reach_per_step`). The comfort region is a
     sphere of 0.9 arm lengths about the standing shoulder, where people stop reaching with the arm alone
     (`ComfortReach` in [`cutamp/robots/model.py`](cutamp/robots/model.py)). A target well below the shoulder is
     allowed less distance along the floor, and one on the floor none. So the robot stands where it reaches in
     comfort, and steps where a step takes off more stretch than it costs. The steps before a pick or place are
     capped at what the longest reach ahead is worth, so the search ends.
   - Each search node carries the candidate stances the steps so far could have produced. A step draws 8,192 commands
     uniformly over the robot's step range, from the run's seed, and keeps the legal landings: inside the legs' step
     bound and travel range, inside the step region, and with the landed sole clear of the scene
     ([`cutamp/sampling/steps.py`](cutamp/sampling/steps.py)).
   - A pick or place keeps the stances from which the hand reach map reaches its target: the reachability tests answer
     this ([`cutamp/task_planning/reachability_tests.py`](cutamp/task_planning/reachability_tests.py),
     `ReachabilityTests`). A pick or place that keeps no stance is not offered. The candidate stances that survive to
     the end of a skeleton, with their step paths, are kept for its particles.
   - Among plans of equal cost, the search prefers: a reach-map answer for every target, then fewer long reaches,
     then less stretch, then hands resting nearer their objects, then more surviving stances.

2. **Particle sampling** (§III-A; [`cutamp/sampling/plan.py`](cutamp/sampling/plan.py), `sample_particles`). For each
   particle: a grasp for each pick, a placement for each place, and starting step commands.
   - The sampler takes the candidate stances the search ended on, and gives the particles their surviving paths in
     turn (`steps.draw_step_paths`).
   - GraspGenX is asked for 2048 grasps per object shape and hand description (`grasps.GRASP_PROPOSALS`). A grasp is
     usable when it scores at least 0.7, the hand's spheres are neither below the object's bottom face nor touching
     the object or the static scene, and, on the T2, closing the hand brings the thumb's pad and a finger's pad onto
     the object, level with it rather than in front of it (`grasps.pads_touch`, `TAMPWorld.grasp_candidates`).
     GraspGenX puts the open fingertips at the object's edge, so each grasp clear of contact is first pushed on along
     its approach and stops 5 mm (`UNIT_M`) short of the first contact (`grasps.push_depth`); a small object's grasps
     therefore go in less than a tall one's. Scores stay GraspGenX's.
   - For a pick made from the standing stance, the usable grasps are ranked by the
     [likeness cost](#the-human-posture-reference) and dealt to the particles cheapest first
     ([`cutamp/sampling/grasp_choice.py`](cutamp/sampling/grasp_choice.py)). A pick after steps takes its grasps in
     score order.
   - A placement is drawn on its surface's top. Its yaw is turned so a grasp that does not approach from above comes
     from the robot's side ([`cutamp/sampling/placements.py`](cutamp/sampling/placements.py)).
   - Postures are not sampled. A pick or place posture starts at its reference (people's posture for its hand target on
     its stance, clamped to the stance's joint limits), and the IK projection takes the hand to its target. A retract
     posture starts from the posture the robot stands in when its block's hand motion begins (the block's last landing
     if the block steps, else the posture before the block), recharted onto the stance and projected so its soles sit
     on it. Grasps are never optimized.

3. **Joint refinement** (§III-D;
   [`cutamp/optimization/loop/plan_optimization.py`](cutamp/optimization/loop/plan_optimization.py),
   `PlanOptimization`, run by `optimize_plan` and `adam_loop.run_adam_loop`). Adam moves each particle's pick, place
   and retract postures, its placements and, when the plan steps, its step commands. A plan without steps runs the
   same loop with the feet where the robot stands.
   - The hand and the feet are constraints, not costs. Before every evaluation, the constraint projection
     ([`cutamp/optimization/ik/pose_constraints.py`](cutamp/optimization/ik/pose_constraints.py)) sets each pick and
     place posture's hand on its target and both soles on its stance (a retract's soles only). After the backward
     pass, the gradient transfer (Eqs. 11 and 12, `PlanOptimization.transfer_gradients`) passes the part of each
     posture's gradient that would move its hand or feet on to the placements and step commands.
   - A refresh (`PlanOptimization.refresh`) runs every `refresh_interval` (K = 5) Adam steps. It runs the step model on
     every particle's step commands, one block of steps at a time
     ([`cutamp/optimization/loop/step_refresh.py`](cutamp/optimization/loop/step_refresh.py), `refresh_block`). The
     predicted landings and their landing Jacobian, by finite differences, form the local landing model
     (`LocalLandingModel`) that the costs read until the next refresh. Then each pick and place posture goes through the
     IK projection on its new stance.
   - The requirements: the hand and soles on their targets; no collision; moves and retracts inside the joint limits
     and clear of the robot itself; each placed object inside its surface; every posture's CoM inside the functional
     stability region; the trunk leaning no further back than at home; the step commands legal; and the step model's
     predicted steps passing their tests ([`cutamp/domain/constraints.py`](cutamp/domain/constraints.py)). A
     violated requirement's weight doubles at each refresh (`RequirementWeights`). The preferences: each
     pick and place posture's likeness cost to people's posture (its joints' squared offsets from the reference in
     units of people's spread; no slope on the feet) and the CoM near the reference's mass-centre place
     ([`cutamp/optimization/loop/plan_optimization.py`](cutamp/optimization/loop/plan_optimization.py)). Joint effort
     is recorded and breaks a last tie in the plan order, but is not in the loss.
   - A particle is valid when it meets every requirement (`ConstraintChecker`), judged at the step right after a
     refresh. A plan's score adds the whole units of its worst posture's likeness cost and of its worst distance of
     the CoM from the reference's mass-centre place (5 mm) (`plan_score`): the loss's two preferences on the body. Its
     rank is the off-centre units alone (`plan_rank`); at rank 0 the plan is centred.
   - A plan is **met** when it is valid, centred, and its worst posture's likeness cost is at or under **people's
     level** for its number of pick and place postures (below; 26.7 for a pick and a place).
   - One order compares a plan's valid particles (`adam_loop._quality`, `PlanRow.order`): met first, then the lower
     score, then the lower likeness cost, rank and joint effort. Each particle's record keeps its best valid state by
     that order (`_FeasibleArchive`), the stop reads the best record, and the motion stage tries the rows in it, so
     the plan the stop passes is the first plan tried.
   - The loop stops at once when the best record is met (`adam_loop._EarlyStop`): at the first met plan, even while
     a valid plan of a lower score that is not yet centred is on record. Otherwise it stops after
     `early_stop_patience` steps (50) without progress: before any particle is valid, the loss not dropping by 0.05;
     after, no valid plan of a lower score. A met plan is where the loop is done, not its optimum: past it the
     likeness cost keeps falling. Over the 19 benchmark scenes, plans stopped there are a mean 4.9 cm from people's
     posture, after 100 s of search for the 19 together (2026-12-19). Run to convergence they were 3.2 cm, after
     373 s (2026-12-18, before the lean-back limit went to 0 degrees and under the order of that day).
   - Each Adam step (the constraint projection, the rollout, the costs, the backward pass and the gradient transfer)
     replays as one recorded CUDA graph,
     and the step model runs on its own graph. The refresh and the Adam update run eagerly. `--no_cuda_graphs` runs
     everything eagerly.
   - The idle arm keeps its joints: the IK projection leaves them out and Adam's gradient is masked
     (`PlanOptimization.transfer_gradients`), so the idle hand rides with the trunk.

   The **IK projection** ([`cutamp/optimization/ik/projection.py`](cutamp/optimization/ik/projection.py),
   `gn_project_balanced`, called by `PlanOptimization.project`) is the hierarchical Gauss–Newton projection of
   Eq. 9 and the planner's only IK: a batched damped Gauss–Newton solve in priority levels, each level solved in the
   freedom the levels above leave. Eq. 9 writes levels 1 and 2.
   - Level 1: the CoM inside the stance's functional stability region, both soles on the stance, no collision with
     the scene, the objects or the robot itself, and the trunk leaning no further back than at home.
   - Level 2: the hand's pose.
   - Levels 3 to 5, preferences, aimed at the **reference**, the posture people took for this hand pose on this
     stance ([The human posture reference](#the-human-posture-reference)): the side lean toward the reference's;
     the CoM toward the reference's mass-centre place; and last the posture toward the reference's.
   - Every level measures a joint's step in people's spread of that joint (the reference's per-joint spread), and
     every step stays inside the joint limits. At a plan's start it runs 40 iterations in 8 stages, leading the hand to its target; at each refresh, 3.

4. **Motion generation** (§III-E; [`cutamp/motion/step_preview.py`](cutamp/motion/step_preview.py), `check_arm_motion`;
   [`cutamp/motion/motion_solver.py`](cutamp/motion/motion_solver.py), `solve_curobo`).
   - Valid particles are tried in the plan order (`PlanRow.order`): met first, then the score, then the likeness
     cost of the worst pick or place posture, then the rank, then the worst joint effort.
     Up to 10 are tried (`step_preview.MOTION_PLAN_TRIES`).
   - The steps are the step model's predicted motion. Each pick and place is three segments: an approach to a pre
     posture, a straight insert to the optimized posture, and a straight lift (pick) or back-out (place) to a post
     posture. A retract follows.
   - The pre and post postures come from the IK projection (levels 1 and 2), at targets 5 cm back along the grasp's
     approach. A pick whose approach is more than 45 degrees from vertical lifts 5 cm straight up instead, and such a
     place comes in from 5 cm above ([`cutamp/motion/approach.py`](cutamp/motion/approach.py)). A pre or post pose
     that puts the hand in the scene is shifted clear (`clear_shift`).
   - Each segment first tries a direct path, else cuRobo's `plan_cspace` on a MotionPlanner over all of the robot's
     joints ([`cutamp/robots/curobo.py`](cutamp/robots/curobo.py), `get_motion_planner`). Trajopt there runs the
     double-support inverse dynamics (RNEA with the floor's push split between the soles,
     [`cutamp/motion/floor_wrench.py`](cutamp/motion/floor_wrench.py)), keeps the soles on the stance, and has costs and
     success tests that hold the CoM and ZMP inside the functional stability region. Its seeds come from cuRobo's GPU
     bidirectional RRT, whose samples are drawn near the straight line between the two postures, the arms first
     ([`cutamp/motion/near_line.py`](cutamp/motion/near_line.py)).
   - Every segment then passes the balance gate (`_supported_segment_gate`): at every frame both soles stay on the
     stance, the CoM and ZMP stay inside the functional stability region, and every joint's torque and speed stay
     within their limits, at the planner's own timing.
   - When the plan search runs out with no motion found, plans that left reached grasps out (above the cut, see
     [The human posture reference](#the-human-posture-reference)) are tried once more with those grasps.

5. **Output.** The viewer plays the winning motion on its `curobo` timeline. `--save_plan` pickles the plan
   ([`cutamp/utils/plan_processor.py`](cutamp/utils/plan_processor.py), `raw_motion_plan`, schema `stage4-raw`): per
   segment its arm, its action's index, its phase (`approach`, `insert`, `lift`, `back_out`, `retract`, or a step's
   `model_preparation`, `model_step_L` or `model_step_R`) and the gripper event at its end, with positions,
   velocities and accelerations in the model's joint order; and each hand's finger joints with their open and
   closed values (`hand_shapes`). On the T2 the heading joint comes first: each segment's frames are in the heading
   of the stance the robot stands on, held in that column, so the base's pitch, roll and yaw stay smooth on a deep
   bow whichever way the stance faces; the robot's own chain gives the world pose of a row. The run's records go to `<experiment_root>/<experiment_id>/`: `config.yml`,
   `tamp_env.yml`, `overall_metrics.json`, `timer_metrics.json` and, when a plan is found, `model_evidence.json`.

## The human posture reference

When a hand target can be reached in several postures, the planner prefers the one a person would take. It reads that
posture from a table of people's recorded reaches on the T2's joints, `human_reaches.npz` beside the cuRobo YAML (right-hand
reaches and their left-hand twins; reaches made with the feet planted and a smaller set of picks made mid-walk),
built by [`builders/posture_lookup/build.py`](builders/posture_lookup/build.py)
([`cutamp/optimization/objective/posture_lookup.py`](cutamp/optimization/objective/posture_lookup.py)).

- **The reference.** A reach is looked up by a key made of the hand's position in the stance's frame (the origin midway
  between the soles, x along their mean heading), the direction of the fingers, and the stance's *stagger* (how far the
  reaching side's foot is ahead of the other) and width. The nearest reaches are averaged into the reference: a
  posture, a per-joint *spread* (how much people differ in that joint), a side lean, and a mass-centre place (people's
  own, drawn toward the support's centre where it lies less than 20 mm inside the functional region, the band of the
  optimizer's balance barrier). With no hand pose, the reference is the standing
  posture with people's standing spread.
- **The IK projection** aims its lower levels (side lean, mass centre, posture) at the reference and measures every
  joint in its spread. The hard requirements (the hand, the soles, balance, the joint limits, collisions) are
  unchanged.
- **The likeness cost** of a posture is the sum over joints, but the idle arm's, of
  `((joint - reference joint) / spread)^2`. Besides the optimizer's loop (below), it has two uses:
  - **The grasp choice** costs each usable grasp of a standing pick by the posture the IK settles on for it. It deals
    the grasps the hand reaches whose cost is at most the robot's **cut**, cheapest first. Where no reached grasp is
    under the cut, all the reached grasps are dealt. The cut is lifted last: only when the plan search has run out
    with no motion found.
  - **The plan order** puts met plans first: centred, with the worst posture's cost at or under people's level.
- **The optimizer's loop** has each pick and place posture's likeness cost and the mass centre's distance from the
  reference's place in its loss, its score and, through people's level, its plan order and its early stop; the reference is looked up again at each refresh, and its mass-centre place rides its stance between
  refreshes. A plan's recorded metrics measure against the reference, under unchanged key names: `side_lean_rad` is the
  side lean minus the reference's side lean; `com_center_distances_m` and `max_center_distance_m` are the mass
  centre's distance from the reference's mass-centre place (before, from the support's centre); and `human_costs` and
  `human_cost` are the likeness cost (before, the old posture cost). `forward_lean_rad` is still the absolute forward
  lean; it and `side_lean_rad` are recorded only, and no longer enter the score. `score` and `rank` count likeness and
  off-centre units since the likeness cost entered the loss, so they are not comparable with an earlier run's. A run that records `reference_postures` (each pick and place posture's reference, in room coordinates) measures
  this way; an earlier run does not, so the two are not comparable on those keys. `met` and `people_level` record
  whether the plan was met and the level it was judged against.
- **The cut** is the 95th percentile of the likeness cost of people's own postures made valid for the robot. It is
  measured by `python -B -m builders.posture_lookup.build cut` into `human_reaches_cut.json` beside the table, with
  each person's own costs (`own_costs`). Where the record was measured on another table, the model still loads, but
  any use of the cut or of people's level fails with a message naming the repair (`RobotModel.require_cut`,
  `RobotModel.people_level`). A record measured before people's costs were recorded still gives its cut, and is
  refused for the level. The record is tied to the reach table alone: a change to the IK or to the robot's limits
  makes it stale without any refusal, so re-measure it after one.
- **People's level** for a plan of m pick and place postures is the median, over the recorded people counted once
  each, of the worst likeness cost among m reaches drawn, with replacement, from one person's own
  (`model.people_level`). It is computed from `own_costs` for whatever m a plan has: today 20.0, 26.7 and 33.8 for
  one, two and four. A plan is judged by its worst posture, so it is compared with a person's worst reach; and every
  person counts once, because ten of the 103 recorded people hold 59% of the reaches and the heavily recorded score
  lower (a median 9 for the 19 people with over 30 reaches, 23 for the other 84).

Commands of `builders/posture_lookup/build.py`: `asset` builds the table from every recorded person and holds no one
out; `lookup-check`, `ik-check` and `cut` each hold the people out in six folds, in turn.

- `lookup-check` (the lookup alone; the mean distance of 9 body points between the looked-up posture and the person's)
  gives 4.6 cm on the 1,891 planted-feet reaches (102 people) and 8.2 cm on the 89 mid-walk picks (10 people).
- `ik-check` (the IK aimed at the reference) was valid, with the hand and soles within 5 mm and 0.05 rad and the mass
  centre inside the functional region, on 99.5% of the 1,980 held-out right-hand reaches. Its bodies were 4.6 cm from
  the person's on the 1,891 planted reaches (102 people) and 10.2 cm on the 89 mid-walk picks (10 people).

The comfort region (how far the arm alone reaches, then where the trunk turns) is built from the robot's shoulders and
arm length, kept in `human_comfort.json` (measured by the functions of
[`builders/posture_weights/comfort.py`](builders/posture_weights/comfort.py)); without a readable record the model does
not load.

**The human data** of the comfort region is this project's own measurement on the BONES-SEED motion set, kept as
statistics in
[`builders/posture_weights/human_reach_curve.json`](builders/posture_weights/human_reach_curve.json): with the feet planted,
people reach with the arm alone to about 0.9 arm lengths, then turn the chest, and bend forward more past about 1.2
arm lengths.

**Sources.** The design rests on: Kaminski, Bock and Gentile 1995 (Exp Brain Res 106:457) and Mark et al. 1997
(JEP:HPP 23:1365), people reach with the arm first and lean before the arm's limit; and Sha and Thomas 2011
(arXiv:1108.1940), hand error alone is not how people reach. Only Sha and Thomas was read in full; the other two were
read as abstracts only. The reach table, its lookup, and the numbers above are this project's own measurements.

## The robot

The robot is one `RobotModel` ([`cutamp/robots/model.py`](cutamp/robots/model.py)): its cuRobo config, joint
layout, home posture, sole frames and the facts about its hands, feet and hips that the planner reads. The planner
reads every robot fact from the model, which `load_t2()` ([`cutamp/robots/t2.py`](cutamp/robots/t2.py)) builds. The
model floats the trunk on six massless virtual base joints (`base_j_x`, `base_j_y`, `base_j_z`, `base_j_pitch`,
`base_j_roll`, `base_j_yaw`) whose limits are the legs' reach, so the IK and the motion planner move the base with the
legs while the soles stay on the stance. The head and finger joints are locked in cuRobo. The kinematics has five tool
frames: the two hands, the two soles, and `stance`, a world-fixed frame at the home mid-sole on the floor, in which the
floor's push and the ZMP are measured.

- Model (`model.name`): Booster T2 with Revo2 hands (`t2_31dof`).
- Planning joints: 35: 6 base, 7 per arm, 3 waist, 12 legs.
- Hand tool frames: `left_grasp_link`, `right_grasp_link`.
- Hand for GraspGenX: one description per hand; grasps must close the thumb's pad and a finger's pad on the object.
- Joint limits: bfm_wm's soft limits.
- Step model: `models/t2_landing/landing-land-now-s1.pt`.
- Step range: x within ±0.43 m, y 0.12 to 0.58 m, yaw −20° to 100°, travel 0.05 to 0.80 m.

The step range is the box of commands the planner may send: the swung sole's pose in the planted sole's frame, given
for a left swing (yaw is positive toes out). Each number's source is written beside it in `cutamp/robots/t2.py`.

**The T2's meshes** stay in a checkout of Booster's booster_assets, at the commit
[`PROVENANCE.yml`](builders/robot_model/t2/PROVENANCE.yml) names: `$BOOSTER_ASSETS`, else `~/booster_assets`.
Planning reads none of them. Without them the viewer shows the robot's frames only, with one warning. Building the
T2's reach map, `builders/robot_model/sphere_tools.py` and `builders/sweep_volume/t2.py` need them.

## Usage

```bash
# The blocks scene, raised onto a 0.75 m table top
uv run python -m cutamp.scripts.run_cutamp --env blocks --surface_height 0.75

# The same with no viewer, saving the plan next to the run's records
uv run python -m cutamp.scripts.run_cutamp --env blocks --surface_height 0.75 --disable_visualizer --save_plan

# A part on the floor, to be placed on a pad further out, from a settled standing start
uv run python -m cutamp.scripts.run_cutamp --env two_steps_floor_transfer
uv run python -m cutamp.scripts.run_cutamp --env two_steps_right_transfer

# A cylinder on a table in front, to be placed on a table a quarter turn to the left
uv run python -m cutamp.scripts.run_cutamp --env turn/quarter_turn_115

# The shelf (at height 0), and the cylinder or the cup on a 0.5 m table top
uv run python -m cutamp.scripts.run_cutamp --env shelf
uv run python -m cutamp.scripts.run_cutamp --env cup --surface_height 0.5

# Keyframes only (no motion planning), with fewer particles
uv run python -m cutamp.scripts.run_cutamp --env blocks --surface_height 0.75 --no-motion_plan -n 64
```

Every scene above plans with the default settings at `--seed 0` (the two `two_steps_*` scenes at their
own seed, 641): blocks at 0 and 0.75 m, the cup and the cylinder at 0.5 m, the shelf, both `two_steps_*` scenes and
`turn/quarter_turn_115`.
The test suite plans the first command end to end. `cutamp-demo` is the same entry point,
installed by `uv sync`. `uv run python -m cutamp.scripts.run_cutamp -h` lists every option:

| Option | What it does |
|---|---|
| `--env NAME_OR_PATH` | A shipped scene (below; default `blocks`) or the path of a scene YAML file. |
| `--surface_height H` | Raises the movables and surfaces `H` metres onto a static table top, 3 cm thick, that covers their footprint; the floor stays. Refused for a scene with another static object, such as the shelf's boards. |
| `--seed N` | Seeds the run, overriding the scene's own `demo_seed`. |
| `-n N` | Particles per plan (default 128). |
| `--num_opt_steps N` | The most Adam steps per plan (default 1000). |
| `--max_duration S` | The whole search's budget in seconds (default: none). |
| `--no-motion_plan` | Stops at keyframes: no motion planning. |
| `--no_cuda_graphs` | Runs the Adam step and the step model eagerly. |
| `--disable_visualizer` | No Rerun viewer. Use it for timing. |
| `--experiment_root DIR`, `--experiment_id ID` | Where the run's records go (default `/tmp/cutamp-experiments/<date and time>`). |
| `--save_plan [PATH]` | Pickles the plan: with no value, `motion_plan.pkl` beside the run's records. |

Every other setting is a field of `TAMPConfiguration` in [`cutamp/config.py`](cutamp/config.py), among them
`refresh_interval` and `early_stop_patience`.

**Scenes** ([`cutamp/problem/`](cutamp/problem/)). Each has a `floor`, a static box whose top is at z = 0. An object
can stand at its true height, touching what it rests on: the spheres that stand for it end where they meet the static
scene. One whose surface starts more than 5 mm (`UNIT_M`) inside the static scene is refused.

| Scene | What it holds |
|---|---|
| `blocks` | Two blocks and a goal pad on the floor. |
| `shelf` | A box on the lower of two boards, to be placed on a pad on the same board, under the upper board. Run at height 0. |
| `cylinder`, `cup` | A standing cylinder, or a cup mesh ([`meshes/cup.obj`](cutamp/problem/meshes/cup.obj)), and the blocks scene's pad. The scene files suggest `--surface_height 0.5`. |
| `two_steps_floor_transfer`, `two_steps_right_transfer` | A part on the floor about 0.8 m ahead, to be placed on a pad about 1.1 m ahead. The robot starts from a settled standing state of its step controller (`robot_start: synthetic_standing`); the scene's seed is 641. |

Three sets of scenes for testing stepping plans sit in their own folders; `--env <name>` or `--env <folder>/<name>`
runs one (for example `--env reach_90_95` or `--env reach/reach_90_95`):

| Folder | What it holds |
|---|---|
| `turn/` | `quarter_turn_055` to `quarter_turn_115`: a cylinder on a table top in front, to be placed on a pad on a second table top at the robot's left, 90 degrees away, its centre 0.55, 0.70, 0.85, 1.00 or 1.15 m out (both tops at 0.5 m). Run at height 0. |
| `reach/` | `reach_<bearing>_<cm>`: a part on the floor at a bearing of 0, 45 or 90 degrees and 0.85 to 1.15 m away, its pad 0.33 m further out; a standing start, seed 641. |
| `families/` | `A00` to `C02`: a block and a pad, each on its own 0.75 m table top. A: both inside the comfort region from the start; B: the place out of reach from the start, both comfortable from some other stance; C: the targets further apart than one stance serves comfortably. Seed 1. |

### The viewer

The planner streams to a [Rerun](https://rerun.io/) viewer, which it spawns. Its
[timelines](https://rerun.io/docs/reference/viewer/timeline): `opt_0` shows the best particle at each Adam step,
`rollout_0` its postures one by one, and `curobo` plays the winning motion. On a machine without a display, pass
`--disable_visualizer`, or stream to a viewer on your own machine through a reverse SSH tunnel:

1. Locally, `pip install rerun-sdk==0.27.3` (the version `pyproject.toml` pins) and run `rerun`; note the TCP port at
   the viewer's top right (usually `9876`).
2. Connect with `ssh -R 9876:127.0.0.1:9876 username@server`.
3. Run cuTAMP on the server as usual; it streams to the local viewer.

## Rebuilding the robot data

The planner reads only built files: the robot model and data under `cutamp/robots/assets/` and the step model under
`models/`. What builds them is in [`builders/`](builders/), one folder per built asset, with its inputs beside it; the
planner never imports it. Run each from the repository root.

| Folder | Builds | When | Command |
|---|---|---|---|
| `robot_model/` | the planner URDF, cuRobo YAML, collision spheres and leg reach, from the pinned vendor URDF (`t2/`, with its `PROVENANCE.yml`) and the hand-kept spheres | a new vendor copy or a sphere edit | `uv run python -B -m builders.robot_model.build_t2` |
| `sweep_volume/` | the hands' GraspGenX descriptions | a change to a hand | `uv run python -B -m builders.sweep_volume.t2` |
| `posture_weights/` | builds nothing: it holds the measured human reach curve and pick region (`human_reach_curve.json`, `human_pick_region.json`) and `comfort.py`, the measuring functions of `human_comfort.json` | the comfort record is re-measured with them | - |
| `posture_lookup/` | `human_reaches.npz`, and `human_reaches_cut.json` with `cut` and people's own costs | a change to people's recorded reaches or to the robot's IK | `uv run python -B -m builders.posture_lookup.build asset`, then `cut` |
| `step_set/` | `step_set.npz` and `step_region.npz` | the step set after a change to the robot's URDF, cuRobo YAML or reach table (the loader refuses a set built from other content; comments do not count); the region after a new step model or a new step set | `uv run python -B -m builders.step_set.step_set`, then `builders.step_set.step_region` |
| `reach_map/` | the hand reach map (`*-nominal-hand-map.npz`) | a change to the collision spheres, the balance region or the IK projection | `uv run python -m builders.reach_map.reach_map build` |
| `mujoco_fixture/` | `mujoco_fixture.npz`, MuJoCo's kinematics and masses that the tests compare the model with | a new vendor copy | with bfm_wm's Python: `builders/mujoco_fixture/t2.py` |
| `step_model/` | the step model in `models/` | a new controller checkpoint | with bfm_wm's Python: `builders/step_model/export.py` ([`models/t2_landing/README.md`](models/t2_landing/README.md)) |

The MuJoCo fixture and the step model are made with bfm_wm's Python; every other builder runs in cuTAMP's
environment, and the posture table, the step set and region and the reach map need the GPU. The robot model, the sweep
volumes, the posture files, the step set and region and the reach map are written over the shipped files (`--out`, or
`--map` for the reach map, writes elsewhere). The reach map takes about 4 minutes.

## Layout

- [`cutamp/algorithm.py`](cutamp/algorithm.py): `setup_cutamp` and `run_cutamp`, the planner's outer loop: the plan
  search's skeletons through particle sampling, the joint refinement and motion generation; the run's metrics.
- [`cutamp/config.py`](cutamp/config.py): `TAMPConfiguration` and its checks.
- [`cutamp/_curobo_internals.py`](cutamp/_curobo_internals.py): everything cuTAMP changes in cuRobo.
- [`cutamp/robots/`](cutamp/robots/): the robot.
  - `__init__.py`: `load_t2`, `RobotModel` and the cuRobo and Rerun loaders, re-exported.
  - `model.py`: `RobotModel` and `StepFacts`, and what is read from a model alone: a posture's trunk pose and hip
    height, each hand's tool transform and spheres, the cut and the comfort region.
  - `t2.py`: the robot's model and step facts.
  - `curobo.py`: cuRobo for the model: `curobo_cfg`, `get_kinematics`, `get_motion_planner`, and `RerunRobot` for the
    viewer.
  - [`assets/t2_31dof/`](cutamp/robots/assets/t2_31dof/): what the planner loads, all built by `builders/`: the
    planner URDF, the cuRobo config (`t2_31dof.yml`, with a `cutamp:` block cuRobo never reads), the collision
    spheres, `sole_base_reach.json`, the hands' GraspGenX descriptions, the posture files, the step set, step region
    and reach map, and `mujoco_fixture.npz` (which the tests compare the model with).
- [`cutamp/problem/`](cutamp/problem/): the scenes; `tamp_world.py` (`TAMPWorld`: the scene's collision model, the
  robot's kinematics, the start stance, the grasps and the usable ones per object and hand); `utils.py` (`load_env`,
  `resolve_env_path`, `raise_surface_height`).
- [`cutamp/domain/`](cutamp/domain/): `domain.py`, the fluents and operators the robot plans with, built per arm by
  one factory so the sides mirror each other, plus `LeftStep` and `RightStep`; `constraints.py`, the requirement
  types.
- [`cutamp/task_planning/`](cutamp/task_planning/): the plan search (`plan_search.py`; `step_task.py`, its actions,
  costs and order; `astar.py`, an A* that keeps yielding goals; `grounding.py`), the reachability tests
  (`reachability_tests.py`), the hand reach map (`reachability.py`, `ReachMap`), and the symbolic structures
  (`tamp_structs.py`, `base_structs.py`).
- [`cutamp/sampling/`](cutamp/sampling/): `plan.py` (a plan's starting values), `steps.py` (candidate stances and
  starting step commands), `grasps.py` (GraspGenX), `grasp_choice.py` (the grasp choice) and `placements.py`.
- [`cutamp/stepping/`](cutamp/stepping/): the step model and its checks: `landing_predictor.py` (`LandingPredictor`,
  which loads a step model), `step_set.py`, `step_bound.py` (the legs' step bound), `step_region.py`, `stance.py`
  (sole conventions) and `step_validation.py` (the planner's state against the controller's).
- [`cutamp/optimization/`](cutamp/optimization/):
  - `loop/`: `plan_optimization.py` (the joint refinement of one skeleton), `adam_loop.py` (the Adam loop, its early
    stop and its CUDA graph), `step_refresh.py` (one refresh of a block of steps, and the local landing model),
    `plan_result.py` (valid particles into rows), `rollout.py` (forward kinematics over a plan's postures) and
    `cuda_graphs.py` (`CapturedGraph`).
  - `ik/`: `projection.py` (the IK projection) and `pose_constraints.py` (the constraint projection and gradient
    transfer).
  - `objective/`: `cost_function.py` (the requirements' costs), `balance.py` (the support regions and every balance
    check), `plan_costs.py` (the preferences, the score and the requirement weights), `posture_cost.py` (the standing posture and a
    posture's offset from it), `posture_lookup.py` (the reference and the likeness cost) and `judging.py` (`CostReducer`, `ConstraintChecker`).
- [`cutamp/motion/`](cutamp/motion/): `step_preview.py` (a plan's motion from its particle and the predicted steps),
  `motion_solver.py` (the segments and the balance gate), `approach.py`, `near_line.py`, `floor_wrench.py` (the
  floor's push for cuRobo's RNEA) and `wp_balance.py` (the balance costs as Warp kernels).
- [`cutamp/utils/`](cutamp/utils/): `visualizer.py` (Rerun), `plan_processor.py` (the saved plan),
  `experiment_logger.py` (the run's records), `collision.py`, `common.py`, `placement.py`, `plan_structure.py`,
  `rerun_utils.py`, `shapes.py` and `timer.py`.
- [`cutamp/scripts/`](cutamp/scripts/): `run_cutamp.py` (the entry point) and `utils.py` (the default cost
  multipliers and tolerances).
- [`cutamp/tests/`](cutamp/tests/): the planner's tests ([Tests](#tests)).
- [`builders/`](builders/): the offline builders and their inputs
  ([Rebuilding the robot data](#rebuilding-the-robot-data)), and their tests in `builders/tests/`.
- [`models/`](models/): the step model ([Step models and robot data](#step-models-and-robot-data)).
- [`experiments/`](experiments/): `check_landing_vs_sim.py`, a step model against bfm_wm's simulator; it needs bfm_wm.

## Tests

```bash
uv run pytest                      # the whole suite, test files spread over three processes
uv run pytest -m "not slow"        # leaves out the tests that take 12 s or more
uv run pytest -n 0 cutamp/tests/test_projection.py   # one file, in this process
```

The suite is `cutamp/tests/` and `builders/tests/`. Many tests need the GPU. Tests that make grasps skip without
GraspGenX. Shared fixtures are in [`cutamp/tests/conftest.py`](cutamp/tests/conftest.py).

## Troubleshooting

- **`torch.OutOfMemoryError: CUDA out of memory`**: use fewer particles, for example `-n 32` (default 128).
- **`RuntimeError: GraspGenX's model folders are missing`** or **`GraspGenX is not installed`**: see
  [GraspGenX](#graspgenx).
- **`uv sync` or `uv run` fails on an empty `curobo/` or `GraspGenX/` folder**: run
  `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init`.
- **The T2 shows as frames only in the viewer**: its meshes are not at `$BOOSTER_ASSETS` or `~/booster_assets`
  ([The robot](#the-robot)).
- **`import cutamp` refuses the installed cuRobo**: cuTAMP runs on cuRobo v0.9.0 only, the `curobo/` submodule.
- **Two runs with the same seed differ slightly**: they usually give the same plan, but not always. cuRobo's
  kinematics backward pass sums gradients with atomic adds, whose order varies between runs.

## Acknowledgements and citation

This repo builds on cuTAMP, *Differentiable GPU-Parallelized Task and Motion
Planning* (William Shen, Caelan Garrett, Nishanth Kumar, Ankit Goyal, Tucker
Hermans, Leslie Pack Kaelbling, Tomás Lozano-Pérez and Fabio Ramos; RSS 2025;
[website](https://cutamp.github.io), [paper](https://arxiv.org/abs/2411.11833)).
Its authors thank [Balakumar Sundaralingam](https://balakumar-s.github.io/) for
his support with using and debugging [cuRobo](https://github.com/NVlabs/curobo).
If you use cuTAMP in your research, please cite:

```bibtex
@inproceedings{shen2025cutamp,
    title={Differentiable GPU-Parallelized Task and Motion Planning},
    author={Shen, William and Garrett, Caelan and Kumar, Nishanth and Goyal, Ankit and Hermans, Tucker and
            Kaelbling, Leslie Pack and Lozano-P{\'e}rez, Tom{\'a}s and Ramos, Fabio},
    booktitle={Robotics: Science and Systems},
    year={2025}
}
```

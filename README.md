# cuTAMP with Booster T1

cuTAMP plans on two robots, chosen with `--robot`: the real-legs T1 (`t1`, the
default), bfm_wm's T1 on its home stance, and the Booster T2 (`t2`)
([Booster T2](#booster-t2)). Both step.
The simplified 21-DOF model and the paper's ablation reproduce from branch
`ablation-baseline` (cuTAMP f29516b with fork f4e4ff2), and the G1-era code
from tag `paper-g1-comfix`. Both need the cuRobo fork helpYoon/curobo (with
`SETUPTOOLS_SCM_PRETEND_VERSION=0.8.0`), installed from a checkout of its own:
`curobo/` here is the v0.9.0 submodule.

> **cuRobo dependency:** cuTAMP runs on unmodified NVlabs cuRobo v0.9.0 (tag
> `v0.9.0`, commit 42498cf), pinned as the git submodule `curobo/`, with
> warp-lang 1.16 ([Installation](#installation)).
> Everything cuTAMP changes in cuRobo lives in
> [`cutamp/_curobo_internals.py`](cutamp/_curobo_internals.py), applied on
> `import cutamp`, which first checks the source of each cuRobo function it
> patches or relies on and refuses to run on any cuRobo but v0.9.0:
> - a URDF link with no inertial weighs 0, not cuRobo's 0.01 kg (the T1 has
>   11: `world` and the 10 gripper links);
> - one warp stream wrapper per CUDA stream: warp 1.16.0 registers every new
>   wrapper in a native stream map with no lock, so two threads launching
>   cuRobo kernels at once would corrupt the heap (`malloc(): unaligned tcache
>   chunk detected`);
> - trajopt's transitions compute the CoM and run RNEA a second time with the
>   floor's push on the soles (`set_external_wrench_fn`, installed by
>   `floor_wrench.install_floor_wrench`);
> - extra trajopt costs get dispatched (cuRobo's cost manager calls only its
>   own six).
>
> cuRobo still applies `velocity_scale` twice (open PR NVlabs/curobo#729), so
> the planner reads joint limits back from cuRobo. Its timeopt (on by default)
> retimes each plan to torque limits on its own RNEA, without the floor's push,
> so `get_t1_motion_planner` turns it off and the balance gate paces each
> segment. With timeopt off, trajopt times a segment at the fastest pace its
> speed, acceleration and jerk caps allow, and its success test would drop a
> segment over an effort there that fits slower, so that test leaves torque to
> the gate (`_trajopt_metrics_dict`). Trajopt's first solve runs 100 L-BFGS iterations, not v0.9.0's 50:
> on the five blocks_t1 cases v0.9.0 planned worst, 50 planned 4 and 100 all 5
> (`TRAJOPT_INITIAL_ITERS`). cuRobo's FK backward adds each link's sphere and
> tool-frame gradients with float atomics, whose order varies between warps.
> Since stage 4's line segments (each pick's and place's straight insert and
> leave), a line segment, most often a right-hand one, can differ by 1.55e-6
> to 8.52e-4 rad between same-seed runs. Particle init also sometimes accepts
> different IK confs in same-seed runs, while the motion planner is being
> built. So same-seed plans are usually, not always, bit-identical.

## Installation

cuTAMP needs Linux on x86_64 (planning needs GraspGenX, below), an NVIDIA GPU
that [cuRobo supports](https://github.com/NVlabs/curobo/blob/v0.9.0/docs/getting-started/installation.rst)
(newer than Turing, with a driver >= 580.65.06) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). `uv sync`
builds `.venv` from `uv.lock`: Python 3.10, PyTorch 2.9.1 for CUDA 12.8
(from the PyTorch index), warp-lang 1.16.0 (warp 1.10.1 fails on
`launch_bounds`) and the `curobo/` submodule, editable, with its `cu12` extra.
The exact pins in `pyproject.toml` are the versions the v0.9.0 plans were
accepted on. cuRobo v0.9.0 compiles its kernels when they first run (NVRTC,
with the headers from its `cu12` extra's NVIDIA wheels), so its install builds
nothing; cuTAMP keeps the compiled kernels in
`${XDG_CACHE_HOME:-~/.cache}/cutamp/nvrtc`, so a run compiles (3-4 s in all)
only the kernels this checkout and toolchain have not compiled before. The
balance kernels cuTAMP adds to cuRobo's trajectory optimiser
(`cutamp/motion/wp_balance.py`) are Warp kernels: Warp builds them on their
first run (0.4 to 1.2 s) and loads them from its own cache (`~/.cache/warp`)
after.

```bash
# cuRobo v0.9.0 comes as curobo/ and GraspGenX as GraspGenX/; the variable skips GraspGenX's git-LFS files
GIT_LFS_SKIP_SMUDGE=1 git clone --recursive https://github.com/helpYoon/cuTAMP.git
cd cuTAMP
uv sync
```

Run commands with `uv run` (`uv run python -m cutamp.scripts.run_cutamp ...`,
`uv run pytest`) or after `source .venv/bin/activate`. Both put `.venv/bin`,
which holds the Rerun viewer that `run_cutamp` spawns, on `PATH`.

The checkout includes the two T1 stepping inputs the default planner uses.
The learned step model has its own folder, [`models/t1_landing/`](models/t1_landing/):
`landing-seed3.pt` is the frozen bfm_wm controller and world model, run on
logical CUDA device 0 every `reik_interval` Adam steps on the particles'
commands, where its landings and their slope enter the costs.
The nominal hand reach map,
`cutamp/robots/assets/t1_29dof/t1-nominal-hand-map.npz`, guides the plan search:
the 3 cm cells each hand reaches from the home feet with the mass centre inside
the functional stability region.

> **bfm_wm is not public yet.** The step model is a frozen
> export from bfm_wm, the repository that trains the T1 controller and its world
> model. That code is not released, so it cannot be rebuilt or re-exported
> from this repository; cuTAMP loads the export without importing bfm_wm
> ([`models/t1_landing/README.md`](models/t1_landing/README.md)). The scripts
> in `experiments/` that measured the models need bfm_wm and local data.

To verify the shipped files, run this from the repository root:

```bash
sha256sum -c <<'EOF'
ab93726b7341aefd187bf4a60ab555a46403c7673a7f481f0b90f7a8b6eeb89b  cutamp/robots/assets/t1_29dof/t1-nominal-hand-map.npz
2f8002e1dcf16957a7f64d37aacb89ca10e3a579cfc1c1756d154381b90f6c47  models/t1_landing/landing-seed3.pt
EOF
```

A clone made without `--recursive` gets both submodules with
`GIT_LFS_SKIP_SMUDGE=1 git submodule update --init`, and so does a checkout
that pulls or merges a commit adding a submodule: until then that submodule's
folder is empty, and `uv sync` and `uv run` fail. Both are shallow
(`shallow = true` in `.gitmodules`): each fetches its pinned commit only, about
136 MB for cuRobo and 18 MB for GraspGenX, not its whole history.

[GraspGenX](https://github.com/NVlabs/GraspGenX) (6-DoF grasps) is pinned at
`b9429097`. On x86_64, `uv sync` installs it editable into the same env with its
`serve` extra. One of its dependencies, sharedarray, builds from source, so that
needs a C compiler. Planning a pick needs GraspGenX, since every picked
object's grasps come from it, so cuTAMP plans picks on x86_64 only: on aarch64
`uv sync` leaves GraspGenX out, because its scene tools need `usd-core`, and
planning stops at the first skeleton that picks with a `RuntimeError` that
names the platform and this paragraph. Its pins on torch,
torchvision, numpy, trimesh and yourdfpy are overridden to cuTAMP's
(`override-dependencies` in `pyproject.toml`). Its
179 MB of LFS gripper meshes and sample data are not needed: GraspGenX can take
the hand as a sweep volume (`GraspGenXSampler.from_sweep_volume`). Before
anything imports `graspgenx`, point two variables at existing folders:
`GRASPGENX_CHECKPOINT_DIR` at the model and `GRASPGENX_GRIPPER_CFG_DIR` at any
folder, which may be empty.
Otherwise its first import clones the newest heads of two Hugging Face repos,
about 2 GB, into `GraspGenX/ext/`. The model is
`adithyamurali/GraspGenXModel` at `7c834043` (1.69 GB):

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

The planner runs GraspGenX in its own process, and there is no grasp server or
grasp file. Its model loads once per process, on a background thread that
starts when planning starts with motion planning on (`start_sampler_load`);
with `--no-motion_plan` the first `grasp_sets` call loads it. When a plan
skeleton first picks an object, `grasp_sets` ([`cutamp/sampling/grasps.py`](cutamp/sampling/grasps.py))
waits for that load and makes that object shape's 6-DoF grasps once
(`generate_grasps`, about 1.6 s: the rest of the load, then the sampling;
timed apart from the planning time). An object that no skeleton picks gets no
grasps. It
sets either variable that is unset or empty to its folder above
(`~/graspgenx-model/7c834043`, `~/graspgenx-model/no-gripper-descriptions`)
and stops with an error naming this paragraph if a folder is missing, before
anything imports `graspgenx`. Any other script that imports `graspgenx` must
set both variables itself.

cuRobo's own [install guide](https://github.com/NVlabs/curobo/blob/v0.9.0/docs/getting-started/installation.rst)
has the details.

## How it works (end-to-end)

cuTAMP solves a task-and-motion problem for the T1 by searching over **plan
skeletons** (symbolic action sequences) and, for each, optimizing a batch of
**particles** (candidate continuous parameters — grasps, placements, configs)
until one satisfies every hard constraint, then motion-planning the result.

```mermaid
graph LR
    A["Task planning<br/>(domain/t1_domain → skeletons)"] --> B["Particle init<br/>(stance IK + projection)"]
    B --> C["Optimize<br/>(Adam + IK projection:<br/>hard constraints + preferences)"]
    C --> D["Motion plan<br/>(single planner,<br/>CoM/ZMP gate per segment)"]
    D --> E["Playback / save<br/>(Rerun · raw plan pickle)"]
```

1. **Task planning** — The plan search (`plan_search`), an A* search over picks,
   places and steps, hands out plans cheapest first. A step is an action of
   its own and costs 1; each foot may step once before each pick or place. A
   search node carries the set of sole pairs its steps could have produced: a
   step replaces the set by the legal landings, clear of the scene's objects, among 8,192
   uniform draws from it by the run's seed (`sampling/steps.py`), and a pick or
   place keeps the pairs from which the hand-reach map reaches its target (all
   of them where the map has no answer for it) and, for a pick, with no sole on
   the object. A pick or place that keeps no pair is not offered, so a plan the
   map cannot reach is refused. A step costs 1. A pick or place costs its
   stretch: the metres its reach, from the nearest pair it keeps
   (`landing_options.reach_distance`), goes beyond the robot's comfort region,
   over the metres of reach one step is worth. A reach inside the region costs
   nothing, so the robot stands where it reaches in comfort and steps where
   that takes more stretch off its reaches than the steps cost. The region is
   where people reach with the arm alone: a sphere of 0.9 arm lengths about the
   standing shoulder (`ComfortReach` and `read_comfort` in `robots/model.py`,
   from the robot's `human_posture_fit.json`), so a target well below the
   shoulder is allowed less distance along the floor, and one on the floor
   none. A pick is measured to the object's middle,
   a place to the nearest spot of the surface on which the object's middle can
   stand. Among plans of equal cost, those with a map answer for every target
   come first, then the one with fewer long reaches, then the one whose long
   reaches stretch least beyond the region, then the one whose picking hands rest
   nearer their objects, then the one with the largest reach margin (the stances
   its picks and places keep, on average).
2. **Particle initialization** — `PlanOptimization` (`plan_optimization.py`) starts every
   plan's particles, with or without steps. When the plan steps, the sampler
   rebuilds the search's sets from the standing soles and the plan's seed
   (`sampling/plan.reaching_set`) and starts each particle on one of the
   surviving paths of step commands: the first, counted from the particle's own
   turn, that is legal, in reach where the map has an answer and clear of its
   own scene from the particle's own feet, or the path at its turn when none is
   (`sampling/steps.draw_step_paths`). Each
   pick's usable grasps (`world.grasp_candidates`: GraspGenX score at least 0.7,
   none with a hand sphere below the object's bottom face or touching the
   object, `grasps.drop_grasps`, and none whose hand, with the object where
   the world has it, touches the static scene: the hand is rigid, so such a
   grasp is in contact on every stance) are costed by the human posture cost (see
   "The human posture cost" below): the pick posture each grasp needs is
   solved with the planner's own IK, and the grasps the hand reaches whose
   cost is at most the robot's cut are dealt to the candidates cheapest first
   (`sampling/grasp_choice.py`). Where no reached grasp is under the cut, all
   the reached grasps are dealt, cheapest first; where none is reached, score
   order. GraspGenX is asked for 2048 grasps per object shape and hand
   (`grasps.GRASP_PROPOSALS`), whatever the number of candidates.
   Only picks made from the standing stance are costed: a pick that follows
   steps keeps score order (held by the user's ruling of 2026-11-30; its
   costing, built once in commit add1f56, showed no posture benefit on the T1
   under its current fit and comes back when the T1 has a usable fit or the T2
   can step), and a re-pick is not costed (no plan can make one: the domain
   forbids it). Each place row draws its placement
   (`place_4dof_sampler`), its yaw turned so the held grasp approaches from the
   robot's side, and each pick, place and retract posture starts from the
   posture the robot stands in on its stance, which the balance-first IK
   projection (`gn_project_balanced`) takes to the hand's target. Grasps are
   never optimized.
3. **Optimization** — `optimize_plan` runs `ParticleOptimizer`
   (`adam_loop.py`) on the `PlanOptimization` as its cost: `CostFunction`'s
   hard constraints (`cost_function.py`: kinematic — the hand's pose and both
   soles on each posture's stance — motion, collision, stable-placement, and
   the `FunctionalStability` constraint: every conf's CoM inside its functional stability region)
   plus the preferences side lean, off centre and joint effort. Adam moves the
   postures, the placements and, when the plan steps, the step commands; every
   `reik_interval` steps the IK projection (`gn_project_balanced`: the CoM in
   the functional stability region, both soles on the stance and no collision first, then
   the pose, every step kept inside the joint limits) puts each posture back on
   its target. The hand and the feet are held, not costs. With no steps the
   feet stay on the starting stance and only the postures and placements move.
   Adam stops after `early_stop_patience` steps without progress and keeps the
   best-seen particles; once a particle is valid the countdown restarts only
   when a valid plan reaches a lower score. A plan's score adds whole units of
   its worst side lean (0.05 rad), its worst off-centre distance (5 mm) and
   its worst forward lean (0.05 rad) (`step_costs.plan_score`); that score is
   the optimizer's stop rule and the first key of the motions' order (step 4).
   `ConstraintChecker` decides which particles satisfy.
4. **Motion planning** — up to `motion_plan_max_retries` satisfying rows, in
   the order (score, human posture cost, balance rank, joint effort) — the
   score of step 3 first (the user, 2026-11-30: summed, so a deep fold cannot
   win on centring, as a plan folded 117 degrees back won on 15 mm of it under
   a strict order on 2026-11-25); among rows of one score, the largest human
   posture cost of the row's pick and place postures, least first; then whole
   units of side lean, then of off-centre distance; then the largest joint
   effort (`PlanRow.order`) — plan through
   `step_preview.plan_predicted_step_motion` and `motion_solver.solve_curobo`,
   first success wins. Each pick and place is three segments: an approach to a
   pre conf, a straight insert to the particle conf and a straight leave to a
   post conf (`approach.approach_targets`). By default a pick comes in along
   the hand's approach from `APPROACH_DISTANCE` back and leaves the same way,
   or lifts `LIFT_HEIGHT` straight up if its approach is more than
   `VERTICAL_CONE` from vertical; a place comes in the same way, or, past that
   cone, from `LIFT_HEIGHT` above, and always backs out along its approach. One
   stance IK solve on the posture's stance gives the pre and post confs
   (`PredictedSteppedMotion.approach`). A default pre or post pose that puts
   the hand in the static scene is moved clear of it, its rotation kept: the
   hand's spheres are rigid with the pose, so `approach.clear_shift` moves them
   (with the object's, where that pose carries it) out of contact by the
   scene's collision depth and gradient, the same solve reaches the moved
   pose, and its straight segment runs along the line that gives. That line
   must keep the open hand off the object where the hand moves without it,
   and stay within `VERTICAL_CONE` of vertical where it carries the object; a
   pose no move clears fails the candidate. Each segment first tries the direct
   path (`_direct_supported_path`), else plans with cuRobo's `plan_cspace` on
   one `MotionPlanner` over the model's cspace, so a pick or place ends exactly
   at the conf the optimizer approved; trajopt holds the hand on each line
   (`_line_motion`) and FK checks it (`check_line`). Each segment then passes
   `_supported_segment_gate`: every frame keeps both soles on the achieved
   stance and its CoM and multibody ZMP (`com_zmp_in_support`, from cuRobo's
   RNEA with the floor's push on the soles) inside the functional stability
   region at each frame's hip height, every actuated joint's speed within
   cuRobo's limit and every torque within its effort, at the planner's own
   timing; nothing slows a segment. cuRobo's success test already fails a
   trajectory outside the region, so its attempts retry it; a direct path the
   gate rejects goes to cuRobo, and a cuRobo path it rejects fails the row,
   naming the check. A row whose motion inputs are exactly equal to
   those of a row whose motion just failed is skipped, neither tried nor counted
   against the limit (`motion_plan_skipped_identical`); a pick-only plan draws
   nothing random, so its candidates are often identical. When the plan search
   has run out of plans and none gave a motion, the plans that left reached
   grasps undealt (the cut kept them out) are tried once more with those
   grasps (`lift_cut`, recorded as `cut_lifted` on the attempt): the cut is
   lifted last.
5. **Playback / save** — the Rerun visualizer renders every trajectory (both
   arms' held objects tracked); `--save_plan` pickles the plan raw
   (`stage4-raw`, `raw_motion_plan` in `utils/plan_processor.py`): per segment,
   its arm, its op's index, its phase (`approach`, `insert`, `lift`,
   `back_out` or `retract`) and the gripper event at its end, and positions,
   velocities and accelerations in the model's joint order at
   cuRobo's interpolation dt, until stage 6's schema-4 export.

`run_cutamp` (`algorithm.py`) orchestrates these stages and makes the grasps
(`grasp_sets`) of the objects a skeleton picks; `setup_cutamp` builds the
shared `TAMPWorld`.

## T1 Single-Planner Architecture (cuRobo v0.9.0)

cuTAMP plans for the T1 humanoid through a **single MotionPlanner** on one
planning model, `REAL_LEGS` (a `RobotModel`, the type in `robots/model.py`,
built in `robots/t1.py`): bfm_wm's T1
(`assets/t1_29dof/`) on a six-joint floating base, built from `t1_29dof.yml`.
The T2 plans through the same code on its own `RobotModel` (`robots/t2.py`):
35 joints, the same six base joints, two 7-joint arms, a 3-joint waist and
12 leg joints.
Its cspace, in cuRobo's order (`t1_29dof.yml`'s `joint_order`), is:

```
6 base      (base_j_x, base_j_y, base_j_z, base_j_pitch, base_j_roll, base_j_yaw)   ← massless, free
7 left arm  (Left_Shoulder_Pitch ... Left_Hand_Roll)
7 right arm (Right_Shoulder_Pitch ... Right_Hand_Roll)
1 Waist
12 legs     (Left/Right_Hip_Pitch, _Hip_Roll, _Hip_Yaw, _Knee_Pitch, then Left/Right_Ankle_Pitch, _Ankle_Roll)
= 33 DOF
```

The head and gripper joints are locked (`lock_joints`). The floating base is a
virtual chain of massless `extra_links`
(`world → base_link_x → … → base_link_yaw → Trunk`) whose limits are the
legs' reach, and nothing locks it: GN (the IK and the refresh) and the
planner move it with the legs. Both soles stand on the home stance: GN's sole
rows, the kinematic constraint and trajopt's sole tracking hold them there.
The kinematics exposes five tool frames: the hands (`left_base_link`,
`right_base_link`), the soles (`left_sole_link`, `right_sole_link`) and
`stance`, a world-fixed frame at the home mid-sole on the floor that is the
support region's frame. GN moves the base, the body and the active arm; the
idle arm keeps its start joints, so that hand rides with the trunk. The
planner's dynamics include the floor's push on the soles.

There is no per-arm "shared joint" propagation — the body joints are
genuinely shared in one cspace, so trajopt updates them coherently. The
inactive arm's tool moves through world during single-arm planning: the base,
legs and Waist carry it, and `plan_cspace` holds nothing between the endpoint
confs. The visualizer tracks both arms' held objects through every trajectory
(`motion_solver._held_obj_poses`).

## The human posture cost

When a plan can reach a hand target several ways, the planner prefers the posture
a person would take. The **human posture cost** of a posture is the sum over
joints of `weight * (joint - standing joint)^2`, the joints' moves from the
robot's standing posture on its own stance (`posture_cost.py`: the standing
posture is home carried to the stance's centre and heading). It has three
users in the planner, and outside it only the fit script reads it
(`cutamp/scripts/fit_posture_weights.py`, which measures and fits it, below):

- **The IK** shares a reach among the joints by the weights at every level
  (`projection.py`). Its last level, below the balance, the pose, the side lean
  and the centring, pulls every free joint toward the standing posture, by its
  weight, while a plan's start leads the hand to its target; in the refreshes
  after it, the last level bows and turns the trunk less instead.
- **The grasp choice** (`sampling/grasp_choice.py`) costs each usable grasp of
  a pick by the posture the planner's IK settles on for it, and deals to the
  candidates only the grasps the hand reaches whose cost is at most the
  robot's **cut**, cheapest first. The cut is the cost of the farthest natural
  human reach (1.3 to 1.5 arm lengths, bin 7 of the human curve): T2 25.61,
  T1 19.55 (`human_posture_fit.json`). The cut is strict where some reached grasp is under it; where none
  is, all the reached grasps are dealt. It is lifted last: only when the plan search
  has run out of plans and none gave a motion are the plans that left reached
  grasps undealt tried once more with those grasps. A candidate whose motion
  inputs equal those of one whose motion just failed is not tried again.
- **The motion order** breaks ties: rows are tried by score first, then by the
  human cost of their worst pick or place posture, then by balance rank, then
  by joint effort.

**Weights.** Each robot has one weight per joint group (trunk turn, trunk
bend, trunk shift, waist turn, waist bend, legs; the arms stay 1), in
`human_posture.json` beside its cuRobo YAML, which the IK reads and the T1's
step set's fingerprint hashes. A second file, `human_posture_fit.json`, holds the
fit's record (the cut, the misfit, the table against people, the date and the
sha1 of the weights it was measured on, taken of the parsed weights, so a
reformatted weights file keeps its record), so re-measuring a robot never makes
its step set stale. Where the record is missing or was measured on other
weights the model still loads, without a cut, and the grasp choice refuses to
use the cut, naming the repairs (`RobotModel.require_cut`, `read_posture_cut`).
A weight that is not positive and finite is refused when the model loads.
`cutamp/scripts/fit_posture_weights.py` measures a robot's reach postures against the human curve (`human_reach_curve.json`) and
fits the weights by Nelder-Mead on bins 0 to 7 (`--keep-weights` only
measures).

**The human data** is this project's own measurement on the BONES-SEED motion
set (`docs/research_notes/human-reach-bones-seed/report.md`): people reach with
the arm alone to about 0.9 arm lengths; then the chest turns 16 to 26 degrees
while the bend is 3 to 8; the bend takes over past 1.2 arm lengths.

**The T2's fit** follows that curve (misfit 8.3), though its bend runs 12.5 to
13.3 degrees over people's at 1.24 to 1.35 arm lengths. **The T1's fit is a poor
local answer** (misfit 29.1): its chest turns 1.4 to 2.3 times as far as people's
from 0.85 arm lengths and it leans back 11.7 degrees at short reaches. A search
started from the T2's weights fits better (11.0), but its weights fail the
planner's own balance check on every starting posture tested, so they are not
used. Against before the cost, the T1 ends a tilted start 4.0 degrees more tilted,
and in one run of the blocks scene its picks turn the trunk 40.6 and 30.1 degrees
where they turned 9.9 and 11.6 (its places 38.0 and 38.6 where they turned 61.6
and 65.4). Its fit is to be redesigned; do not read the T1's postures as improved
by the cost.

**Sources.** The design rests on: Zhang, Kuo and Chaffin 1998 (J Biomech
31:1035) and Zhang and Chaffin 2000 (Ergonomics 43:1314), weighted least squares
reproducing seated reaches with one weight per body segment; Zou et al. 2011
(Digital Human Modeling symposium), a weighted joint displacement from a neutral
posture with weights from human standing reaches; Kaminski, Bock and Gentile
1995 (Exp Brain Res 106:457) and Mark et al. 1997 (JEP:HPP 23:1365), people
reach with the arm first and lean before the arm's limit; and Sha and Thomas
2011 (arXiv:1108.1940), hand error alone is not how people reach. Only Sha and
Thomas was read in full; the other five were read as abstracts only. No
published human-fitted weights for arm against trunk were found: the weights
are this project's own fit.

## Layout

### 📁 [`models/t1_landing/`](models/t1_landing/)

The frozen learned step model (`landing-seed3.pt`, the controller and world
model) and bfm_wm's third-party
notices, exported from bfm_wm, which is not public yet; its README gives the
provenance.

### 📁 [`cutamp/robots/`](cutamp/robots/)

- **[`assets/t1_29dof/`](cutamp/robots/assets/t1_29dof/)** — the planning
  model: a pinned copy of bfm_wm's T1 (`urdf/T1_29dof.urdf`, its `meshes/`,
  `t1_actuators.npz` and the licence; `PROVENANCE.yml` gives each file's
  source and sha1) and `build_planner_model.py`, which derives the planner's
  `t1_planner.urdf` (the vendor URDF plus a `world` link and cuTAMP's articulated gripper),
  `t1_29dof.yml` (the cuRobo robot config, with a `cutamp:` block cuRobo never
  reads) and `t1_29dof_spheres.yml` from it, cuTAMP's gripper and the
  hand-kept upper-body spheres (`upper_body_spheres.yml`, gripper links
  included). The generated wrist visuals keep the vendor wrist housing and
  camera. The fingers follow the gripper joints. The generator reproduces the
  URDF, both YAML files and the two wrist meshes byte for byte.
  `write_mujoco_fixture.py` writes `mujoco_fixture.npz` (MuJoCo's FK, masses,
  inertias and soft limits on bfm_wm's `t1.xml`), which the tests check the
  model against. `t1-nominal-hand-map.npz` is the hand reach map from the
  home stance that the landing options read. `python -m cutamp.scripts.build_reach_map
  build` draws random postures, grows them with the planner's IK into the cells
  they miss (a step may not lean the trunk further back) and writes the map under
  `data/`, in about 3 minutes. Build it again after a change to the collision
  spheres, the balance region or the projection IK.
- **[`assets/t1_description/`](cutamp/robots/assets/t1_description/)** —
  cuTAMP's gripper: `gripper.urdf` (the links and joints the builder appends
  to each hand, weightless) and its 10 STL `meshes/`. Its collision spheres
  sit on each hand's base link in `t1_29dof_spheres.yml`, which both cuRobo
  and the grasp drops (`get_t1_gripper_spheres`, `TAMPWorld.hand_spheres`)
  read. `graspgenx/sweep_volume.json` is the hand as GraspGenX takes it, its
  swept volume (`scripts/graspgenx_sweep_volume.py`).
- **[`assets/envelopes/`](cutamp/robots/assets/envelopes/)** —
  `route_a_start.yml`, route A's envelope: the joint ranges the planner
  enforces (the Waist's, and the ankle pitches' up to home, so no plan pitches
  a shin back past the home stance).
- **[`assets/t2_31dof/`](cutamp/robots/assets/t2_31dof/)** — the T2's
  planning model: a pinned copy of Booster's T2 with Revo2 hands
  (`urdf/T2_31dof_Revo2Hand.urdf` and the licence; `PROVENANCE.yml` gives
  each file's source and sha1, and those of the meshes left in
  booster_assets). `build_planner_model.py` derives from it, byte for byte
  each run, `t2_planner.urdf` (the vendor URDF with bfm_wm's ankle pitch
  range, a `world` link and a grasp link fixed to each palm, the T2's tool
  frames), `t2_31dof.yml` (the cuRobo robot config, with the `cutamp:` block
  `robots/t2.py` reads), `t2_31dof_spheres.yml` and `sole_base_reach.json`
  (each leg's reach about its home sole). `write_sweep_volume.py` writes `sweep_volume_left.json` and
  `sweep_volume_right.json`, each hand as GraspGenX takes it (two boxes in its
  gripper frame and a fingertip depth), from that hand's touch pad meshes.

- [`__init__.py`](cutamp/robots/__init__.py) — `RobotContainer` and its
  factory `load_t1_container(model)`. The container's tool frames are the two
  hands; tool↔EE transforms account for T1's +X-toward-fingertips EE
  convention.

- [`envelope.py`](cutamp/robots/envelope.py) — `Envelope` and
  `load_envelope`, the envelope a policy is trained on.

- [`model.py`](cutamp/robots/model.py) — `RobotModel`, the planning model
  type both robots plan on, and what is read from a model alone: a conf's
  trunk pose and hip height (`trunk_pose_from_q`, `hip_height`), each hand's
  tool transform (`tool_from_ee`) and its tool link's spheres
  (`tool_link_spheres`).

- [`t2.py`](cutamp/robots/t2.py) — `load_t2()`, the T2's `RobotModel`, read
  from the `cutamp:` block of `t2_31dof.yml`, with its stepping facts
  (`T2_STEP`); no envelope cuts its limits.

- [`t1.py`](cutamp/robots/t1.py) — T1 module:
  - `T1Model`, the planning model as data, and its one instance `REAL_LEGS`:
    the cspace and its joint groups (`base`, `body`, `left_arm`,
    `right_arm`), home, support frame (`Support`: the frame the floor's wrench
    and the ZMP are measured in, at the home mid-sole), sole frames and
    envelope, to which `t1_curobo_cfg` cuts the model's limits (each end on
    its own, in a copy of the planner URDF, since cuRobo reads a URDF joint's
    limits only from the URDF).
  - cuRobo loaders: `get_t1_kinematics` (always `compute_com=True`; the
    world builds its other `Kinematics` on its config),
    `get_t1_motion_planner` (the
    single planner: cuRobo's RNEA in trajopt with the floor's push on the
    planted soles and each joint's torque penalized past its effort, which its
    success test leaves to the balance gate (`_trajopt_metrics_dict`), the joint
    limits bounded at `TRAJOPT_POSITION_BOUND_WEIGHT` (1e6, cuRobo's 1e4
    times 100, so paths that end on the ankle cap stay inside it), the soles held
    on the stance at every waypoint and the COM-over-polygon rollout soft
    cost).
  - The arm joint names (`LEFT_ARM_JOINT_NAMES`, `RIGHT_ARM_JOINT_NAMES`), the
    tool frames and the grippers' open and closed states.
  - `T1RerunRobot` for visualization: sets the URDF's joints by name from a
    conf in the model's cspace (the six base joints give the Trunk's world
    pose, `trunk_pose_from_q`, logged as the root transform), the fingers from
    `set_grippers` and the head at its locked values. Playback reorders the
    planner's trajectories to the model's cspace first, dropping the head and
    finger joints they also carry (`motion_solver._full_positions`).

### 📁 [`cutamp/`](cutamp/) — core

- [`tamp_world.py`](cutamp/problem/tamp_world.py) — `TAMPWorld` wraps a
  TAMPEnvironment with the collision Scene and the single `Kinematics` (built
  with `compute_com=True`); it builds no IK solver (the IK is GN's, `projection.py`)
  and no planner (`motion_solver.build_motion_planner` does). `q_init` is the
  model's home. It also holds the stance (`stance_soles`), the movables'
  GraspGenX grasps (`grasps`, same-shaped movables share one set), each hand's
  spheres for the grasp drops (`hand_spheres`) and each object and arm's grasps
  that pass them (`grasp_candidates`). Built lazily:
  `kinematics_jac` (the Jacobian twin for GN), `segment_torques` (the gate's
  torque, speed and ZMP checks), and one `site_kinematics(name)` per Adam-loop
  FK site in `FK_SITES`; all run on the single `Kinematics`'s config.

- [`_curobo_internals.py`](cutamp/_curobo_internals.py) — everything cuTAMP
  changes in cuRobo, in one file (with a `# TODO: file upstream issue` marker;
  one-off workarounds stay beside their callers: `motion_solver._attach_object`
  / `_detach_object`): `install_curobo_patches` (run on `import cutamp`: the
  source check, the parser's mass floor and the warp stream cache),
  `set_external_wrench_fn` (RNEA's second pass) and `add_extra_cost`
  (custom-cost dispatch on the planner's trajopt optimizer rollouts).

- [`balance.py`](cutamp/optimization/objective/balance.py) — single source of
  truth for the balance geometry, both regions built from the two soles where
  they stand: the soles' hull (`physical_support_planes`) and the functional
  stability region (`functional_region_planes`: the hull pulled in by hip
  height), the only region balance is held to, each posture or frame at its
  own hip height. One barrier, `com_barrier` (outside quadratic plus an inside margin,
  `COM_INSIDE_MARGIN` / `COM_INSIDE_WEIGHT`, with `COM_TOL` its value on the
  side), serves `compute_com_polygon_penalties` (the `FunctionalStability`
  constraint) and `ComOverAchievedStanceCost` with `ZmpOverAchievedStanceCost`
  (trajopt's costs): a motion's CoM and ZMP are pushed to stay inside the
  region its end postures are held to. Also here: the soles' tolerances
  (`SOLE_POS_TOL`, `SOLE_ROT_TOL`, `soles_planted`) and, for the trajectory
  gate, `com_zmp_in_support` (each frame's CoM and multibody ZMP, the ZMP from
  the floor's wrench, RNEA's first-pass base wrench) and `functional_margins`
  (each frame's CoM and ZMP distance inside the region).

- [`floor_wrench.py`](cutamp/motion/floor_wrench.py) — the floor's push on the
  planted soles: `install_floor_wrench` hooks it into trajopt's RNEA, and
  `SegmentTorques` runs cuRobo's two RNEA passes with it on a plan's frames;
  its `floor` is the first pass's base wrench, the floor's wrench on the robot,
  from which the gate takes the ZMP.

- [`motion_solver.py`](cutamp/motion/motion_solver.py) — drives the plan skeleton
  through the single planner on a row's predicted stances (`solve_curobo`, fed
  by `step_preview.plan_predicted_step_motion`). Per operator, each segment
  goes to a conf (a pick or place three, each tagged with its phase: approach,
  insert, then lift or back-out; a retract one), first on the direct path
  (`_direct_supported_path`), else with `plan_cspace`, then passes
  `_supported_segment_gate`: every frame keeps both soles on the achieved
  stance and its CoM and ZMP inside the functional stability region at its hip
  height, every speed and torque within its limit, at the planner's own
  timing; a direct path that fails it goes to cuRobo. Each segment is appended
  to `accum_plans` (with `held_objs`, `_held_obj_poses` for every arm holding
  an object), then the
  object is attached/detached via the AttachmentManager. A held mesh is fit on
  its convex hull (`held_fit_obstacle`): cuRobo's VOXEL fit inscribes its
  spheres, and a thin wall such as cup_t1's holds none of use. Playback walks
  `accum_plans` and hands each entry to the visualizer. The run metrics get the
  gate's `traj_com_min_margin` and `traj_zmp_min_margin` (distances inside the
  functional stability region), plus `plan_duration_s` and
  `guided_approach_poses` (each pre or post pose moved out of contact: its op,
  how far it moved, its line's length and angle from the default line).

- [`motion/near_line.py`](cutamp/motion/near_line.py) — where cuRobo's RRT
  looks for a path when the straight one fails: near the straight line between
  the two postures, widening step by step (`near_line_samples`), each joint
  spread by how far it moves a sole, so the arms go first and the legs, waist
  and trunk only as far as the search needs (`sole_shares`).

- [`motion/approach.py`](cutamp/motion/approach.py) — how the hand comes to a
  pick or a place and leaves it: the default pre and post targets and their
  lines (`approach_targets`, `line_directions`, `is_vertical`), the move that
  takes a blocked pose out of the scene (`clear_shift`), the open hand's check
  along a line (`hand_meets_object`), and their knobs, search settings rather
  than robot limits (`APPROACH_DISTANCE`, `LIFT_HEIGHT`, `VERTICAL_CONE`,
  `SHIFT_STEPS`, `LINE_SAMPLES`, and the line check's `LINE_TOL`,
  `LINE_BACKTRACK` and `LINE_END_TOL`).

- [`sampling/grasps.py`](cutamp/sampling/grasps.py) — the grasps: `grasp_sets` runs
  GraspGenX's graspmoe planner on an object shape's surface points when a
  skeleton first picks it (its diffusion grasps and the box grasps on the top and the
  sides, all kept with their scores), seeded, so every process gets the same
  grasps. A grasp is a 6-DoF pose of GraspGenX's gripper frame in the object
  frame, `[x, y, z, qw, qx, qy, qz]`. Here too: init's drop rule
  (`drop_grasps`).

- [`sampling/grasp_choice.py`](cutamp/sampling/grasp_choice.py) — the grasp choice:
  costs a pick's grasps by the human posture cost and deals them, the cut
  strict and lifted last (`cost_grasps`, `deal`, `choose_grasps`; which picks
  are costed, `standing_picks`); `optimization/objective/posture_cost.py` holds
  the cost.
- [`sampling/placements.py`](cutamp/sampling/placements.py) — the placement and yaw samplers
  (`place_4dof_sampler`, `sample_yaw`, the place yaw's `AZIMUTH_CONE`); grasps
  come from GraspGenX (`grasps.py`).

- [`task_planning/`](cutamp/task_planning/) — the symbolic layer:
  `plan_search.py` (the plan search, `plan_search`: cheapest plans first),
  `astar.py` (a generic A* that keeps yielding goals),
  `step_task.py` (the search's task: steps as actions, reach as the
  precondition of a pick or place),
  `landing_options.py` (the hand-reach map's answers for a set of stances, and
  how far a pick or place reaches) and
  `grounding.py` (the actions whose preconditions hold in a state), over the
  structs in `tamp_structs.py` and `base_structs.py`.

- [`domain/`](cutamp/domain/) — `constraints.py` and `costs.py` (the
  requirement labels the operators carry), and:

- [`t1_domain.py`](cutamp/domain/t1_domain.py) — TAMP domain (fluents + operators)
  for T1, built per arm by one factory for the fluents and one for the
  operators, so the two sides mirror each other: `LeftAt` / `RightAt`,
  `LeftHolding` / `RightHolding`, …, and `LeftMoveFree`, `LeftMoveHolding`,
  `LeftPick`, `LeftPlace`, `LeftRetractHolding`, `LeftRetractFree` and their
  `Right…` twins.

- [`config.py`](cutamp/config.py) — `TAMPConfiguration`; its `robot` is one of
  `ROBOTS`, `t1` (the default) or `t2`. Notable defaults: `num_particles`
  128; the IK projection every `reik_interval=5` steps; `cuda_graphs=True`;
  `early_stop_patience=50`; `motion_plan_max_retries=10`.

- [`algorithm.py`](cutamp/algorithm.py) — `setup_cutamp` + `run_cutamp`
  outer loop: every plan the plan search proposes, with or without steps, goes
  through `optimize_plan` (`plan_optimization.py`), and every failed motion
  plan's message goes into the run metrics (`motion_plan_failures`).

- [`adam_loop.py`](cutamp/optimization/loop/adam_loop.py) — Adam-based optimization over
  particles; respects `left_q0` / `right_q0` as fixed initial-state. Holds the
  best-seen snapshot and early stop (`_BestSnapshot`) and the CUDA step graph
  (`G_step`; `--no_cuda_graphs` runs it eagerly); the plan's refresh is
  `PlanOptimization.refresh`.

- [`projection.py`](cutamp/optimization/ik/projection.py) — batched damped Gauss-Newton
  projection of the warm conf onto a moved pose target, balance first:
  `gn_project_balanced`, whose level 1 keeps the CoM in the stance's
  functional stability region, both soles on the stance, the robot out of
  collision with the scene, itself and the movable objects (one row on the
  summed penetration, `collision_penetration`, aimed 5 mm past contact, a
  solver margin), whose level 2 is the pose, least squares inside it, and
  whose preference levels below it follow a plan's rank: level 3 the side
  lean toward 0 (`_side_lean_row`), level 4 the CoM toward the support's
  centre in the freedom left (`_centring_step`), and level 5, last: while
  the start leads the hand to its target, the least human posture cost, every
  free joint pulled toward the standing posture on the row's stance, each by
  its weight (`_posture_step`); in the refreshes (`upright_last`), the trunk's
  bow and turn toward 0 (`_upright_rows`). A row in
  contact, or whose step would carry the CoM past a region bound that levels
  1-2 leave it inside, takes the shorter step (levels 1-3's, or levels 1-2's
  if even that would). Every level weighs the joints by the model's human
  posture weights: each Jacobian's columns are scaled by 1/sqrt(weight) and
  each step scaled back, so each level takes its least weighted step; level
  1 keeps its rows, targets and margins. Every step is scaled inside the
  joint limits, with no cuRobo during Adam.

- [`cuda_graphs.py`](cutamp/optimization/loop/cuda_graphs.py) — `CapturedGraph` capture and
  replay of those graphs, refusing a replay once a device address it
  baked in has moved.

- [`cost_function.py`](cutamp/optimization/objective/cost_function.py) — hard constraints
  (kinematic, with both soles against the stance; motion; collision; stable
  placement; and the `FunctionalStability` constraint, over every `q_*` conf), each on
  the conf's own stance (`achieved_stances`). `PlanOptimization` adds the
  preferences (side lean, off centre, joint effort).

- [`judging.py`](cutamp/optimization/objective/judging.py) — how a cost dict is
  judged: `ConstraintChecker` evaluates which particles satisfy every hard
  constraint (the satisfying set), and `CostReducer` reduces the cost dict to
  one weighted cost per particle (multipliers from `scripts/utils.py`), which
  Adam descends. Both read a table by requirement type and name through one
  lookup.

- [`experiment_logger.py`](cutamp/utils/experiment_logger.py) — `ExperimentLogger`
  records per-run metrics and timings.

- [`rollout.py`](cutamp/optimization/loop/rollout.py) — FK rollout helpers used by the cost
  graph (forward kinematics on the model's full cspace).

- [`conf_locking.py`](cutamp/optimization/loop/conf_locking.py) — per-conf gradient masks
  (`build_grad_masks` / `apply_grad_masks`) that zero the inactive arm's
  DOFs, and for a retract conf the base and body too, so Adam can't move them.

- [`problem/`](cutamp/problem/) — `TAMPEnvironment`, `load_env` (it normalizes
  each pose's quaternion and resolves a mesh's `file_path` against the env
  file's folder), `resolve_env_path` (`--env`: a shipped name or a path) and
  `raise_surface_height` (`--surface_height`: the movables and surfaces go up
  onto a static `table` top, `TABLE_THICKNESS` thick with its top at the
  height, that covers their xy box; the floor and the other statics stay
  put). Each scene in `assets/` has a `floor`, a static cuboid whose top is at
  z = 0:
  - `blocks_t1`: two blocks and a goal pad on the floor;
  - `shelf_t1`: a box on the lower of two boards, to be placed on a pad on
    the same board. The upper board leaves no room for a top-down hand, so
    the box needs a side or angled grasp. It runs at height 0, and the box
    stands on the robot's left, since a one-object scene plans the left arm
    first;
  - `cylinder_t1` and `cup_t1`: a standing cylinder, and a cup mesh
    (`meshes/cup.obj`, from `scripts/make_cup_mesh.py`), each with
    blocks_t1's pad, run at `--surface_height 0.5`.

- [`utils/visualizer.py`](cutamp/utils/visualizer.py) — Rerun visualizer.
  `log_joint_trajectory_with_mat4x4s(traj, mat4x4s, …)` accepts any number
  of held-object transforms per trajectory.

- [`utils/plan_processor.py`](cutamp/utils/plan_processor.py) —
  `raw_motion_plan` builds the plan `--save_plan` writes, schema `stage4-raw`:
  per segment, its arm, op index, phase and gripper event, and the model's
  joints' positions, velocities and accelerations at
  cuRobo's interpolation dt.

- Other [`utils/`](cutamp/utils/): `collision.py` (`WorldCollisionCost`,
  the sphere-vs-scene collision cost), `common.py` (pose / transform helpers,
  `get_world_cfg`), `shapes.py` (`sample_greedy_surface_spheres`),
  `rerun_utils.py`, and `timer.py` (`TorchTimer`, GPU-synchronized timing).

### 📁 [`cutamp/tests/`](cutamp/tests/)

Each test file's docstring says what it checks; shared fixtures and helpers
live in [`conftest.py`](cutamp/tests/conftest.py). Run with:
`uv run python -m pytest -q cutamp/tests`
(GPU required for the integration tests).

### 📁 [`cutamp/scripts/`](cutamp/scripts/)

- [`run_cutamp.py`](cutamp/scripts/run_cutamp.py) — main entry point
  (installed as `cutamp-demo`). `--robot` picks the robot, `t1` (the default)
  or `t2`; `--env` picks the scene, a shipped
  name (`blocks_t1`, the default, `shelf_t1`, `cylinder_t1`, `cup_t1`,
  `two_steps_floor_transfer`, `two_steps_right_transfer`) or an
  env file's path; `--surface_height` raises its movables and surfaces onto a
  table top, `--seed` seeds the sampling, and `--save_plan PATH` (or `auto`,
  or no value: `motion_plan.pkl` next to the run's metrics) saves the raw
  plan (`stage4-raw`, the model's joints).
- [`graspgenx_sweep_volume.py`](cutamp/scripts/graspgenx_sweep_volume.py) —
  the hand's swept volume as GraspGenX takes it (two boxes in its gripper
  frame and a fingertip depth), from the gripper's meshes, into
  `t1_description/graspgenx/sweep_volume.json`.
- [`fit_posture_weights.py`](cutamp/scripts/fit_posture_weights.py) — fits a
  robot's human posture weights to the BONES-SEED reach curve and measures its
  cut (`--robot t1|t2`; `--keep-weights` measures only); writes
  `human_posture.json` and the record `human_posture_fit.json`.
- [`make_cup_mesh.py`](cutamp/scripts/make_cup_mesh.py) — writes cup_t1's
  `meshes/cup.obj`, a revolved, watertight cup.
- [`real_legs_report.py`](cutamp/scripts/real_legs_report.py) — the saved
  plans under a directory of `run_cutamp` experiment directories: per joint,
  the peak torque against its effort and the peak speed against the motor's
  knee speed and cuRobo's limit; per run, the largest Trunk tilt and sole
  drift, the gate's margins, and any segment past an effort
  (`PREFIX.json`, `PREFIX.md`).
- [`utils.py`](cutamp/scripts/utils.py) — the default cost multipliers and
  constraint tolerances, and `setup_logging`.

## Usage

The default T1 planner's plan search chooses a hand and an ordered footstep
sequence for each pick and place. It requests one GraspGen-X grasp per particle
for each object (128 by default) and optimizes the particles in the Adam loop.
A plan with steps is optimized in the same loop: each step's command (where the
swung sole lands, x, y and yaw in the planted sole's frame) is an Adam variable,
and the commands start on the landings the plan search found: the sampler
rebuilds the search's sets of legal landings from the plan's seed, and each
particle takes a surviving path that passes the tests from its own feet, or the
path at its turn when none does (`sampling/steps.draw_step_paths`). Every
`reik_interval` Adam
steps a refresh runs `landing-seed3.pt`, the controller and world model, on
every particle's commands; its landings and their slope enter the costs, and
each pick and place posture goes through the planner's IK projection on its new
stance (`projection.gn_project_balanced`: balance and
feet, then the hand, then the side lean toward 0, then the CoM toward the
centre, then last little trunk bow and turn), as it does
once at the start, there with the least human posture cost last. At
every Adam step each pick and place posture is put back on its hand target and
its stance, each retract on its stance. An Adam step
replays one recorded CUDA graph: the put-back, the arm's rollout, the costs, the
backward pass and the shares handed on to the commands and placements; the
refresh and the Adam update run eagerly. The loop stops as in
step 3 of "How it works" above, its clock restarted only by a valid plan of
a lower score, and at once when the best plan, the valid one of the lowest
score, has its side lean and CoM distance both under one unit: the loop does
not wait for the forward lean alone to fall further.

A stepped plan's loss carries three preferences for every pick and place
posture, each in its unit: side lean, centring and joint effort
(`step_costs.py`). Every requirement it keeps as a cost has a weight per
particle that doubles at each refresh while the particle violates it
(`RequirementWeights`), and the step's own checks enter as straight lines in
the commands, their value and slope read at the last refresh.

Nothing is run after the loop: the particles feasible at its last refresh go to
arm motion planning. Each landing is judged by itself, not by its distance from
the command: the step's own checks, the landed sole flat on the floor, the
step's clearances and its range. The planner tries feasible particles in order
of their score: whole units of the worst pick/place side lean (0.05 rad), of
the worst CoM distance to the support polygon centroid (5 mm) and of the worst
forward lean (0.05 rad), added. Equal scores go to the smaller side lean, then
the smaller CoM distance, then the lower worst joint effort. Adding the units
keeps a small gain in one preference from buying a large loss in another: a
strict order once returned a posture folded 117° backward because it was
15 mm better centred. It returns the first connected motion on the first
successful skeleton. If optimization or motion planning fails, the plan search
supplies the next skeleton; when it runs out, the planner reports failure. Use
`--max_duration` to bound this search.
A connected prediction carries the status `model_predicted_motion`.

The `two_steps_floor_transfer` demo starts the learned-step planner from a
synthetic standing start: the landing model's home pose with a settled controller
history (`robot_start: synthetic_standing` in the scene file). Its CLI sampling
seed is 641. The planner generates fresh grasp candidates and chooses the footsteps
on each invocation. Use `--seed` to try another draw. Select the `curobo` timeline
in Rerun to play the complete motion.

```bash
# Right-side four-step benchmark, with a complete motion in Rerun
uv run python -m cutamp.scripts.run_cutamp --env two_steps_right_transfer --motion_plan

# Full run with motion planning, no visualizer
uv run python -m cutamp.scripts.run_cutamp -n 64 --disable_visualizer

# With Rerun visualizer
uv run python -m cutamp.scripts.run_cutamp -n 64

# Save the raw plan (stage4-raw) next to the run's metrics
uv run python -m cutamp.scripts.run_cutamp -n 64 --save_plan auto

# Another scene: the shelf (at height 0), or the cylinder or the cup on a 0.5 m table top
uv run python -m cutamp.scripts.run_cutamp -n 64 --env shelf_t1
uv run python -m cutamp.scripts.run_cutamp -n 64 --env cylinder_t1 --surface_height 0.5

# Eager Adam steps and refreshes (no CUDA graphs)
uv run python -m cutamp.scripts.run_cutamp --no_cuda_graphs

# Several runs, each saving its plan, then the real-leg report over them
for s in 0 1 2; do
    uv run python -m cutamp.scripts.run_cutamp -n 64 --save_plan auto \
        --disable_visualizer --seed $s --experiment_root /tmp/study --experiment_id run_s$s
done
uv run python -m cutamp.scripts.real_legs_report --study /tmp/study --out /tmp/study/real_legs
```

The report measures sole drift from the home stance, so its sole-drift columns
mean something only for plans that take no step.

`uv run python -m cutamp.scripts.run_cutamp -h` lists every option.

**Preferences**: among valid plans, the optimizer prefers less side lean,
the CoM nearer the support's centre (weighted by `--com_center_weight`),
less forward lean and less joint effort; the hand and the feet are held by the
IK projection every `reik_interval` steps, not costed.

### Booster T2

`--robot t2` plans on the Booster T2 with Revo2 hands:

```bash
uv run python -m cutamp.scripts.run_cutamp --robot t2 --env blocks_t1 --surface_height 0.75
```

The T2 steps through the T1's code path, on its own stepping files
(`T2_STEP` in `cutamp/robots/t2.py`, with the source of each number):
the learned step model `models/t2_landing/landing-all-s1-landC.pt`, exported
from bfm_wm (its README gives the provenance and the sha256), the step set
`cutamp/robots/assets/t2_31dof/step_set.npz` and the hand reach map
`cutamp/robots/assets/t2_31dof/t2-nominal-hand-map.npz`. The step set is
rebuilt with `python -B -m cutamp.scripts.build_step_set --robot t2` (about
8 minutes), the reach map with `python -m cutamp.scripts.build_reach_map
build --robot t2` (about 4 minutes), which writes under `data/t2-reachability/`
and reads the hands' meshes from booster_assets (below).
Planning reads none of Booster's meshes. The viewer reads them from a
booster_assets checkout at `$BOOSTER_ASSETS`, else `~/booster_assets`, and
without them shows the robot's frames, with one warning;
`write_sweep_volume.py` reads them too.

A run on either robot records `robot` in its `config.yml`; its metrics'
`grasp_candidates` give, per object and hand it drew grasps for, four counts:
the grasps GraspGenX gave, those scoring at least 0.7, those the hand's
spheres also kept (off the object, its bottom face and the static scene) and
those kept in the end (on the T2, only grasps whose
closing brings the thumb's pad and a finger's pad onto the object);
`grasp_choice` gives, per costed pick (`"object:arm"`), `given`, `gate`,
`hand_checks` (the kept count), `reached`, `under_cut`, `cut_exceeded`,
`dealt`, `cut_lifted` and `seconds`; `human_cost` is the returned
candidate's largest posture cost over its picks and places and `human_costs`
the cost of each; `motion_plan_skipped_identical` counts the candidates not
tried again; and its saved plan's `hand_shapes` give each hand's driven
finger joints and their open and closed values.

### Remote visualization with Rerun

The visualizer streams to a [Rerun](https://rerun.io/) viewer; toggle its
[timelines](https://rerun.io/docs/reference/viewer/timeline) to see the
optimization and the plan. On a machine without a display, either pass
`--disable_visualizer` or stream to a viewer on your local machine through a
reverse SSH tunnel:

1. Locally, `pip install rerun-sdk==0.27.3` (`pyproject.toml`'s pin) and run
   `rerun`; note the TCP port at the viewer's top right (usually `9876`).
2. Connect with `ssh -R 9876:127.0.0.1:9876 username@server`.
3. Run cuTAMP on the server as usual; it streams to the local viewer.

## Troubleshooting

- **`torch.OutOfMemoryError: CUDA out of memory`** — use fewer particles
  (default 128),
  e.g. `-n 32`.

## Key Design Decisions

1. **Inactive-arm handling** — nothing holds the inactive hand: GN IK, the
   GN refresh and the optimizer's gradient masks keep the inactive arm's
   joints fixed, so that hand rides with the trunk when they move the body,
   and `plan_cspace` holds nothing between confs.
   Both arms participate in GN, particle and motion-planning collision checks.
   Every returned manipulation and retract frame, including samples introduced
   by retiming, is checked for self-collision with the planner's active spheres
   and any attached object. For scene collisions, a pick's insert disables its
   object, a place's insert disables its support surface and its back-out
   disables the released object, each for the whole robot. The resampling
   stage still relies on cuRobo's original scene and joint-limit checks.

2. **Retract after pick/place** — the per-arm `RetractHolding` (collision checks
   exclude held object) and `RetractFree` (empty gripper) operators move toward
   the model's home after each manipulation. Retract confs start from one
   stance IK solve on their stance; Adam moves them, the IK projection holds
   the soles, and the hard collision, joint-limit and `FunctionalStability` constraints
   shape the result.

3. **cuRobo internals isolated** — every workaround that reaches into cuRobo's
   private API lives in
   [`cutamp/_curobo_internals.py`](cutamp/_curobo_internals.py) so a
   future cuRobo upgrade has one place to audit. The exceptions are the
   one-off workarounds beside their callers (`_attach_object` /
   `_detach_object`) and plain `curobo._src` imports
   (the cost base classes and `SelfCollisionCost`, `utils/collision.py`'s
   scene collision, `floor_wrench.py`'s `Dynamics` and quaternion helper).
   cuRobo itself is unmodified: the patches check its source
   on import, so an upgrade fails loudly until they are re-audited.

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

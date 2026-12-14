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

"""The TAMP domain of a two-armed humanoid that steps: its fluents, operators and initial state."""

from typing import Sequence

from cutamp.task_planning import Fluent, Operator, OperatorMetadata, Parameter, State

# Parameter types
Conf = "conf"
Traj = "traj"
Pose = "pose"
Grasp = "grasp"

Movable = "movable"
Surface = "surface"
Sole = "sole"


def _arm_fluents(arm: str) -> dict[str, Fluent]:
    """Return one arm's fluents by key, each named <Arm><key>."""
    s = arm.capitalize()
    return {
        "At": Fluent(f"{s}At", [Parameter("q", Conf)]),
        "HandEmpty": Fluent(f"{s}HandEmpty"),
        "CanMove": Fluent(f"{s}CanMove"),
        "JustMoved": Fluent(f"{s}JustMoved"),
        "JustPicked": Fluent(f"{s}JustPicked"),
        "JustPlaced": Fluent(f"{s}JustPlaced"),
        # The grasp-free twin of HoldingWithGrasp, for scene goals, which cannot name a grasp.
        "Holding": Fluent(f"{s}Holding", [Parameter("obj", Movable)]),
        "HoldingWithGrasp": Fluent(f"{s}HoldingWithGrasp", [Parameter("obj", Movable), Parameter("grasp", Grasp)]),
    }


_ARM_FLUENTS = {arm: _arm_fluents(arm) for arm in ("left", "right")}
_LEFT, _RIGHT = _ARM_FLUENTS["left"], _ARM_FLUENTS["right"]

IsMovable = Fluent("IsMovable", [Parameter("obj", Movable)])
IsSurface = Fluent("IsSurface", [Parameter("surface", Surface)])
HasNotPickedUp = Fluent("HasNotPickedUp", [Parameter("obj", Movable)])
On = Fluent("On", [Parameter("obj", Movable), Parameter("surface", Surface)])

LeftSoleAt = Fluent("LeftSoleAt", [Parameter("sole", Sole)])
RightSoleAt = Fluent("RightSoleAt", [Parameter("sole", Sole)])
LeftFootFresh = Fluent("LeftFootFresh")
RightFootFresh = Fluent("RightFootFresh")
StandingAt = Fluent("StandingAt", [Parameter("q", Conf)], tells_states_apart=False)

# Every fluent, each arm fluent left then right, then the arm-free ones.
FLUENTS = [f for pair in zip(_LEFT.values(), _RIGHT.values()) for f in pair] + [
    IsMovable,
    IsSurface,
    HasNotPickedUp,
    On,
    LeftSoleAt,
    RightSoleAt,
    StandingAt,
    LeftFootFresh,
    RightFootFresh,
]


# The operators' parameters, named without an arm.
q = Parameter("q", Conf)
q_start = Parameter("q_start", Conf)
q_end = Parameter("q_end", Conf)
q_retract = Parameter("q_retract", Conf)
traj = Parameter("traj", Traj)

obj = Parameter("obj", Movable)
surface = Parameter("surface", Surface)

grasp = Parameter("grasp", Grasp)
placement = Parameter("placement", Pose)


sole_l = Parameter("sole_l", Sole)
sole_r = Parameter("sole_r", Sole)
q_stand = Parameter("q_stand", Conf)
q_land = Parameter("q_land", Conf)
sole_from = Parameter("sole_from", Sole)
sole_planted = Parameter("sole_planted", Sole)
sole_to = Parameter("sole_to", Sole)
q_left_at = Parameter("q_left_at", Conf)
q_right_at = Parameter("q_right_at", Conf)
# The stance literals every arm operator requires, and their parameter names.
_STANCE =[LeftSoleAt(sole_l), RightSoleAt(sole_r), StandingAt(q_stand)]
_STANCE_NAMES = (sole_l.name, sole_r.name, q_stand.name)


def _arm_operators(arm: str) -> list[Operator]:
    """Return one arm's six operators, whose moves take both arms' CanMove until the retract so the arms never
    interleave."""
    me, other = _ARM_FLUENTS[arm], _ARM_FLUENTS["right" if arm == "left" else "left"]
    s = arm.capitalize()
    at, empty, can_move, other_can_move = me["At"], me["HandEmpty"], me["CanMove"], other["CanMove"]
    holding, holding_grasp = me["Holding"], me["HoldingWithGrasp"]
    just_moved, just_picked, just_placed = me["JustMoved"], me["JustPicked"], me["JustPlaced"]

    move_free = Operator(
        f"{s}MoveFree",
        [q_start, traj, q_end],
        preconditions=[at(q_start), empty(), can_move(), other_can_move()] + _STANCE,
        add_effects=[at(q_end), just_moved()],
        del_effects=[at(q_start), can_move(), other_can_move()],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_motion=True, arm=arm),
    )
    move_holding = Operator(
        f"{s}MoveHolding",
        [obj, grasp, q_start, traj, q_end],
        preconditions=[at(q_start), holding(obj), holding_grasp(obj, grasp), can_move(), other_can_move()] + _STANCE,
        add_effects=[at(q_end), just_moved()],
        del_effects=[at(q_start), can_move(), other_can_move()],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_motion=True, arm=arm),
    )
    pick = Operator(
        f"{s}Pick",
        [obj, grasp, q],
        preconditions=[at(q), empty(), IsMovable(obj), just_moved(), HasNotPickedUp(obj)] + _STANCE,
        add_effects=[holding(obj), holding_grasp(obj, grasp), just_picked(), LeftFootFresh(), RightFootFresh()],  # JustPicked triggers the retract
        del_effects=[empty(), just_moved(), HasNotPickedUp(obj)],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_actionable=True, action_type="pick", arm=arm),
    )
    place = Operator(
        f"{s}Place",
        [obj, grasp, placement, surface, q],
        preconditions=[at(q), holding(obj), holding_grasp(obj, grasp), IsSurface(surface), just_moved()] + _STANCE,
        add_effects=[empty(), just_placed(), On(obj, surface), LeftFootFresh(), RightFootFresh()],  # JustPlaced triggers the retract
        del_effects=[holding(obj), holding_grasp(obj, grasp), just_moved()],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_actionable=True, action_type="place", arm=arm),
    )
    # Retracts move the arm back towards home after a pick or place.
    retract_holding = Operator(
        f"{s}RetractHolding",
        [obj, grasp, q_start, traj, q_retract],
        preconditions=[at(q_start), holding(obj), holding_grasp(obj, grasp), just_picked()] + _STANCE,
        add_effects=[at(q_retract), can_move(), other_can_move(), StandingAt(q_retract)],
        del_effects=[at(q_start), just_picked(), StandingAt(q_stand)],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_motion=True, action_type="retract", arm=arm),
    )
    retract_free = Operator(
        f"{s}RetractFree",
        [q_start, traj, q_retract],
        preconditions=[at(q_start), empty(), just_placed()] + _STANCE,
        add_effects=[at(q_retract), can_move(), other_can_move(), StandingAt(q_retract)],
        del_effects=[at(q_start), just_placed(), StandingAt(q_stand)],
        context=_STANCE_NAMES,
        metadata=OperatorMetadata(is_motion=True, action_type="retract", arm=arm),
    )
    return [move_free, move_holding, pick, place, retract_holding, retract_free]


LeftMoveFree, LeftMoveHolding, LeftPick, LeftPlace, LeftRetractHolding, LeftRetractFree = _arm_operators("left")
RightMoveFree, RightMoveHolding, RightPick, RightPlace, RightRetractHolding, RightRetractFree = _arm_operators("right")

ARM_OPERATORS = [
    LeftMoveFree, RightMoveFree,
    LeftMoveHolding, RightMoveHolding,
    LeftPick, RightPick,
    LeftPlace, RightPlace,
    LeftRetractHolding, RightRetractHolding,
    LeftRetractFree, RightRetractFree,
]


def _step_operator(foot: str) -> Operator:
    """Return the <Foot>Step operator, which moves ``foot``'s sole while the other stays planted, with both arms free
    and the feet taking turns."""
    mine, other = (LeftSoleAt, RightSoleAt) if foot == "left" else (RightSoleAt, LeftSoleAt)
    fresh, other_fresh = (LeftFootFresh, RightFootFresh) if foot == "left" else (RightFootFresh, LeftFootFresh)
    left_at, right_at = _LEFT["At"], _RIGHT["At"]
    return Operator(
        f"{foot.capitalize()}Step",
        [sole_from, sole_planted, sole_to, q_stand, q_land, q_left_at, q_right_at],
        preconditions=[mine(sole_from), other(sole_planted), StandingAt(q_stand), _LEFT["CanMove"](),
                       _RIGHT["CanMove"](), fresh(), left_at(q_left_at), right_at(q_right_at)],
        add_effects=[mine(sole_to), StandingAt(q_land), other_fresh(), left_at(q_land), right_at(q_land)],
        del_effects=[mine(sole_from), StandingAt(q_stand), fresh(), left_at(q_left_at), right_at(q_right_at)],
        metadata=OperatorMetadata(action_type="step"),
    )


LeftStep, RightStep = _step_operator("left"), _step_operator("right")
#: The step operators, which the plan search adds to the arm operators.
STEP_OPERATORS = [LeftStep, RightStep]


def get_initial_state(movables: Sequence[str] = (), surfaces: Sequence[str] = ()) -> State:
    """Return the ground initial state for ``movables`` and ``surfaces``, with the arms at ``left_q0`` and
    ``right_q0`` and the robot standing at ``left_q0``."""
    initial_state = {
        _LEFT["At"].ground("left_q0"),
        _RIGHT["At"].ground("right_q0"),
        _LEFT["HandEmpty"].ground(),
        _RIGHT["HandEmpty"].ground(),
        _LEFT["CanMove"].ground(),
        _RIGHT["CanMove"].ground(),
        LeftSoleAt.ground("sole0"),
        RightSoleAt.ground("sole1"),
        StandingAt.ground("left_q0"),
        LeftFootFresh.ground(),
        RightFootFresh.ground(),
    }
    for movable in movables:
        initial_state.add(IsMovable.ground(movable))
        initial_state.add(HasNotPickedUp.ground(movable))

    for surface in surfaces:
        initial_state.add(IsSurface.ground(surface))

    initial_state = frozenset(initial_state)
    return initial_state

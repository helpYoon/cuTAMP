"""Keep real penetration and unrelated collisions in the liftoff gate."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from curobo.scene import Cuboid

from cutamp import motion_solver


@pytest.mark.parametrize("case, cleared", [
    ("tangent", True),
    ("true_overlap", False),
    ("later_overlap", False),
    ("robot_link", False),
    ("other_obstacle", False),
    ("not_separating", False),
    ("no_nominal_contact", False),
])
def test_pickup_tangency(monkeypatch, case, cleared):
    part_z = .735 if case != "no_nominal_contact" else .7349
    part = Cuboid(name="part", dims=[.03] * 3, pose=[0, 0, part_z, 1, 0, 0, 0])
    table = Cuboid(name="table", dims=[.24, .24, .03], pose=[0, 0, .705, 1, 0, 0, 0])
    world = SimpleNamespace(get_object=lambda name: part, statics=[table])
    local = torch.tensor([[[0., 0., .73, .01], [0., 0., 0., -100.]],
                          [[0., 0., .7301, .01], [0., 0., 0., -100.]]])
    if case == "not_separating":
        local[1, 0] = local[0, 0]
    # The model reports collision sphere positions in a flat per-state ordering.
    kin = SimpleNamespace(compute_kinematics=lambda state: SimpleNamespace(robot_spheres=local))
    params = SimpleNamespace(get_sphere_index_from_link_name=lambda name: torch.tensor([0]))
    planner = SimpleNamespace(kinematics=kin, attachment_manager=SimpleNamespace(kinematics_params=params))
    depths = torch.zeros(3, 2)
    depths[0, int(case == "robot_link")] = 1e-3 if case == "true_overlap" else 5e-8
    if case == "later_overlap":
        depths[1, 0] = 5e-8
    other = torch.zeros(2, 2)
    if case == "other_obstacle":
        other[0, 0] = 5e-8

    @contextmanager
    def without_world_obstacle(planner, name):
        assert name == "table"
        yield

    monkeypatch.setattr(motion_solver, "_disabled_world_obstacle", without_world_obstacle)
    monkeypatch.setattr(motion_solver, "_motion_collisions", lambda *args, **kwargs: (None, other))
    result = motion_solver._clear_pickup_tangency(
        planner, world, None, torch.zeros(3, 1), .01, depths, "part", "right",
    )
    assert bool((result == 0).all()) is cleared
    if not cleared:
        assert result is depths

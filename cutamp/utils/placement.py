"""Moving a placement onto its support surface's top, inside the surface's footprint."""

import torch

from cutamp.utils.common import action_4dof_to_mat4x4, transform_spheres

PLACEMENT_SUPPORT_GAP_M = 0.002  # Height of a placed object's bottom above the surface top, in metres.


def project_supported_placement(pose, obj_spheres, surface_bounds):
    """Return ``pose`` moved so the object's sphere centers sit inside the surface footprint and its bottom on top."""
    spheres = transform_spheres(obj_spheres, action_4dof_to_mat4x4(pose))
    xy = spheres[..., :2]
    lo = surface_bounds[0, :2] - xy.amin(dim=-2)
    hi = surface_bounds[1, :2] - xy.amax(dim=-2)
    # An object wider than the surface on an axis is centered on that axis.
    shift = torch.where(lo <= hi, torch.zeros_like(lo).clamp(min=lo, max=hi), (lo + hi) / 2)
    bottom = (obj_spheres[:, 2] - obj_spheres[:, 3]).min()
    height = (surface_bounds[1, 2] + PLACEMENT_SUPPORT_GAP_M - bottom).expand_as(pose[..., 2:3])
    return torch.cat((pose[..., :2] + shift, height, pose[..., 3:4]), dim=-1)

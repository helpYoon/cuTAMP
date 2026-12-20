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

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TAMPConfiguration:
    # Particles sampled and optimized per plan.
    num_particles: int = 128

    # Adam steps at most per plan.
    num_opt_steps: int = 1_000
    # Adam steps without progress after which the loop stops, 0 to never stop early (not even on a met plan).
    early_stop_patience: int = 50
    lr: float = 7e-3  # Adam's learning rate
    conf_lr: float = 2.226e-2  # Adam's learning rate for robot configurations

    # The whole search's time budget in seconds, None for no budget.
    max_loop_dur: Optional[float] = None

    # Adam steps between refreshes, which rerun the landing model and project each posture onto its constraints.
    refresh_interval: int = 5
    # Replay the Adam step and the landing model as CUDA graphs.
    cuda_graphs: bool = True

    # Plan the arm motions with cuRobo after optimization.
    curobo_plan: bool = True

    # Use the Rerun visualizer, else none.
    enable_visualizer: bool = True

    # Root directory for experiment logs.
    experiment_root: str = "/tmp/cutamp-experiments"


def validate_tamp_config(config: TAMPConfiguration):
    """Raise ValueError if a setting of ``config`` is out of range."""
    if config.num_particles <= 0:
        raise ValueError(f"num_particles must be positive, not {config.num_particles}")

    if config.num_opt_steps <= 0:
        raise ValueError(f"num_opt_steps must be positive, not {config.num_opt_steps}")
    if config.early_stop_patience < 0:
        raise ValueError(f"early_stop_patience must be >= 0, not {config.early_stop_patience}")
    if config.lr <= 0:
        raise ValueError(f"Learning rate (lr) must be positive, not {config.lr}")
    if config.conf_lr <= 0:
        raise ValueError(f"Configuration learning rate (conf_lr) must be positive, not {config.conf_lr}")
    if config.refresh_interval <= 0:
        raise ValueError(f"refresh_interval must be positive, not {config.refresh_interval}")

    if config.max_loop_dur is not None and config.max_loop_dur <= 0:
        raise ValueError(f"max_loop_dur must be positive or None, not {config.max_loop_dur}")

import numpy as np
from typing import List
from config import WorldConfig


def generate_path(config: WorldConfig, num_waypoints: int = 12) -> np.ndarray:
    """
    Generate a winding GPS path through the woodland.

    Returns an (N, 3) array of waypoints (x, y, z).
    The path runs roughly from y=10 to y=size_y-10 with lateral wandering.
    """
    rng = np.random.RandomState(config.seed + 1)
    sx, sy = config.size_x, config.size_y

    start_x = sx * 0.5 + rng.uniform(-sx * 0.1, sx * 0.1)
    end_x = sx * 0.5 + rng.uniform(-sx * 0.1, sx * 0.1)

    y_vals = np.linspace(10.0, sy - 10.0, num_waypoints)
    x_vals = np.interp(
        y_vals,
        [y_vals[0], y_vals[-1]],
        [start_x, end_x],
    )
    # Add winding
    x_vals += rng.uniform(-sx * 0.15, sx * 0.15, size=num_waypoints)
    x_vals = np.clip(x_vals, 10.0, sx - 10.0)

    # Fixed altitude for all waypoints
    from config import DroneConfig
    z_vals = np.full(num_waypoints, DroneConfig().cruise_altitude)

    return np.column_stack([x_vals, y_vals, z_vals])

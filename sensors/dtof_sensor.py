import numpy as np
from typing import Tuple
from config import SensorConfig
from world.environment import Environment


class DTOFSensor:
    """
    Simulated DTOF (Direct Time-of-Flight) matrix depth sensor.

    Produces a (res_y, res_x) depth image and converts it to a point cloud
    in the world frame.

    Coordinate conventions
    ----------------------
    World frame : right-hand, Z-up, X-east, Y-north
    Drone heading : angle in radians, CCW from +X axis
    """

    def __init__(self, config: SensorConfig):
        self.config = config
        self._precompute_body_rays()

    def _precompute_body_rays(self):
        """Pre-compute unit ray directions in drone body frame."""
        cfg = self.config
        fov_h = np.radians(cfg.fov_horizontal)
        fov_v = np.radians(cfg.fov_vertical)

        # Pixel angles
        h_angles = np.linspace(-fov_h / 2, fov_h / 2, cfg.resolution_x)
        v_angles = np.linspace(-fov_v / 2, fov_v / 2, cfg.resolution_y)

        hh, vv = np.meshgrid(h_angles, v_angles)   # (res_y, res_x)

        # Body-frame ray: forward=+Y, right=+X, up=+Z
        rx = np.sin(hh) * np.cos(vv)
        ry = np.cos(hh) * np.cos(vv)
        rz = np.sin(vv)

        # Normalise (already unit length due to sin/cos construction, but be safe)
        norms = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
        self._body_rays = np.stack([rx / norms, ry / norms, rz / norms], axis=-1)
        # Shape: (res_y, res_x, 3)

    def _body_to_world(self, heading: float, pitch: float = 0.0) -> np.ndarray:
        """
        Rotate body-frame rays to world frame.

        Returns (res_y * res_x, 3) world-frame unit directions.
        """
        # Drone body axes in world frame
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        cos_p, sin_p = np.cos(pitch), np.sin(pitch)

        # Forward vector (with pitch)
        fwd = np.array([cos_h * cos_p, sin_h * cos_p, sin_p])
        # Right vector (perpendicular to forward in XY, no pitch on right axis)
        right = np.array([sin_h, -cos_h, 0.0])
        # Up = fwd × right ... simpler:
        up = np.array([-cos_h * sin_p, -sin_h * sin_p, cos_p])

        # body_rays: (res_y, res_x, 3)  components: x=right, y=fwd, z=up
        rays_flat = self._body_rays.reshape(-1, 3)  # (N, 3)
        world_rays = (rays_flat[:, 0:1] * right +
                      rays_flat[:, 1:2] * fwd +
                      rays_flat[:, 2:3] * up)    # (N, 3)
        return world_rays

    def sense(self, drone_pos: np.ndarray, heading: float,
              environment: Environment, pitch: float = 0.0,
              add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast all sensor rays and return depth image + point cloud.

        Returns
        -------
        depth_image : (res_y, res_x) float array of distances in metres
        point_cloud : (M, 3) array of hit points in world frame (only actual hits)
        """
        cfg = self.config
        world_rays = self._body_to_world(heading, pitch)          # (N, 3)
        origins = np.tile(drone_pos, (world_rays.shape[0], 1))    # (N, 3)

        distances = environment.cast_rays_batch(origins, world_rays, cfg.max_range)  # (N,)

        if add_noise:
            noise = np.random.normal(0, cfg.noise_std, distances.shape)
            distances = np.clip(distances + noise, cfg.min_range, cfg.max_range)

        # Build point cloud from hits (distances < max_range)
        hit_mask = distances < cfg.max_range * 0.999
        hit_distances = distances[hit_mask]
        hit_rays = world_rays[hit_mask]
        point_cloud = drone_pos + hit_rays * hit_distances[:, np.newaxis]

        depth_image = distances.reshape(cfg.resolution_y, cfg.resolution_x)
        return depth_image, point_cloud

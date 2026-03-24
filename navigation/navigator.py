import numpy as np
from enum import Enum
from typing import Optional
from config import NavigationConfig, DroneConfig


def _wrap_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class NavState(Enum):
    NAVIGATE = 'navigate'        # normal sector-steer toward waypoint
    CIRCUMNAVIGATE = 'circ'      # wall-follow around a blocking obstacle


# Circumnavigation tuning constants
_CIRC_BLOCK_TIME = 1.5          # seconds heading must be blocked before committing
_CIRC_PATH_HALF_WIDTH = 1.8     # metres – cone half-width for "path clear" test
_CIRC_TARGET_DIST_FACTOR = 0.42 # target wall dist = obstacle_influence_dist * this
_CIRC_MIN_TRAVEL = 3.5          # metres to travel around obstacle before exit allowed
_CIRC_MAX_TIME = 30.0           # seconds – forced exit if circumnavigation stalls


class Navigator:
    """
    Two-state navigator: sector-steering + active circumnavigation.

    NAVIGATE state
    --------------
    Scores N_SECTORS angular bins ahead of the drone using point-cloud
    clearance and direction-to-waypoint.  Steers toward the highest-scoring
    sector.

    CIRCUMNAVIGATE state
    --------------------
    Entered when the desired heading is continuously blocked for
    _CIRC_BLOCK_TIME seconds.  The drone selects the clearer side
    (left / right) and wall-follows the obstacle boundary at a target
    stand-off distance.  Once the direct path to the waypoint is clear
    *and* the drone is at least as close to the waypoint as its entry
    position, it transitions back to NAVIGATE.

    Altitude is controlled by a separate P-controller in both states.
    """

    N_SECTORS = 9
    SECTOR_HALF_FOV = 70.0   # degrees

    def __init__(self, waypoints: np.ndarray,
                 nav_config: NavigationConfig,
                 drone_config: DroneConfig):
        self.waypoints = waypoints
        self.nav_cfg = nav_config
        self.drone_cfg = drone_config
        self.current_wp_idx = 0
        self.finished = False

        # State machine
        self._state = NavState.NAVIGATE
        self._block_timer = 0.0          # time desired heading has been blocked

        # Circumnavigation bookkeeping
        self._circ_side = 0              # +1 = wall on right, -1 = wall on left
        self._circ_enter_pos: Optional[np.ndarray] = None
        self._circ_travel = 0.0          # distance traveled since entering circ
        self._circ_min_wp_dist = np.inf  # closest we've been to WP during circ
        self._circ_timer = 0.0

        self._last_pos: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    @property
    def current_waypoint(self) -> np.ndarray:
        return self.waypoints[self.current_wp_idx]

    @property
    def state_name(self) -> str:
        return self._state.value

    # ------------------------------------------------------------------
    def compute_velocity(self, drone_pos: np.ndarray, heading: float,
                         point_cloud: np.ndarray, dt: float) -> np.ndarray:
        """
        Return desired world-frame velocity vector (m/s).

        Parameters
        ----------
        drone_pos   : (3,) position in world frame
        heading     : drone heading in radians (CCW from +X)
        point_cloud : (M, 3) DTOF hit points in world frame
        dt          : simulation timestep seconds
        """
        if self.finished:
            return np.zeros(3)

        # ---- Advance waypoint ----------------------------------------
        wp = self.waypoints[self.current_wp_idx]
        if np.linalg.norm(drone_pos[:2] - wp[:2]) < self.drone_cfg.waypoint_reach_radius:
            if self.current_wp_idx < len(self.waypoints) - 1:
                self.current_wp_idx += 1
                wp = self.waypoints[self.current_wp_idx]
                # Reset circumnavigation state on waypoint switch
                self._state = NavState.NAVIGATE
                self._block_timer = 0.0
            else:
                self.finished = True
                return np.zeros(3)

        to_wp = wp[:2] - drone_pos[:2]
        desired_heading = float(np.arctan2(to_wp[1], to_wp[0]))

        # ---- Track travel distance -----------------------------------
        if self._last_pos is not None:
            step = float(np.linalg.norm(drone_pos[:2] - self._last_pos[:2]))
            if self._state == NavState.CIRCUMNAVIGATE:
                self._circ_travel += step
                self._circ_timer += dt
                cur_wp_dist = float(np.linalg.norm(drone_pos[:2] - wp[:2]))
                if cur_wp_dist < self._circ_min_wp_dist:
                    self._circ_min_wp_dist = cur_wp_dist
        self._last_pos = drone_pos.copy()

        # ================================================================
        if self._state == NavState.NAVIGATE:
            horiz_vel = self._navigate(drone_pos, heading, point_cloud,
                                       desired_heading, dt)
        else:  # CIRCUMNAVIGATE
            horiz_vel = self._circumnavigate(drone_pos, point_cloud,
                                             desired_heading, dt)
        # ================================================================

        speed = self._compute_speed(drone_pos, point_cloud)
        norm = np.linalg.norm(horiz_vel)
        if norm > 1e-6:
            horiz_vel = horiz_vel / norm * speed

        vz = self._altitude_control(drone_pos, point_cloud)
        return np.array([horiz_vel[0], horiz_vel[1], vz])

    # ------------------------------------------------------------------
    # NAVIGATE helpers
    # ------------------------------------------------------------------

    def _navigate(self, drone_pos: np.ndarray, heading: float,
                  point_cloud: np.ndarray, desired_heading: float,
                  dt: float) -> np.ndarray:
        """Sector steering; transitions to CIRCUMNAVIGATE when blocked."""
        best_heading = self._sector_steer(drone_pos, heading, point_cloud,
                                          desired_heading)

        heading_dev = abs(_wrap_angle(best_heading - desired_heading))
        path_blocked = self._is_path_blocked(drone_pos, point_cloud, desired_heading)

        if path_blocked and heading_dev > np.radians(40):
            self._block_timer += dt
        else:
            self._block_timer = max(0.0, self._block_timer - dt * 2)

        if self._block_timer >= _CIRC_BLOCK_TIME:
            self._enter_circumnavigation(drone_pos, point_cloud, heading)
            return self._circumnavigate(drone_pos, point_cloud, desired_heading, dt)

        return np.array([np.cos(best_heading), np.sin(best_heading)])

    def _sector_steer(self, drone_pos: np.ndarray, heading: float,
                      point_cloud: np.ndarray, desired_heading: float) -> float:
        """Score N_SECTORS bins and return the best steering heading."""
        n = self.N_SECTORS
        half_fov = np.radians(self.SECTOR_HALF_FOV)
        rel_angles = np.linspace(-half_fov, half_fov, n)
        sector_width = 2 * half_fov / n
        clearances = np.full(n, self.nav_cfg.obstacle_influence_dist * 2.0)

        if point_cloud.shape[0] > 0:
            rel = point_cloud - drone_pos
            horiz_dists = np.linalg.norm(rel[:, :2], axis=1)
            bearings = np.arctan2(rel[:, 1], rel[:, 0])
            rel_bearings = np.array([_wrap_angle(b - heading) for b in bearings])

            z_ok = np.abs(rel[:, 2]) < 2.5
            fwd = (rel[:, 0] * np.cos(heading) + rel[:, 1] * np.sin(heading)) > 0

            for i, s_ang in enumerate(rel_angles):
                lo, hi = s_ang - sector_width / 2, s_ang + sector_width / 2
                in_sec = (rel_bearings >= lo) & (rel_bearings < hi) & z_ok & fwd
                if np.any(in_sec):
                    clearances[i] = float(np.min(horiz_dists[in_sec]))

        world_angles = heading + rel_angles
        hdiffs = np.array([_wrap_angle(wa - desired_heading) for wa in world_angles])
        dir_score = np.cos(hdiffs)
        emrg = self.nav_cfg.emergency_stop_dist
        inf_d = self.nav_cfg.obstacle_influence_dist
        clear_score = np.where(
            clearances < emrg, -100.0,
            np.clip(clearances / inf_d, 0.0, 1.0),
        )
        scores = clear_score * 2.5 + dir_score * 1.5
        return float(world_angles[int(np.argmax(scores))])

    def _is_path_blocked(self, drone_pos: np.ndarray, point_cloud: np.ndarray,
                         desired_heading: float) -> bool:
        """True if there is a point cloud hit in the desired direction cone."""
        if point_cloud.shape[0] == 0:
            return False
        d = np.array([np.cos(desired_heading), np.sin(desired_heading)])
        rel2 = point_cloud[:, :2] - drone_pos[:2]
        proj = rel2 @ d
        perp = np.linalg.norm(rel2 - proj[:, np.newaxis] * d, axis=1)
        inf_d = self.nav_cfg.obstacle_influence_dist
        in_path = (proj > 0.5) & (proj < inf_d) & (perp < _CIRC_PATH_HALF_WIDTH)
        return bool(np.any(in_path))

    # ------------------------------------------------------------------
    # CIRCUMNAVIGATE helpers
    # ------------------------------------------------------------------

    def _enter_circumnavigation(self, drone_pos: np.ndarray,
                                point_cloud: np.ndarray, heading: float):
        """Choose side and initialise circumnavigation state."""
        left_c, right_c = self._left_right_clearance(drone_pos, point_cloud, heading)
        # Prefer the side with more clearance; break ties by going left
        self._circ_side = +1 if right_c > left_c else -1
        self._circ_enter_pos = drone_pos.copy()
        self._circ_travel = 0.0
        self._circ_timer = 0.0
        self._circ_min_wp_dist = np.linalg.norm(
            drone_pos[:2] - self.current_waypoint[:2]
        )
        self._block_timer = 0.0
        self._state = NavState.CIRCUMNAVIGATE

    def _circumnavigate(self, drone_pos: np.ndarray, point_cloud: np.ndarray,
                        desired_heading: float, dt: float) -> np.ndarray:
        """
        Wall-following tangent steering.

        Finds the centroid of nearby obstacle points (weighted by inverse
        distance), computes a wall-following tangent in the chosen direction,
        then adds a stand-off correction to maintain a target distance.
        """
        # ---- Check exit conditions -----------------------------------
        if self._can_exit(drone_pos, point_cloud, desired_heading):
            self._state = NavState.NAVIGATE
            self._block_timer = 0.0
            return np.array([np.cos(desired_heading), np.sin(desired_heading)])

        # Forced exit on timeout (try direct heading)
        if self._circ_timer > _CIRC_MAX_TIME:
            self._state = NavState.NAVIGATE
            self._block_timer = 0.0
            return np.array([np.cos(desired_heading), np.sin(desired_heading)])

        # ---- Find wall centroid --------------------------------------
        target_dist = self.nav_cfg.obstacle_influence_dist * _CIRC_TARGET_DIST_FACTOR

        if point_cloud.shape[0] > 0:
            rel2 = point_cloud[:, :2] - drone_pos[:2]          # (M, 2)
            dists2 = np.linalg.norm(rel2, axis=1)               # (M,)
            near = dists2 < self.nav_cfg.obstacle_influence_dist
            if np.any(near):
                w = 1.0 / (dists2[near] + 0.1)
                centroid = np.average(rel2[near], weights=w, axis=0)
                wall_dist = float(np.linalg.norm(centroid))
                wall_unit = centroid / (wall_dist + 1e-6)

                # Wall-following tangent: rotate wall_unit 90° CW for +side, CCW for -side
                tangent = self._circ_side * np.array([wall_unit[1], -wall_unit[0]])

                # Stand-off correction: push away if too close, pull in if too far
                dist_error = wall_dist - target_dist
                correction = wall_unit * (dist_error / max(target_dist, 0.5))

                steer = tangent + correction * 0.5
                norm = np.linalg.norm(steer)
                if norm > 1e-6:
                    return steer / norm

        # No nearby obstacle — drift toward waypoint until wall is found again
        return np.array([np.cos(desired_heading), np.sin(desired_heading)])

    def _can_exit(self, drone_pos: np.ndarray, point_cloud: np.ndarray,
                  desired_heading: float) -> bool:
        """
        Return True when:
          1. The direct path to the waypoint is clear, AND
          2. We've traveled at least _CIRC_MIN_TRAVEL around the obstacle, AND
          3. We're at least as close to the waypoint as when we entered.
        """
        if self._circ_travel < _CIRC_MIN_TRAVEL or self._circ_enter_pos is None:
            return False

        wp_dist = float(np.linalg.norm(drone_pos[:2] - self.current_waypoint[:2]))
        entry_dist = float(np.linalg.norm(
            self._circ_enter_pos[:2] - self.current_waypoint[:2]
        ))
        if wp_dist > entry_dist * 0.97:
            return False

        return not self._is_path_blocked(drone_pos, point_cloud, desired_heading)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _left_right_clearance(self, drone_pos: np.ndarray,
                              point_cloud: np.ndarray,
                              heading: float):
        """Return (left_clearance, right_clearance) in the forward hemisphere."""
        if point_cloud.shape[0] == 0:
            return 20.0, 20.0
        rel = point_cloud[:, :2] - drone_pos[:2]
        fwd = np.array([np.cos(heading), np.sin(heading)])
        right = np.array([np.sin(heading), -np.cos(heading)])
        fwd_proj = rel @ fwd
        right_proj = rel @ right
        dists = np.linalg.norm(rel, axis=1)

        fwd_mask = fwd_proj > 0
        left_pts = fwd_mask & (right_proj < 0)
        right_pts = fwd_mask & (right_proj >= 0)

        left_c = float(np.min(dists[left_pts])) if np.any(left_pts) else 20.0
        right_c = float(np.min(dists[right_pts])) if np.any(right_pts) else 20.0
        return left_c, right_c

    def _compute_speed(self, drone_pos: np.ndarray, point_cloud: np.ndarray) -> float:
        speed = self.drone_cfg.cruise_speed
        # Slow down near obstacles regardless of state
        if point_cloud.shape[0] > 0:
            min_d = float(np.min(np.linalg.norm(point_cloud - drone_pos, axis=1)))
            emrg = self.nav_cfg.emergency_stop_dist
            slow_d = self.nav_cfg.obstacle_influence_dist * 0.5
            if min_d < emrg:
                speed *= 0.05
            elif min_d < slow_d:
                frac = (min_d - emrg) / (slow_d - emrg)
                speed *= max(0.15, frac)
        # Also slow slightly in circumnavigation for tighter cornering
        if self._state == NavState.CIRCUMNAVIGATE:
            speed *= 0.75
        return float(speed)

    def _altitude_control(self, drone_pos: np.ndarray,
                          point_cloud: np.ndarray) -> float:
        target_alt = self.drone_cfg.cruise_altitude
        if point_cloud.shape[0] > 0:
            rel = point_cloud - drone_pos
            horiz = np.linalg.norm(rel[:, :2], axis=1)
            low_close = (rel[:, 2] < 0) & (horiz < 5.0)
            if np.sum(low_close) > 5:
                target_alt = min(self.drone_cfg.max_altitude,
                                 self.drone_cfg.cruise_altitude + 1.5)
        alt_error = target_alt - drone_pos[2]
        return float(np.clip(alt_error * self.nav_cfg.altitude_kp,
                             -self.drone_cfg.max_vertical_speed,
                             self.drone_cfg.max_vertical_speed))

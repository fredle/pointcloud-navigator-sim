import numpy as np
from config import DroneConfig
from world.environment import Environment


class DroneState:
    def __init__(self, position: np.ndarray, heading: float, config: DroneConfig):
        self.position = np.array(position, dtype=float)
        self.velocity = np.zeros(3)
        self.heading = float(heading)
        self.pitch = 0.0
        self.config = config
        self.crashed = False
        self.trajectory: list = [position.copy()]
        self._collision_count = 0

    def update(self, desired_velocity: np.ndarray, dt: float, environment: Environment):
        """Advance drone physics one timestep with collision handling."""
        if self.crashed:
            return

        # Smooth velocity (first-order lag)
        alpha = min(1.0, dt * 4.0)
        self.velocity = self.velocity * (1 - alpha) + desired_velocity * alpha

        # Clamp speed
        speed = np.linalg.norm(self.velocity)
        if speed > self.config.max_speed:
            self.velocity = self.velocity / speed * self.config.max_speed

        # Integrate position
        new_pos = self.position + self.velocity * dt
        new_pos[2] = max(new_pos[2], self.config.min_altitude)

        # Update heading/pitch from velocity
        if np.linalg.norm(self.velocity[:2]) > 0.1:
            self.heading = np.arctan2(self.velocity[1], self.velocity[0])
        horiz_speed = np.linalg.norm(self.velocity[:2])
        if horiz_speed > 0.1:
            self.pitch = np.arctan2(self.velocity[2], horiz_speed)

        # Collision handling: try to bounce rather than crash immediately
        if environment.check_collision(new_pos, radius=0.3):
            self._collision_count += 1
            # Try backing off (reverse velocity component)
            bounce = self.position - self.velocity[:3] * dt * 2
            bounce[2] = max(bounce[2], self.config.min_altitude)
            if environment.check_collision(bounce, radius=0.3):
                # Truly trapped - mark as crashed
                if self._collision_count > 10:
                    self.crashed = True
                # Don't move this step
            else:
                self.position = bounce
                self.velocity *= -0.3   # damped bounce
        else:
            self._collision_count = 0
            self.position = new_pos

        self.trajectory.append(self.position.copy())

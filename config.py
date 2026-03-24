from dataclasses import dataclass, field


@dataclass
class SensorConfig:
    """DTOF matrix sensor configuration."""
    resolution_x: int = 16      # horizontal pixels
    resolution_y: int = 12      # vertical pixels
    fov_horizontal: float = 90.0   # degrees
    fov_vertical: float = 60.0     # degrees
    max_range: float = 15.0        # metres
    noise_std: float = 0.03        # metres
    min_range: float = 0.1         # metres (blind spot)


@dataclass
class DroneConfig:
    cruise_speed: float = 2.5      # m/s
    max_speed: float = 5.0
    max_vertical_speed: float = 1.5
    cruise_altitude: float = 4.0   # metres above ground
    min_altitude: float = 2.0
    max_altitude: float = 15.0
    waypoint_reach_radius: float = 2.5  # metres – switch to next waypoint


@dataclass
class NavigationConfig:
    obstacle_influence_dist: float = 6.0   # metres
    repulsion_strength: float = 4.0
    attraction_strength: float = 1.0
    altitude_kp: float = 1.2
    stuck_timeout: float = 4.0     # seconds before random perturbation
    emergency_stop_dist: float = 1.2  # metres


@dataclass
class WorldConfig:
    size_x: float = 120.0
    size_y: float = 120.0
    num_trees: int = 90
    num_bushes: int = 50
    num_obstacles: int = 12       # fallen logs / rocks
    seed: int = 42


@dataclass
class SimConfig:
    dt: float = 0.05              # simulation timestep seconds
    max_duration: float = 300.0   # seconds
    sensor: SensorConfig = field(default_factory=SensorConfig)
    drone: DroneConfig = field(default_factory=DroneConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    vis_update_every: int = 4     # render every N sim steps

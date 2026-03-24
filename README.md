# Drone Woodland Navigator Simulator

A Python simulator for a drone navigating through dense woodland using a DTOF (Direct Time-of-Flight) matrix sensor for obstacle avoidance, GPS waypoints for path following, and a compass for heading control.

## Overview

The simulator models a drone flying a pre-defined GPS path through a procedurally generated woodland environment containing trees, bushes, and fallen logs. A configurable DTOF matrix sensor generates a live point cloud of nearby obstacles, which feeds a potential-field navigation algorithm that steers the drone along the path while avoiding collisions.

```
┌─────────────────────────────────────────────┐
│           Simulation Architecture           │
│                                             │
│  World ──► Environment (trees/bushes/logs)  │
│  World ──► GPS Waypoint Path                │
│                                             │
│  Sensors:                                   │
│    DTOF Matrix ──► Point Cloud              │
│    GPS         ──► Noisy Position           │
│    Compass     ──► Noisy Heading            │
│                                             │
│  Navigation:                                │
│    Attractive force  → next waypoint        │
│    Repulsive forces  ← point cloud hits     │
│    Altitude control  ↕ cruise height        │
│    Anti-stuck logic  ↻ random perturbation  │
│                                             │
│  Visualisation (3 panels):                  │
│    3D perspective view                      │
│    Top-down 2D map                          │
│    DTOF depth image heatmap                 │
└─────────────────────────────────────────────┘
```

## Requirements

- Python 3.9+
- numpy
- matplotlib
- scipy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Default settings (16×12 sensor, 90°×60° FOV)
python main.py

# High-resolution sensor with wider FOV
python main.py --sensor-res 32x24 --sensor-fov 120x80

# Different world seed, slower speed
python main.py --seed 7 --speed 1.5

# Headless (no visualisation, for benchmarking)
python main.py --no-vis
```

### CLI Options

| Option | Default | Description |
|---|---|---|
| `--sensor-res WxH` | `16x12` | DTOF sensor resolution in pixels |
| `--sensor-fov HxV` | `90x60` | Sensor field of view in degrees |
| `--sensor-range M` | `15.0` | Sensor maximum range in metres |
| `--speed M/S` | `2.5` | Drone cruise speed in m/s |
| `--seed N` | `42` | Random seed for world generation |
| `--no-vis` | off | Disable live visualisation |

## Project Structure

```
pointcloud-navigator-sim/
├── main.py                    # Entry point and simulation loop
├── config.py                  # All configuration dataclasses
├── requirements.txt
│
├── world/
│   ├── environment.py         # Woodland generation + ray casting
│   └── path_generator.py      # GPS waypoint path generation
│
├── sensors/
│   ├── dtof_sensor.py         # DTOF matrix sensor simulation
│   ├── gps_sensor.py          # GPS with positional noise
│   └── compass_sensor.py      # Compass with heading noise
│
├── navigation/
│   └── navigator.py           # Potential-field navigation algorithm
│
├── drone/
│   └── drone.py               # Drone physics and state
│
└── visualization/
    └── visualizer.py          # 3-panel matplotlib visualisation
```

## Components

### World / Environment

The woodland is procedurally generated from a seed and contains:

| Object | Shape | Typical size |
|---|---|---|
| Trees | Cylinder trunk + sphere canopy | Height 8–15 m, canopy radius 1.5–3.5 m |
| Bushes | Sphere | Radius 0.4–1.6 m |
| Fallen logs / rocks | Axis-aligned box | 0.6–4 m long |

Ray–geometry intersection is vectorised with NumPy for performance. Spheres use closed-form discriminant tests across all rays simultaneously; boxes use the slab method.

### DTOF Sensor

The DTOF sensor is mounted on the front of the drone and casts a grid of rays across its field of view.

- **Resolution**: configurable — e.g. `8x6`, `16x12`, `32x24`
- **FOV**: configurable horizontal and vertical angles
- **Output**: `(res_y, res_x)` depth image + `(M, 3)` world-frame point cloud
- **Noise**: Gaussian range noise (σ = 0.03 m by default)

Ray directions are computed in the drone body frame and rotated to the world frame using the drone's current heading and pitch.

### Navigation Algorithm

The navigator uses a **potential field** approach:

1. **Attractive force** — pulls the drone toward the current GPS waypoint
2. **Repulsive forces** — pushes the drone away from point cloud hits within the influence radius
3. **Altitude control** — proportional controller to maintain cruise altitude; raises target altitude when obstacles are concentrated below
4. **Emergency brake** — reduces speed when an obstacle is within 1.2 m
5. **Anti-stuck** — if the drone barely moves for > 4 s, applies a random directional perturbation to escape local minima

### Sensors

| Sensor | Noise model |
|---|---|
| GPS | Gaussian horizontal (σ = 0.5 m) and vertical (σ = 0.8 m) |
| Compass | Gaussian heading noise (σ = 0.02 rad ≈ 1°) |
| DTOF | Gaussian range noise (σ = 0.03 m) |

### Visualisation

Three live panels update during the simulation:

- **3D perspective** — drone (orange triangle), planned path (blue dashed), flown trajectory (yellow), point cloud hits (red dots), trees, bushes, and obstacles
- **Top-down 2D** — overhead map with tree canopy circles, obstacle footprints, path, and trajectory
- **DTOF depth image** — plasma heatmap of the current sensor frame (dark = near, bright = far)

## Configuration

All parameters are dataclasses in [config.py](config.py):

```python
SensorConfig(
    resolution_x=16,       # pixels horizontal
    resolution_y=12,       # pixels vertical
    fov_horizontal=90.0,   # degrees
    fov_vertical=60.0,     # degrees
    max_range=15.0,        # metres
    noise_std=0.03,        # metres
)

DroneConfig(
    cruise_speed=2.5,      # m/s
    cruise_altitude=4.0,   # metres
    max_speed=5.0,
)

WorldConfig(
    size_x=120.0,          # metres
    size_y=120.0,
    num_trees=90,
    num_bushes=50,
    num_obstacles=12,
    seed=42,
)
```

Edit `config.py` directly for persistent changes, or use CLI flags for one-off runs.

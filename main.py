"""
Drone Woodland Navigator Simulator
===================================
Usage:
    python main.py [--sensor-res WxH] [--sensor-fov H[xV]] [--seed N] [--no-vis]

Examples:
    python main.py
    python main.py --sensor-res 32x24 --sensor-fov 90x60 --seed 7
"""

import argparse
import sys
import numpy as np

from config import SimConfig, SensorConfig, WorldConfig
from world.environment import Environment
from world.path_generator import generate_path
from sensors.dtof_sensor import DTOFSensor
from sensors.gps_sensor import GPSSensor
from sensors.compass_sensor import CompassSensor
from navigation.navigator import Navigator
from drone.drone import DroneState


def parse_args():
    p = argparse.ArgumentParser(description='Drone Woodland Navigator Simulator')
    p.add_argument('--sensor-res', default='16x12',
                   help='Sensor resolution WxH pixels (default: 16x12)')
    p.add_argument('--sensor-fov', default='90x60',
                   help='Sensor FOV HxV degrees (default: 90x60)')
    p.add_argument('--sensor-range', type=float, default=15.0,
                   help='Sensor max range in metres (default: 15)')
    p.add_argument('--seed', type=int, default=42,
                   help='Random seed for world generation')
    p.add_argument('--no-vis', action='store_true',
                   help='Disable visualisation (benchmark mode)')
    p.add_argument('--speed', type=float, default=2.5,
                   help='Drone cruise speed m/s (default: 2.5)')
    return p.parse_args()


def main():
    args = parse_args()

    # ---- Build config ------------------------------------------------
    res_w, res_h = [int(x) for x in args.sensor_res.lower().split('x')]
    fov_parts = args.sensor_fov.lower().split('x')
    fov_h = float(fov_parts[0])
    fov_v = float(fov_parts[1]) if len(fov_parts) > 1 else fov_h * 0.67

    cfg = SimConfig()
    cfg.sensor.resolution_x = res_w
    cfg.sensor.resolution_y = res_h
    cfg.sensor.fov_horizontal = fov_h
    cfg.sensor.fov_vertical = fov_v
    cfg.sensor.max_range = args.sensor_range
    cfg.world.seed = args.seed
    cfg.drone.cruise_speed = args.speed

    print(f'\n=== Drone Woodland Navigator Simulator ===')
    print(f'  World seed  : {cfg.world.seed}')
    print(f'  Sensor res  : {res_w}x{res_h} pixels')
    print(f'  Sensor FOV  : {fov_h}° x {fov_v}°')
    print(f'  Sensor range: {cfg.sensor.max_range} m')
    print(f'  Cruise speed: {cfg.drone.cruise_speed} m/s')
    print(f'  Visualise   : {not args.no_vis}')
    print()

    # ---- Build world -------------------------------------------------
    print('Generating environment...')
    env = Environment(cfg.world)
    waypoints = generate_path(cfg.world, num_waypoints=14)

    print(f'  Trees: {len(env.trees)}, Bushes: {len(env.bushes)}, '
          f'Obstacles: {len(env.obstacles)}')
    print(f'  Waypoints: {len(waypoints)}')
    print(f'  Path: ({waypoints[0,0]:.1f},{waypoints[0,1]:.1f}) -> '
          f'({waypoints[-1,0]:.1f},{waypoints[-1,1]:.1f})')

    # ---- Sensors & subsystems ----------------------------------------
    sensor = DTOFSensor(cfg.sensor)
    gps = GPSSensor()
    compass = CompassSensor()

    start_heading = np.arctan2(
        waypoints[1, 1] - waypoints[0, 1],
        waypoints[1, 0] - waypoints[0, 0],
    )
    start_pos = waypoints[0].copy()
    start_pos[2] = cfg.drone.cruise_altitude
    start_pos = env.find_safe_start(start_pos, radius=0.5)
    drone = DroneState(start_pos, start_heading, cfg.drone)

    navigator = Navigator(waypoints, cfg.navigation, cfg.drone)

    # ---- Visualisation -----------------------------------------------
    vis = None
    if not args.no_vis:
        try:
            from visualization.visualizer import Visualizer
            vis = Visualizer(env, (cfg.world.size_x, cfg.world.size_y), cfg.sensor)
            print('Visualiser ready.')
        except Exception as e:
            print(f'Warning: visualiser failed to initialise ({e}). Running headless.')
            vis = None

    # ---- Simulation loop ---------------------------------------------
    print('\nStarting simulation...')
    sim_time = 0.0
    step = 0
    dt = cfg.dt
    depth_image = np.full((cfg.sensor.resolution_y, cfg.sensor.resolution_x),
                           cfg.sensor.max_range)
    point_cloud = np.zeros((0, 3))

    while sim_time < cfg.max_duration and not drone.crashed and not navigator.finished:
        # Sense
        gps_pos = gps.read(drone.position)
        heading = compass.read(drone.heading)
        depth_image, point_cloud = sensor.sense(
            drone.position, drone.heading, env, drone.pitch
        )

        # Navigate
        desired_vel = navigator.compute_velocity(gps_pos, heading, point_cloud, dt)

        # Move
        drone.update(desired_vel, dt, env)

        # Status print every 5 seconds
        if step % int(5.0 / dt) == 0:
            wp = navigator.current_wp_idx
            pos = drone.position
            print(f'  t={sim_time:6.1f}s  pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})  '
                  f'wp={wp}/{len(waypoints)-1}  hits={point_cloud.shape[0]}')

        # Visualise
        if vis is not None and step % cfg.vis_update_every == 0:
            vis.update(
                drone.position, drone.trajectory, point_cloud, depth_image,
                waypoints, navigator.current_wp_idx, sim_time,
                heading=drone.heading, crashed=drone.crashed,
            )
            vis.show()

        sim_time += dt
        step += 1

    # ---- Final report ------------------------------------------------
    print('\n=== Simulation complete ===')
    if drone.crashed:
        print('  Result : CRASHED')
    elif navigator.finished:
        print('  Result : COMPLETED PATH')
    else:
        print('  Result : TIMEOUT')

    traj = np.array(drone.trajectory)
    total_dist = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
    print(f'  Time   : {sim_time:.1f}s')
    print(f'  Steps  : {step}')
    print(f'  Distance flown: {total_dist:.1f} m')
    print(f'  Final WP: {navigator.current_wp_idx}/{len(waypoints)-1}')

    if vis is not None:
        print('\nClose the plot window to exit.')
        vis.close()


if __name__ == '__main__':
    main()

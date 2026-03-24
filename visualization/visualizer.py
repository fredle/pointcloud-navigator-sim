import numpy as np
import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Optional
from world.environment import Environment
from config import SensorConfig


class Visualizer:
    def __init__(self, environment: Environment, world_size: tuple,
                 sensor_config: Optional[SensorConfig] = None):
        self.env = environment
        self.wx, self.wy = world_size
        self._sensor_cfg = sensor_config or SensorConfig()

        self._setup_figure()
        self._draw_static_environment()
        self._init_dynamic_artists()

    # ------------------------------------------------------------------
    def _setup_figure(self):
        plt.ion()
        self.fig = plt.figure(figsize=(16, 9), facecolor='#1a1a2e')
        self.fig.suptitle('Drone Woodland Navigator Simulator', color='white', fontsize=14)

        gs = self.fig.add_gridspec(2, 2, width_ratios=[2, 1], hspace=0.35, wspace=0.25)

        self.ax3d: Axes3D = self.fig.add_subplot(gs[:, 0], projection='3d')
        self.ax2d = self.fig.add_subplot(gs[0, 1])
        self.ax_depth = self.fig.add_subplot(gs[1, 1])

        for ax in [self.ax2d, self.ax_depth]:
            ax.set_facecolor('#0d0d1a')
            ax.tick_params(colors='#aaaaaa', labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor('#444466')

        self.ax3d.set_facecolor('#0d0d1a')
        self.ax3d.tick_params(colors='#aaaaaa', labelsize=7)
        self.ax3d.set_xlabel('X (m)', color='#aaaaaa', fontsize=8)
        self.ax3d.set_ylabel('Y (m)', color='#aaaaaa', fontsize=8)
        self.ax3d.set_zlabel('Z (m)', color='#aaaaaa', fontsize=8)
        self.ax3d.set_xlim(0, self.wx)
        self.ax3d.set_ylim(0, self.wy)
        self.ax3d.set_zlim(0, 18)
        self.ax3d.set_title('3D View', color='white', fontsize=9)
        self.ax3d.view_init(elev=25, azim=-60)

        self.ax2d.set_xlim(0, self.wx)
        self.ax2d.set_ylim(0, self.wy)
        self.ax2d.set_aspect('equal')
        self.ax2d.set_title('Top-down View', color='white', fontsize=9)
        self.ax2d.set_xlabel('X (m)', color='#aaaaaa', fontsize=7)
        self.ax2d.set_ylabel('Y (m)', color='#aaaaaa', fontsize=7)

        self.ax_depth.set_title('DTOF Depth Image', color='white', fontsize=9)
        self.ax_depth.set_xlabel('Pixel X', color='#aaaaaa', fontsize=7)
        self.ax_depth.set_ylabel('Pixel Y', color='#aaaaaa', fontsize=7)
        self.ax_depth.tick_params(colors='#aaaaaa', labelsize=7)

        blank = np.full(
            (self._sensor_cfg.resolution_y, self._sensor_cfg.resolution_x),
            self._sensor_cfg.max_range,
        )
        self._depth_im = self.ax_depth.imshow(
            blank, cmap='plasma', origin='lower',
            aspect='auto', vmin=0, vmax=self._sensor_cfg.max_range,
        )
        self._colorbar = self.fig.colorbar(
            self._depth_im, ax=self.ax_depth, fraction=0.046, pad=0.04,
        )
        self._colorbar.set_label('Distance (m)', color='#aaaaaa', fontsize=7)
        self._colorbar.ax.yaxis.set_tick_params(color='#aaaaaa', labelsize=7)
        plt.setp(self._colorbar.ax.yaxis.get_ticklabels(), color='#aaaaaa')

    # ------------------------------------------------------------------
    def _draw_static_environment(self):
        """Draw trees, bushes, and obstacles once."""
        env = self.env

        for tree in env.trees:
            self.ax3d.plot(
                [tree.x, tree.x], [tree.y, tree.y], [0, tree.trunk_height],
                color='#6b4226', linewidth=max(1, tree.trunk_radius * 6), alpha=0.8,
            )
            cz = tree.trunk_height + tree.canopy_radius * 0.7
            u = np.linspace(0, np.pi, 8)
            v = np.linspace(0, 2 * np.pi, 12)
            xs = tree.x + tree.canopy_radius * np.outer(np.sin(u), np.cos(v))
            ys = tree.y + tree.canopy_radius * np.outer(np.sin(u), np.sin(v))
            zs = cz + tree.canopy_radius * np.outer(np.cos(u), np.ones_like(v))
            self.ax3d.plot_surface(xs, ys, zs, color='#2d5a1b', alpha=0.25, linewidth=0)

        for bush in env.bushes:
            self.ax3d.scatter(bush.x, bush.y, bush.z_center,
                              s=bush.radius * 60, c='#1a3d0a', marker='o', alpha=0.5)

        for obs in env.obstacles:
            mn = obs.center - obs.half_extents
            mx = obs.center + obs.half_extents
            vertices = np.array([
                [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]],
                [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
                [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]],
                [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
            ])
            faces = [[vertices[j] for j in [0, 1, 2, 3]],
                     [vertices[j] for j in [4, 5, 6, 7]],
                     [vertices[j] for j in [0, 1, 5, 4]],
                     [vertices[j] for j in [2, 3, 7, 6]],
                     [vertices[j] for j in [1, 2, 6, 5]],
                     [vertices[j] for j in [0, 3, 7, 4]]]
            poly = Poly3DCollection(faces, alpha=0.4, facecolor='#8b6914', edgecolor='#6b5010')
            self.ax3d.add_collection3d(poly)

        for tree in env.trees:
            self.ax2d.add_patch(plt.Circle((tree.x, tree.y), tree.canopy_radius,
                                            color='#2d5a1b', alpha=0.5))
            self.ax2d.add_patch(plt.Circle((tree.x, tree.y), tree.trunk_radius,
                                            color='#6b4226', alpha=0.8))

        for bush in env.bushes:
            self.ax2d.add_patch(plt.Circle((bush.x, bush.y), bush.radius,
                                            color='#1a3d0a', alpha=0.5))

        for obs in env.obstacles:
            mn = obs.center - obs.half_extents
            mx = obs.center + obs.half_extents
            self.ax2d.add_patch(mpatches.Rectangle(
                (mn[0], mn[1]), mx[0] - mn[0], mx[1] - mn[1],
                color='#8b6914', alpha=0.6,
            ))

        self.ax3d.plot([0, self.wx, self.wx, 0, 0],
                       [0, 0, self.wy, self.wy, 0],
                       [0, 0, 0, 0, 0], color='#333355', linewidth=0.5)

    # ------------------------------------------------------------------
    def _init_dynamic_artists(self):
        """
        Create every dynamic artist once with empty / placeholder data.
        update() will mutate these in-place — no remove() or re-add().
        """
        # 3D trajectory line
        self._traj_3d, = self.ax3d.plot(
            [], [], [], color='#ffdd00', linewidth=1.0, alpha=0.7,
        )

        # 3D drone marker (single scatter point)
        self._drone_3d = self.ax3d.scatter(
            [0], [0], [0], s=80, c='#ff9900', marker='^', zorder=5,
        )

        # 3D remaining-waypoints line
        self._wp_line_3d, = self.ax3d.plot(
            [], [], [], color='#4499ff', linewidth=1.2, linestyle='--', alpha=0.6,
        )

        # 3D point cloud (empty to start)
        self._pc_3d = self.ax3d.scatter(
            [], [], [], s=4, c='#ff4444', alpha=0.5, zorder=4,
        )

        # 2D trajectory line
        self._traj_2d, = self.ax2d.plot(
            [], [], color='#ffdd00', linewidth=1.0, alpha=0.8,
        )

        # 2D remaining-waypoints line
        self._wp_line_2d, = self.ax2d.plot(
            [], [], color='#4499ff', linewidth=1.0, linestyle='--', alpha=0.6,
        )

        # 2D drone – oriented triangle polygon
        self._drone_2d = mpatches.Polygon(
            np.zeros((3, 2)), closed=True,
            facecolor='#ff9900', edgecolor='white', linewidth=0.8, zorder=5,
        )
        self.ax2d.add_patch(self._drone_2d)

        # Status text overlay on 3D view
        self._status_text = self.ax3d.text2D(
            0.02, 0.97, '', transform=self.ax3d.transAxes,
            color='white', fontsize=8, va='top',
        )

    # ------------------------------------------------------------------
    def update(self, drone_pos: np.ndarray, trajectory: list,
               point_cloud: np.ndarray, depth_image: np.ndarray,
               waypoints: np.ndarray, current_wp_idx: int,
               sim_time: float, heading: float = 0.0, crashed: bool = False):
        """Update all dynamic artists in-place — no artists are created or removed."""

        traj = np.array(trajectory)
        wp_rem = waypoints[current_wp_idx:]
        colour = '#ff4444' if crashed else '#ff9900'

        # ---- 3D trajectory -------------------------------------------
        if traj.shape[0] > 1:
            self._traj_3d.set_data(traj[:, 0], traj[:, 1])
            self._traj_3d.set_3d_properties(traj[:, 2])

        # ---- 3D drone ------------------------------------------------
        self._drone_3d._offsets3d = (
            [drone_pos[0]], [drone_pos[1]], [drone_pos[2]],
        )
        self._drone_3d.set_facecolors([colour])

        # ---- 3D remaining waypoints ----------------------------------
        if wp_rem.shape[0] > 1:
            self._wp_line_3d.set_data(wp_rem[:, 0], wp_rem[:, 1])
            self._wp_line_3d.set_3d_properties(wp_rem[:, 2])
        else:
            self._wp_line_3d.set_data([], [])
            self._wp_line_3d.set_3d_properties([])

        # ---- 3D point cloud ------------------------------------------
        if point_cloud.shape[0] > 0:
            self._pc_3d._offsets3d = (
                point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2],
            )
        else:
            self._pc_3d._offsets3d = (
                np.array([]), np.array([]), np.array([]),
            )

        # ---- 2D trajectory -------------------------------------------
        if traj.shape[0] > 1:
            self._traj_2d.set_data(traj[:, 0], traj[:, 1])

        # ---- 2D remaining waypoints ----------------------------------
        if wp_rem.shape[0] > 1:
            self._wp_line_2d.set_data(wp_rem[:, 0], wp_rem[:, 1])
        else:
            self._wp_line_2d.set_data([], [])

        # ---- 2D drone (oriented triangle) ----------------------------
        size = 2.5
        local_pts = np.array([[0.0, 1.0], [-0.55, -0.55], [0.55, -0.55]]) * size
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rot = np.array([[sin_h, cos_h], [-cos_h, sin_h]])
        world_pts = (rot @ local_pts.T).T + drone_pos[:2]
        self._drone_2d.set_xy(world_pts)
        self._drone_2d.set_facecolor(colour)

        # ---- DTOF depth image ----------------------------------------
        self._depth_im.set_data(depth_image)

        # ---- Status text ---------------------------------------------
        status = f't={sim_time:.1f}s  WP {current_wp_idx}/{len(waypoints) - 1}'
        if crashed:
            status += '  CRASHED'
        self._status_text.set_text(status)

    # ------------------------------------------------------------------
    def show(self):
        try:
            plt.pause(0.001)
        except Exception:
            pass

    def close(self):
        plt.ioff()
        plt.show()

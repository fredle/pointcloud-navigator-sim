import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from config import WorldConfig


# ---------------------------------------------------------------------------
# Geometric primitives
# ---------------------------------------------------------------------------

class Sphere:
    def __init__(self, center: np.ndarray, radius: float):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        oc = origin - self.center
        b = 2.0 * np.dot(direction, oc)
        c = np.dot(oc, oc) - self.radius ** 2
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        sq = np.sqrt(disc)
        t = (-b - sq) * 0.5
        if t > 1e-4:
            return t
        t = (-b + sq) * 0.5
        return t if t > 1e-4 else None


class Cylinder:
    """Vertical (Z-axis aligned) finite cylinder."""

    def __init__(self, cx: float, cy: float, radius: float, z_min: float, z_max: float):
        self.cx = float(cx)
        self.cy = float(cy)
        self.radius = float(radius)
        self.z_min = float(z_min)
        self.z_max = float(z_max)

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        acx, acy = ox - self.cx, oy - self.cy
        a = dx * dx + dy * dy
        if a < 1e-12:
            return None
        b = 2.0 * (acx * dx + acy * dy)
        c = acx * acx + acy * acy - self.radius ** 2
        disc = b * b - 4.0 * a * c
        hits = []
        if disc >= 0:
            sq = np.sqrt(disc)
            for sign in (-1.0, 1.0):
                t = (-b + sign * sq) / (2.0 * a)
                if t > 1e-4:
                    z_hit = oz + t * dz
                    if self.z_min <= z_hit <= self.z_max:
                        hits.append(t)
        for z_cap in (self.z_min, self.z_max):
            if abs(dz) > 1e-12:
                t = (z_cap - oz) / dz
                if t > 1e-4:
                    xi = ox + t * dx - self.cx
                    yi = oy + t * dy - self.cy
                    if xi * xi + yi * yi <= self.radius ** 2:
                        hits.append(t)
        return min(hits) if hits else None


class AABB:
    """Axis-aligned bounding box."""

    def __init__(self, mn: np.ndarray, mx: np.ndarray):
        self.mn = np.asarray(mn, dtype=float)
        self.mx = np.asarray(mx, dtype=float)

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        inv = np.where(np.abs(direction) > 1e-12,
                       1.0 / direction,
                       np.sign(direction + 1e-30) * 1e18)
        t1 = (self.mn - origin) * inv
        t2 = (self.mx - origin) * inv
        t_min = float(np.max(np.minimum(t1, t2)))
        t_max = float(np.min(np.maximum(t1, t2)))
        if t_max < t_min or t_max < 1e-4:
            return None
        return t_min if t_min > 1e-4 else t_max


# ---------------------------------------------------------------------------
# World objects
# ---------------------------------------------------------------------------

@dataclass
class Tree:
    x: float
    y: float
    trunk_radius: float
    canopy_radius: float
    trunk_height: float
    total_height: float

    def get_shapes(self) -> List:
        canopy_z = self.trunk_height + self.canopy_radius * 0.7
        return [
            Cylinder(self.x, self.y, self.trunk_radius, 0.0, self.trunk_height),
            Sphere(np.array([self.x, self.y, canopy_z]), self.canopy_radius),
        ]


@dataclass
class Bush:
    x: float
    y: float
    radius: float

    @property
    def z_center(self) -> float:
        return self.radius * 0.6

    def get_shapes(self) -> List:
        return [Sphere(np.array([self.x, self.y, self.z_center]), self.radius)]


@dataclass
class LogObstacle:
    center: np.ndarray
    half_extents: np.ndarray

    def get_shapes(self) -> List:
        return [AABB(self.center - self.half_extents, self.center + self.half_extents)]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class Environment:
    def __init__(self, config: WorldConfig):
        self.config = config
        self.trees: List[Tree] = []
        self.bushes: List[Bush] = []
        self.obstacles: List[LogObstacle] = []
        self._generate()
        self._build_cache()

    # ------------------------------------------------------------------
    def _generate(self):
        rng = np.random.RandomState(self.config.seed)
        sx, sy = self.config.size_x, self.config.size_y

        for _ in range(self.config.num_trees):
            x = rng.uniform(8, sx - 8)
            y = rng.uniform(8, sy - 8)
            trunk_r = rng.uniform(0.2, 0.45)   # wider so sensor detects at low res
            canopy_r = rng.uniform(1.5, 3.5)
            # Trunk tall enough for drone to fly underneath the canopy (~5 m cruise)
            trunk_h = rng.uniform(6.5, 12.0)
            total_h = trunk_h + canopy_r * rng.uniform(1.2, 1.8)
            self.trees.append(Tree(x, y, trunk_r, canopy_r, trunk_h, total_h))

        for _ in range(self.config.num_bushes):
            x = rng.uniform(5, sx - 5)
            y = rng.uniform(5, sy - 5)
            r = rng.uniform(0.4, 1.6)
            self.bushes.append(Bush(x, y, r))

        for _ in range(self.config.num_obstacles):
            x = rng.uniform(10, sx - 10)
            y = rng.uniform(10, sy - 10)
            z = rng.uniform(0.2, 0.8)
            hx = rng.uniform(0.3, 2.0)
            hy = rng.uniform(0.2, 0.6)
            hz = rng.uniform(0.2, 0.5)
            self.obstacles.append(
                LogObstacle(np.array([x, y, z]), np.array([hx, hy, hz]))
            )

    # ------------------------------------------------------------------
    def _build_cache(self):
        """
        Build separate numpy arrays for spheres, cylinders, and boxes used
        for vectorised batch ray casting and exact collision checks.
        """
        sphere_c, sphere_r = [], []
        cyl_cx, cyl_cy, cyl_r, cyl_zmin, cyl_zmax = [], [], [], [], []
        box_mn, box_mx = [], []

        for obj in (*self.trees, *self.bushes):
            for shape in obj.get_shapes():
                if isinstance(shape, Sphere):
                    sphere_c.append(shape.center)
                    sphere_r.append(shape.radius)
                elif isinstance(shape, Cylinder):
                    cyl_cx.append(shape.cx)
                    cyl_cy.append(shape.cy)
                    cyl_r.append(shape.radius)
                    cyl_zmin.append(shape.z_min)
                    cyl_zmax.append(shape.z_max)

        for obj in self.obstacles:
            for shape in obj.get_shapes():
                if isinstance(shape, AABB):
                    box_mn.append(shape.mn)
                    box_mx.append(shape.mx)

        self._sph_c = np.array(sphere_c, dtype=float) if sphere_c else np.zeros((0, 3))
        self._sph_r = np.array(sphere_r, dtype=float) if sphere_r else np.zeros(0)
        # Each row: [cx, cy, r, z_min, z_max]
        if cyl_cx:
            self._cyl = np.column_stack([cyl_cx, cyl_cy, cyl_r, cyl_zmin, cyl_zmax]).astype(float)
        else:
            self._cyl = np.zeros((0, 5))
        self._box_mn = np.array(box_mn, dtype=float) if box_mn else np.zeros((0, 3))
        self._box_mx = np.array(box_mx, dtype=float) if box_mx else np.zeros((0, 3))

    # ------------------------------------------------------------------
    # Vectorised batch ray casting
    # ------------------------------------------------------------------

    def cast_rays_batch(self, origins: np.ndarray, directions: np.ndarray,
                        max_range: float) -> np.ndarray:
        """
        Vectorised batch ray cast.

        origins    : (N, 3)
        directions : (N, 3) unit vectors
        returns    : (N,) distances, capped at max_range
        """
        N = origins.shape[0]
        min_t = np.full(N, max_range)

        # ---- Spheres (fully vectorised) ------------------------------
        if self._sph_c.shape[0] > 0:
            oc = origins[:, np.newaxis, :] - self._sph_c[np.newaxis, :, :]  # (N, M, 3)
            b = 2.0 * np.einsum('nmi,ni->nm', oc, directions)               # (N, M)
            c = np.sum(oc ** 2, axis=2) - self._sph_r[np.newaxis, :] ** 2   # (N, M)
            disc = b * b - 4.0 * c
            valid = disc >= 0
            sq = np.sqrt(np.where(valid, disc, 0.0))
            t = (-b - sq) * 0.5
            t = np.where(valid & (t > 1e-3), t, np.inf)
            min_t = np.minimum(min_t, np.min(t, axis=1))

        # ---- Cylinders (vectorised per-N, loop over cylinders) -------
        if self._cyl.shape[0] > 0:
            ox = origins[:, 0]; oy = origins[:, 1]; oz = origins[:, 2]
            dx = directions[:, 0]; dy = directions[:, 1]; dz = directions[:, 2]

            for row in self._cyl:
                cx, cy, r, z0, z1 = row
                acx = ox - cx
                acy = oy - cy
                a_c = dx * dx + dy * dy
                b_c = 2.0 * (acx * dx + acy * dy)
                c_c = acx * acx + acy * acy - r * r
                disc = b_c * b_c - 4.0 * a_c * c_c
                valid_disc = (disc >= 0) & (a_c > 1e-12)
                sq = np.sqrt(np.where(valid_disc, disc, 0.0))
                for sign in (-1.0, 1.0):
                    t = np.where(valid_disc,
                                 (-b_c + sign * sq) / (2.0 * a_c), np.inf)
                    z_hit = oz + t * dz
                    t = np.where(valid_disc & (t > 1e-3) & (z_hit >= z0) & (z_hit <= z1),
                                 t, np.inf)
                    min_t = np.minimum(min_t, t)
                # End caps
                for z_cap in (z0, z1):
                    abs_dz = np.abs(dz)
                    t_cap = np.where(abs_dz > 1e-12,
                                     (z_cap - oz) / np.where(abs_dz > 1e-12, dz, 1.0),
                                     np.inf)
                    xi = ox + t_cap * dx - cx
                    yi = oy + t_cap * dy - cy
                    t_cap = np.where((t_cap > 1e-3) & (xi * xi + yi * yi <= r * r),
                                     t_cap, np.inf)
                    min_t = np.minimum(min_t, t_cap)

        # ---- Boxes ---------------------------------------------------
        if self._box_mn.shape[0] > 0:
            for i in range(self._box_mn.shape[0]):
                mn = self._box_mn[i]
                mx = self._box_mx[i]
                inv_d = np.where(np.abs(directions) > 1e-12,
                                 1.0 / directions,
                                 np.sign(directions + 1e-30) * 1e18)
                t1 = (mn - origins) * inv_d
                t2 = (mx - origins) * inv_d
                t_min_b = np.max(np.minimum(t1, t2), axis=1)
                t_max_b = np.min(np.maximum(t1, t2), axis=1)
                hit = (t_max_b >= t_min_b) & (t_max_b > 1e-3)
                t_hit = np.where(hit, np.where(t_min_b > 1e-3, t_min_b, t_max_b), np.inf)
                min_t = np.minimum(min_t, t_hit)

        return min_t

    # ------------------------------------------------------------------
    # Collision / safety
    # ------------------------------------------------------------------

    def check_collision(self, position: np.ndarray, radius: float = 0.3) -> bool:
        """Exact collision test using per-shape geometry (no approximations)."""
        p = np.asarray(position, dtype=float)

        # Spheres
        if self._sph_c.shape[0] > 0:
            dists = np.linalg.norm(self._sph_c - p, axis=1)
            if np.any(dists < self._sph_r + radius):
                return True

        # Cylinders – horizontal distance + z range
        if self._cyl.shape[0] > 0:
            cx = self._cyl[:, 0]; cy = self._cyl[:, 1]
            cr = self._cyl[:, 2]; z0 = self._cyl[:, 3]; z1 = self._cyl[:, 4]
            horiz = np.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2)
            inside = (horiz < cr + radius) & (p[2] >= z0 - radius) & (p[2] <= z1 + radius)
            if np.any(inside):
                return True

        # Boxes
        if self._box_mn.shape[0] > 0:
            inside = np.all(
                (p >= self._box_mn - radius) & (p <= self._box_mx + radius), axis=1
            )
            if np.any(inside):
                return True

        return False

    def is_position_safe(self, position: np.ndarray, radius: float = 0.5) -> bool:
        return not self.check_collision(position, radius)

    def find_safe_start(self, position: np.ndarray, radius: float = 0.5,
                        search_radius: float = 8.0, steps: int = 36) -> np.ndarray:
        """Spiral outward from *position* to find a nearby collision-free point."""
        if self.is_position_safe(position, radius):
            return position.copy()
        for r in np.linspace(1.0, search_radius, 12):
            for angle in np.linspace(0, 2 * np.pi, steps, endpoint=False):
                candidate = position.copy()
                candidate[0] += r * np.cos(angle)
                candidate[1] += r * np.sin(angle)
                if self.is_position_safe(candidate, radius):
                    return candidate
        return position.copy()

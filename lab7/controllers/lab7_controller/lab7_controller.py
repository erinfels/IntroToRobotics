"""CSCI 3302 Lab 7 - Stretch 3: explore, map, find, pick and place.

Mission
  1. Drive through the apartment (provided tour) and build a map with the 3-D lidar
     (16 layers x 360 deg), like your Lab 5 map. Anything the robot could hit (walls, chair
     legs, table tops, the bed) ends up in the map. EXTRA CREDIT: also build a 3-D map.
  2. Find the pose (x, y, yaw) of the red pick object in that map. For grading, the object is
     moved to a random spot with a random yaw, so do not hard-code its position.
  3. Plan a collision-free path to a grasp pose, line up the arm with the object and grasp it.
  4. Carry it to the goal stand and put it down on the green pad.

The controller maps during the apartment tour, verifies the map, fits the box from
lidar returns, then uses a checked base and arm approach to deliver the box.

Coordinate frames
  world : Webots ENU frame (x east, y north, z up). GPS gives the base origin, the IMU the yaw.
  base  : origin on the floor between the two drive wheels, x forward, y left, z up.
          The telescoping arm extends along -y (to the robot's RIGHT side).
"""
import math
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from controller import Robot, Display

# =====================================================================================
# PROVIDED: robot constants (measured from the Stretch 3 model)
# =====================================================================================
WHEEL_RADIUS = 0.0508          # [m]
WHEEL_BASE = 0.3407            # [m] distance between the wheels
MAX_WHEEL_SPEED = 6.0          # [rad/s]  -> 0.30 m/s
LIDAR_POS = (0.004, 0.0, 0.1924)   # lidar position in the base frame [m]
ROBOT_HEIGHT = 1.5             # [m] anything lower than this can hit the robot
# Robot outline in the base frame (base + stowed wrist/gripper): xmin xmax ymin ymax.
ROBOT_FOOTPRINT = (-0.276, 0.10, -0.22, 0.171)
# Lidar points inside this box hit the robot itself (mast, stowed gripper): ignore them.
SELF_BOX = (-0.31, 0.13, -0.26, 0.20)
# Grasp center (between the fingertips) in the base frame for lift = 0, arm = 0, wrist = 0.
# It moves straight up with the lift and straight along -y with the arm:
#   grasp = (GRASP_X, GRASP_Y0 - arm, GRASP_Z0 + lift)
GRASP_X, GRASP_Y0, GRASP_Z0 = -0.0213, -0.4148, 0.1145
LIFT_RANGE = (0.0, 1.1)
ARM_RANGE = (0.0, 0.52)

# =====================================================================================
# PROVIDED: task constants
# =====================================================================================
OBJECT_SIZE = (0.06, 0.14, 0.25)        # pick object: width, length, height [m] (it stands on the floor)
GOAL_PAD = (-9.55, -7.50, 0.444)        # center of the green pad on the goal stand (top z)
MAP_BOUNDS = (-12.8, 0.8, -13.6, 0.6)   # xmin xmax ymin ymax of the apartment [m]

# =====================================================================================
# Parameters: used by the provided code, except FLOOR_Z and R_TIGHT (handy for your own code)
# =====================================================================================
VOX = 0.05                     # voxel / grid cell size [m]
MAP_TOP = 1.6                  # the 3-D map covers z = 0 .. 1.6 m
FLOOR_Z = 0.06                 # [m] lidar points lower than this are floor
OBST_HITS = 3                  # voxels() draws voxels with at least this many hits (map3d.png)
R_LETHAL = 0.31                # [m] default robot radius for planning (plan())
R_TIGHT = 0.27                 # [m] smaller robot radius (tight spots)
R_SWING = 0.33                 # [m] rear corners sweep this radius when the base turns in place
V_MAX = 0.26                   # [m/s] top driving speed
LIFT_TRAVEL = 0.22             # lift height while driving (gripper stowed, see stow())
WRIST_STOW = math.pi - 0.3     # wrist yaw that tucks the gripper above the base
# Add your own parameters (thresholds, gains, speeds, ...) here.
# --- PART 1: mapping ---
OCC_HITS = 8                   # minimum total support for a column with scattered returns
COHERENT_HITS = 5              # fewer hits suffice when they repeatedly land at the same height
LONE_HITS = 10                 # ... and a lone cell (no obstacle next to it) needs this many
FREE_RANGE = 4.5               # [m] floor is marked free along downward rays only up to this range
SEEN_MAX = 60000               # saturation for the uint16 voxel counters
# --- PART 2: planning ---
R_COMFORT = 0.60               # [m] cells closer than this to an obstacle cost extra
W_NEAR = 6.0                   # extra cost factor right at r_lethal (falls to 0 at R_COMFORT)
R_ESCAPE = 0.70                # [m] if the robot starts inside the inflated zone, it may leave it within this radius
ESCAPE_COST = 4.0              # cost factor for escape cells
# --- PART 3: driving ---
LOOKAHEAD = 0.35               # [m] pure-pursuit lookahead distance
TURN_IN_PLACE = 0.65           # [rad] heading error above which the robot turns in place
W_MAX = 1.2                    # [rad/s] top turn rate
STOP_MARGIN = 0.05             # [m] stop before the footprint gets this close to an obstacle
SLOW_GAP = 0.35                # [m] start slowing down when the predicted gap is below this
TURN_MARGIN = 0.03             # [m] gap the footprint must keep when turning in place
OBST_RANGE = 2.0               # [m] lidar points farther than this are ignored for the live checks
GHOST_R = 0.70                 # [m] the lowest lidar rays graze the robot's own base edge and return
GHOST_Z = 0.17                 # [m]   fake points between the floor and the base top (0.16 m) close to the
                               #       robot: points lower than GHOST_Z within GHOST_R of the lidar are ignored
extra_self_boxes = []          # more base-frame boxes (xmin, xmax, ymin, ymax, zmin, zmax) to ignore,
                               # e.g. a held object while carrying it (PART 5)

viz = dict(path=None, targets=None, obj=None, phase='starting', last=-1.0)


def log(*a):
    """Print a message with the simulated time in front, e.g. log('found', x) -> "[  12.3s] found 1.5"."""
    print(f'[{robot.getTime():7.1f}s]', *a, flush=True)


def wrap(a):
    """Wrap an angle to [-pi, pi). Use it for heading errors: wrap(theta_goal - theta)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


# =====================================================================================
# PROVIDED: robot interface
# =====================================================================================
robot = Robot()
TIMESTEP = 32                  # controller step [ms] (world basicTimeStep is 16 ms)
LIDAR_PERIOD = 96              # lidar update [ms] (~10 Hz)


class Stretch:
    def __init__(self):
        """Find and enable all devices (wheels, lift, arm, wrist, gripper, sensors, lidar, map display).
        You never call this yourself: use the global object `stretch`."""
        g = robot.getDevice
        self.wheels = [g('joint_left_wheel'), g('joint_right_wheel')]
        for w in self.wheels:
            w.setPosition(float('inf'))
            w.setVelocity(0.0)
        self.lift_m = g('joint_lift')
        self.arm_m = [g(f'joint_arm_l{i}') for i in range(4)]
        self.yaw_m, self.pitch_m, self.roll_m = g('joint_wrist_yaw'), g('joint_wrist_pitch'), g('joint_wrist_roll')
        self.fingers = [g('joint_gripper_finger_left'), g('joint_gripper_finger_right')]
        self.sensors = {}
        for name in ['joint_lift', 'joint_arm_l0', 'joint_arm_l1', 'joint_arm_l2', 'joint_arm_l3',
                     'joint_wrist_yaw', 'joint_gripper_finger_left', 'joint_gripper_finger_right']:
            s = g(name + '_sensor')
            s.enable(TIMESTEP)
            self.sensors[name] = s
        self.gps = g('gps'); self.gps.enable(TIMESTEP)
        self.imu = g('imu'); self.imu.enable(TIMESTEP)
        self.lidar = g('lidar'); self.lidar.enable(LIDAR_PERIOD)
        self.display = g('map')
        # ray directions of the 3-D lidar: layer k (0 = top) and ray i in that layer
        n, nl = self.lidar.getHorizontalResolution(), self.lidar.getNumberOfLayers()
        vfov = self.lidar.getVerticalFov()
        az = math.pi - np.arange(n) * (2 * math.pi / n)                  # counter-clockwise
        el = vfov / 2 - np.arange(nl) * (vfov / (nl - 1))                  # elevation, top layer first
        self.ray_dir = np.stack([np.cos(el)[:, None] * np.cos(az)[None, :],
                                 np.cos(el)[:, None] * np.sin(az)[None, :],
                                 np.sin(el)[:, None] * np.ones(n)[None, :]], axis=-1).reshape(-1, 3)
        self._last_ranges = None

    # --- sensing ---
    def pose(self):
        """Robot pose for planning and driving.

        Returns (x, y, yaw): base origin in the world frame [m] and heading [rad, counter-clockwise
        from the world x axis]. This is ground truth (GPS + IMU), as in Lab 5."""
        x, y, _ = self.gps.getValues()
        return x, y, self.imu.getRollPitchYaw()[2]

    def pose3d(self):
        """Full 3-D pose of the base: (position, R) with position = array (3,) [m] and R = 3 x 3
        rotation matrix (base frame -> world frame).

        Use it (not pose()) to turn lidar points into world points: to_world(pts, stretch.pose3d()).
        The base pitches a little when it brakes; far lidar points are only right with roll and
        pitch included."""
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                                  math.cos(yaw), math.sin(yaw))
        R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]])
        return np.array(self.gps.getValues()), R

    def scan_points(self):
        """The newest 3-D lidar scan as an N x 3 array of points (x, y, z) in the BASE frame [m].

        Returns None if the lidar has no new scan this step (it scans about 10 times a second), so
        a scan is only used once, together with the pose of the same step. Rays without a return
        are dropped, and so are "mixed" rays on depth edges: a ray that grazes an edge returns a
        range halfway between the near object and the background, which would put a fake
        obstacle in free space. (Floor points are kept.) The robot's own body is still in the
        scan: drop points inside SELF_BOX yourself.

        You normally do not call this directly: sense() calls it every step and keeps the newest
        scan in the global `last_pts`."""
        r = np.array(self.lidar.getRangeImage(), dtype=float)
        if self._last_ranges is not None and np.array_equal(r, self._last_ranges):
            return None
        self._last_ranges = r
        img = r.reshape(self.lidar.getNumberOfLayers(), -1)
        gap = np.maximum(0.1, 0.05 * img)

        def between(a, b):
            with np.errstate(invalid='ignore'):          # inf - inf where rays have no return
                return (img > np.minimum(a, b) + gap) & (img < np.maximum(a, b) - gap)
        side = between(np.roll(img, 1, axis=1), np.roll(img, -1, axis=1))
        inf_row = np.full((1, img.shape[1]), np.inf)
        updown = between(np.vstack([inf_row, img[:-1]]), np.vstack([img[1:], inf_row]))
        pts = np.asarray(LIDAR_POS) + self.ray_dir * np.where(np.isfinite(r), r, 0.0)[:, None]
        on_floor = pts[:, 2] < 0.08
        ok = np.isfinite(r) & ~side.reshape(-1) & ~(updown.reshape(-1) & ~on_floor)
        return pts[ok]

    # --- base ---
    def drive(self, v, w):
        """Drive the base: v = forward speed [m/s], w = turn rate [rad/s, counter-clockwise].

        The wheel speeds are scaled down together if one would exceed MAX_WHEEL_SPEED (top speed
        ~0.30 m/s). The command stays active until you send another one: call stretch.stop()
        (= drive(0, 0)) to stop. Example: stretch.drive(0.2, 0.0) drives straight ahead."""
        wl = (v - w * WHEEL_BASE / 2) / WHEEL_RADIUS
        wr = (v + w * WHEEL_BASE / 2) / WHEEL_RADIUS
        k = max(1.0, abs(wl) / MAX_WHEEL_SPEED, abs(wr) / MAX_WHEEL_SPEED)
        self.wheels[0].setVelocity(wl / k)
        self.wheels[1].setVelocity(wr / k)

    def stop(self):
        """Stop the base (same as drive(0, 0))."""
        self.drive(0.0, 0.0)

    # --- arm ---
    def set_lift(self, z):
        """Move the lift (arm height) to z [m], clipped to LIFT_RANGE (0 .. 1.1 m). Returns at once;
        use move_arm(lift=z) to wait until it is there."""
        self.lift_m.setPosition(float(np.clip(z, *LIFT_RANGE)))

    def lift(self):
        """Current lift position [m]."""
        return self.sensors['joint_lift'].getValue()

    def set_arm(self, e):
        """Extend the telescoping arm to e [m] (0 .. 0.52 m), out to the robot's RIGHT side (-y).
        Returns at once; use move_arm(arm=e) to wait until it is there."""
        e = float(np.clip(e, *ARM_RANGE))
        for m in self.arm_m:
            m.setPosition(e / 4)

    def arm(self):
        """Current arm extension [m] (sum of the four telescope joints)."""
        return sum(self.sensors[f'joint_arm_l{i}'].getValue() for i in range(4))

    def set_wrist(self, yaw, pitch=0.0, roll=0.0):
        """Set the wrist angles [rad]. yaw = 0 points the gripper straight along the arm
        (down/out, ready to grasp); WRIST_STOW tucks it above the base for driving. Returns at once;
        use move_arm(yaw=...) to wait."""
        self.yaw_m.setPosition(yaw)
        self.pitch_m.setPosition(pitch)
        self.roll_m.setPosition(roll)

    def wrist_yaw(self):
        """Current wrist yaw [rad]."""
        return self.sensors['joint_wrist_yaw'].getValue()

    def set_gripper(self, a):
        """Set both finger angles [rad]: 0.45 = wide open (~18 cm), 0 = closed, -0.25 = squeeze.
        Prefer open_gripper() / close_gripper(), which also wait."""
        for f in self.fingers:
            f.setPosition(a)

    def fingers_pos(self):
        """Current (left, right) finger angles [rad]."""
        return (self.sensors['joint_gripper_finger_left'].getValue(),
                self.sensors['joint_gripper_finger_right'].getValue())


stretch = Stretch()


def to_world(pts, pose3d):
    """Turn base-frame points into world-frame points.

    pts    : N x 3 array of points in the base frame (e.g. a lidar scan)
    pose3d : (position, R) from stretch.pose3d() of the SAME step as the scan
    Returns an N x 3 array in the world frame. Example:
        w = to_world(pts, stretch.pose3d());  x, y, z = w[:, 0], w[:, 1], w[:, 2]"""
    t, R = pose3d
    return pts @ R.T + t


def ghost_points(pts, z):
    """True for base-frame points (N x 3) that are fake returns of rays grazing the robot's own base:
    low above the floor (z = height above the floor, N) and close to the lidar. A real obstacle that low
    was already mapped from farther away."""
    r = np.hypot(pts[:, 0] - LIDAR_POS[0], pts[:, 1] - LIDAR_POS[1])
    return (r < GHOST_R) & (z < GHOST_Z)


def in_self(pts):
    """True for base-frame points (N x 3) that hit the robot itself: inside SELF_BOX (any height)
    or inside one of the extra_self_boxes (e.g. a carried object)."""
    x, y = pts[:, 0], pts[:, 1]
    s = SELF_BOX
    m = (x > s[0]) & (x < s[1]) & (y > s[2]) & (y < s[3])
    for b in extra_self_boxes:
        z = pts[:, 2]
        m |= (x > b[0]) & (x < b[1]) & (y > b[2]) & (y < b[3]) & (z > b[4]) & (z < b[5])
    return m


def step():
    """Advance the simulation by one control step (TIMESTEP = 32 ms). Exits cleanly when Webots stops.
    In your own loops, call step() and then sense() every iteration."""
    if robot.step(TIMESTEP) == -1:
        raise SystemExit(0)


def wait(seconds, until=None):
    """Let the simulation run for `seconds` (the map display keeps updating).

    until : optional function with no arguments; stop early as soon as it returns True.
    Returns True if `until` became True, False if the time ran out.
    Example: wait(2.0, lambda: stretch.lift() > 0.3)"""
    t_end = robot.getTime() + seconds
    while robot.getTime() < t_end:
        step()
        viz_tick()
        if until is not None and until():
            return True
    return False


def open_gripper():
    """Open the gripper wide (~18 cm between the fingertips) and wait until it is open."""
    stretch.set_gripper(0.45)
    return wait(2.0, lambda: min(stretch.fingers_pos()) > 0.42)


def close_gripper():
    """Close the gripper and wait until the fingers stop.

    Returns True if something is held (the fingers stopped on an object), False if they closed
    on each other (missed). The fingers then hold slightly inside the contact angle so the object
    does not slip."""
    stretch.set_gripper(-0.25)
    last = stretch.fingers_pos()
    steady = 0
    for _ in range(int(3.0 / (TIMESTEP / 1000))):
        step()
        cur = stretch.fingers_pos()
        if max(abs(c - previous) for c, previous in zip(cur, last)) < 0.001:
            steady += 1
        else:
            steady = 0
        last = cur
        if steady >= 6:
            break
    held = steady >= 6 and min(last) > -0.18 and max(last) < 0.4
    if held:
        for f, angle in zip(stretch.fingers, last):
            f.setPosition(angle - 0.04)
        wait(0.35)
        held = min(stretch.fingers_pos()) > -0.18
    return held


def move_arm(lift=None, arm=None, yaw=None, timeout=8.0):
    """Move lift / arm / wrist yaw (any you give, others stay) and WAIT until they get there
    (or `timeout` seconds pass).

    lift [m] (0 .. 1.1), arm [m] (0 .. 0.52), yaw [rad]. Example:
        move_arm(lift=0.3, arm=0.2)   # both at once, returns when both are there"""
    if lift is not None:
        stretch.set_lift(lift)
    if arm is not None:
        stretch.set_arm(arm)
    if yaw is not None:
        stretch.set_wrist(yaw)

    def done():
        ok = True
        if lift is not None:
            ok &= abs(stretch.lift() - lift) < 0.005
        if arm is not None:
            ok &= abs(stretch.arm() - arm) < 0.005
        if yaw is not None:
            ok &= abs(stretch.wrist_yaw() - yaw) < 0.02
        return ok
    if wait(timeout, done):
        return True
    log('arm motion timed out; holding current pose')
    stretch.set_lift(stretch.lift())
    for i, motor in enumerate(stretch.arm_m):
        motor.setPosition(stretch.sensors[f'joint_arm_l{i}'].getValue())
    stretch.set_wrist(stretch.wrist_yaw())
    return False


# =====================================================================================
# PART 1: mapping with the lidar (2-D map; 3-D map = extra credit)
# =====================================================================================
class VoxelMap:
    """Lidar map on a VOX grid.
    Required (2-D):    self.col_hits  = lidar hits per cell (any height up to the robot's top),
                       self.free_count = how often each floor cell was seen empty.
    Extra credit (3-D): self.hits = lidar hits per voxel (row = y, column = x, layer = z).
                       If it is filled, you also get map3d.npy / map3d.png, obstacle heights on
                       the map display, and a faster box search (detect_object)."""

    def __init__(self, bounds):
        """Empty map over `bounds` = (xmin, xmax, ymin, ymax) [m] with VOX cells; nx, ny, nz cells.
        You use the global `vmap`."""
        self.x0, x1, self.y0, y1 = bounds
        self.nx = int(round((x1 - self.x0) / VOX))
        self.ny = int(round((y1 - self.y0) / VOX))
        self.nz = int(round(MAP_TOP / VOX))
        self.col_hits = np.zeros((self.ny, self.nx), np.int32)          # 2-D: hits per cell
        self.free_count = np.zeros((self.ny, self.nx), np.int32)        # 2-D: seen empty
        self.hits = np.zeros((self.ny, self.nx, self.nz), np.uint16)   # 3-D (extra credit)

    def cell(self, x, y):
        """World (x, y) [m] -> grid cell (row iy, column ix). Rows go with y, columns with x:
        array[iy, ix]. Check vmap.inside(iy, ix) before you index with it."""
        return math.floor((y - self.y0) / VOX), math.floor((x - self.x0) / VOX)

    def inside(self, iy, ix):
        """True if cell (iy, ix) is inside the map."""
        return 0 <= iy < self.ny and 0 <= ix < self.nx

    def center(self, iy, ix):
        """Grid cell (row iy, column ix) -> world (x, y) [m] of the cell center."""
        return self.x0 + (ix + 0.5) * VOX, self.y0 + (iy + 0.5) * VOX

    def _index(self, x, y):
        """Vectorized cell(): arrays x, y [m] -> arrays (iy, ix, ok), ok = inside the map.
        Use it to update many points at once: iy, ix, ok = self._index(x, y);
        np.add.at(self.col_hits, (iy[ok], ix[ok]), 1)"""
        ix = np.floor((x - self.x0) / VOX).astype(np.int64)
        iy = np.floor((y - self.y0) / VOX).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return iy, ix, ok

    def update(self, pose3d, pts):
        """Add one lidar scan to the map.
        pts = lidar points in the base frame (N x 3), pose3d = stretch.pose3d() of the same step.

        Every lidar hit is evidence for an obstacle. Update
        self.col_hits (hits per cell, for obstacles between the floor and the top of the robot)
        and self.free_count (how often each floor cell was seen empty).
        Watch out for points that hit the robot itself (SELF_BOX).
        EXTRA CREDIT: also count the hits per voxel in self.hits (3-D map).
        """
        self.mark_swept(pose3d)
        if pts is None or len(pts) == 0:
            return
        # Only count a scan if the robot moved (2 cm) or turned (2 deg) since the last counted one:
        # the same scan from the same spot again is no new evidence, but it would let one bad
        # return add up past the threshold while the robot stands still.
        t0, R0 = pose3d
        here = (t0[0], t0[1], math.atan2(R0[1, 0], R0[0, 0]))
        last = getattr(self, '_last_counted', None)
        if last is not None and math.hypot(here[0] - last[0], here[1] - last[1]) < 0.02 \
                and abs(wrap(here[2] - last[2])) < math.radians(2):
            return
        self._last_counted = here
        pts = pts[~in_self(pts)]                       # drop the robot's own body (mast, gripper)
        w = to_world(pts, pose3d)
        t = pose3d[0]
        lidar_w = to_world(np.asarray([LIDAR_POS]), pose3d)[0]
        z = w[:, 2] - t[2]                             # height above the floor the robot stands on
        keep = ~ghost_points(pts, z)                   # fake low points right around the robot
        pts, w, z = pts[keep], w[keep], z[keep]
        ncell = self.ny * self.nx

        # --- obstacle evidence: every hit between the floor and the top of the robot, at any height
        obst = (z > FLOOR_Z) & (z < ROBOT_HEIGHT)
        iy, ix, ok = self._index(w[obst, 0], w[obst, 1])
        flat = iy[ok] * self.nx + ix[ok]
        self.col_hits += np.bincount(flat, minlength=ncell).reshape(self.ny, self.nx).astype(np.int32)

        # EXTRA CREDIT: 3-D voxel map (saturating counts, so uint16 never wraps around)
        iz = np.floor(z[obst][ok] / VOX).astype(np.int64)
        okz = (iz >= 0) & (iz < self.nz)
        if okz.any():
            uv, cnt = np.unique(flat[okz] * self.nz + iz[okz], return_counts=True)
            h = self.hits.reshape(-1)                  # view into self.hits
            h[uv] = np.minimum(h[uv].astype(np.int64) + cnt, SEEN_MAX)

        # --- free space: a downward ray passed over every floor cell between the lidar and its end
        # point. Rays that end on the floor also make the end cell free; rays that end on an
        # obstacle stop one cell short of it.
        down = w[:, 2] < lidar_w[2] - 0.02
        if down.any():
            e = w[down, :2]
            on_floor = z[down] <= FLOOR_Z
            d = e - lidar_w[:2]
            L = np.hypot(d[:, 0], d[:, 1])
            lim = np.where(on_floor, L, L - VOX)
            lim = np.minimum(lim, FREE_RANGE)
            step_ = VOX / 2
            s = np.arange(0.0, FREE_RANGE + step_, step_)
            m = s[None, :] <= lim[:, None]
            u = d / np.maximum(L, 1e-9)[:, None]
            sx = (lidar_w[0] + u[:, 0:1] * s[None, :])[m]
            sy = (lidar_w[1] + u[:, 1:2] * s[None, :])[m]
            fy, fx, fok = self._index(sx, sy)
            seen = np.bincount(fy[fok] * self.nx + fx[fok], minlength=ncell).reshape(self.ny, self.nx)
            self.free_count += (seen > 0)              # once per scan, however many rays crossed it

    def mark_swept(self, pose3d, shrink=0.03):
        """Remember the cells under the robot's footprint (shrunk by `shrink` m). The robot's body has
        been there, so nothing below its top can be there: those cells are never obstacles."""
        if not hasattr(self, 'swept'):
            self.swept = np.zeros((self.ny, self.nx), bool)
        t, R = pose3d
        if not np.all(np.isfinite(t)):
            return
        iy, ix = self.cell(t[0], t[1])
        k = int(0.4 / VOX) + 1
        y0, x0 = max(0, iy - k), max(0, ix - k)
        y1, x1 = min(self.ny, iy + k + 1), min(self.nx, ix + k + 1)
        if y0 >= y1 or x0 >= x1:
            return
        cx = self.x0 + (np.arange(x0, x1) + 0.5) * VOX
        cy = self.y0 + (np.arange(y0, y1) + 0.5) * VOX
        dx, dy = cx[None, :] - t[0], cy[:, None] - t[1]
        bx = R[0, 0] * dx + R[1, 0] * dy                 # world -> base frame (planar part)
        by = R[0, 1] * dx + R[1, 1] * dy
        xmin, xmax, ymin, ymax = ROBOT_FOOTPRINT
        inside = (bx > xmin + shrink) & (bx < xmax - shrink) & (by > ymin + shrink) & (by < ymax - shrink)
        self.swept[y0:y1, x0:x1] |= inside

    def occupied(self):
        """2-D obstacle map (ny x nx, bool) from self.col_hits. Like the Lab 5 threshold:
        a few stray hits must not become obstacles."""
        occ = self.col_hits >= OCC_HITS
        weak = (self.col_hits >= COHERENT_HITS) & ~occ
        occ[weak] = (self.hits[weak] >= COHERENT_HITS).any(axis=1)
        # a lone cell (no obstacle cell next to it) needs more evidence: real thin things (chair legs)
        # are hit hundreds of times, a stray speck only a few times
        nb = ndimage.convolve(occ.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - occ
        occ &= ~((nb == 0) & (self.col_hits < LONE_HITS))
        if hasattr(self, 'swept'):
            occ &= ~self.swept                         # the robot drove there: not an obstacle
        return occ

    def top(self):
        """Height [m] of the highest 3-D map voxel (with >= 2 hits) in each cell (ny x nx), or None
        if there is no 3-D map (self.hits is empty; it is extra credit)."""
        if not self.hits.any():
            return None
        strong = self.hits >= 2
        return np.where(strong.any(axis=2), (self.nz - np.argmax(strong[:, :, ::-1], axis=2)) * VOX, 0.0)

    def free(self):
        """2-D free-space map (ny x nx, bool). Cells never seen are unknown, not free."""
        seen = self.free_count > 0
        if hasattr(self, 'swept'):
            seen |= self.swept                         # the robot's own footprint was there
        # far from the robot the rays fan out and leave 1-cell gaps between them: close those
        seen |= ndimage.binary_closing(seen, structure=np.ones((3, 3), bool))
        return seen & ~self.occupied()

    def voxels(self, min_hits=OBST_HITS):
        """Occupied voxels as an N x 3 array of (row, column, layer), only in occupied cells
        (used for map3d.png). Empty without a 3-D map."""
        return np.argwhere((self.hits >= min_hits) & self.occupied()[:, :, None])


vmap = VoxelMap(MAP_BOUNDS)
mapping = True                 # switched off while the arm is out (it would see itself)
last_pts = None                # newest lidar scan (base frame)
last_scan_pose = None          # sensor frame captured with last_pts


def viz_tick():
    """Redraw the map display about twice a second (called by sense() and wait())."""
    t = robot.getTime()
    if t - viz['last'] >= 0.5:
        viz['last'] = t
        draw_map()


def sense():
    """Read the lidar and update the map. Call it once every control step (after step()).

    If there is a new scan: keeps it in the global `last_pts` (base frame) and, unless mapping is
    switched off (global `mapping` = False, e.g. while the arm is out), adds it to the map with
    vmap.update(stretch.pose3d(), pts). Returns the new scan, or None."""
    global last_pts, last_scan_pose
    pts = stretch.scan_points()
    if pts is not None:
        last_pts, last_scan_pose = pts, stretch.pose3d()
        if mapping:
            vmap.update(last_scan_pose, pts)
    viz_tick()
    return pts


# =====================================================================================
# PART 2: planning map (inflation) + Dijkstra path planning
# =====================================================================================
class Planner:
    def __init__(self, vmap):
        """Planner on the grid of vmap. You use the global `planner`; see Planner.update and
        Planner.from_robot for what it must provide."""
        self.m = vmap
        self.ny, self.nx = vmap.ny, vmap.nx
        self.dist = None

    def update(self, r_lethal=R_LETHAL, blocked_cells=None):
        """Build the planning map from the current map (vmap.occupied() and vmap.free()).
        Sets
          self.passable  cells the robot's center may visit with obstacles r_lethal away
                         (ny x nx, bool). The provided code reads it (closest_reachable).
        The rest is yours to design. A planner usually also keeps, for example:
          self.occ, self.free  2-D occupied / free maps (ny x nx, bool)
          self.clear     distance [m] from every cell to the nearest obstacle or unknown cell
          self.cost      cost of every cell (higher close to obstacles)
        """
        self.r_lethal = r_lethal
        self.occ = self.m.occupied()
        self.free = self.m.free()
        if blocked_cells is not None:
            self.occ |= blocked_cells
            self.free &= ~blocked_cells
        unknown = ~self.free & ~self.occ
        # distance [m] of every cell to the nearest obstacle / unknown cell
        self.d_occ = ndimage.distance_transform_edt(~self.occ) * VOX
        self.d_unk = ndimage.distance_transform_edt(~unknown) * VOX
        self.clear = np.minimum(self.d_occ, self.d_unk)
        # the robot center may go where obstacles AND unknown space are r_lethal away. Distances come
        # in whole cells (0.30, 0.35 m, ...), so compare to the nearest cell (r_lethal - VOX/2): else
        # 0.31 m would really mean 0.35 m and ~0.75 m doors would close. follow() still checks the
        # real outline against the live lidar.
        self.passable = self.free & (self.clear >= r_lethal - VOX / 2)
        # extra cost near obstacles: W_NEAR at r_lethal, falling (quadratically) to 0 at R_COMFORT,
        # so paths keep to the middle of doorways and corridors
        k = np.clip((R_COMFORT - self.clear) / max(R_COMFORT - r_lethal, 1e-3), 0.0, 1.0)
        self.cost = 1.0 + W_NEAR * k ** 2

    def _graph(self, nodes, cost):
        """8-connected grid graph (sparse matrix) over the cells in `nodes`; edge weight =
        step length [m] x mean cell cost."""
        ny, nx = self.ny, self.nx
        idx = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, wts = [], [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):        # dy >= 0 always
            sa = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))      # cell a
            sb = (slice(dy, ny), slice(max(0, dx), nx - max(0, -dx)))          # neighbor b = a + (dy, dx)
            ia, ib, ca, cb = idx[sa], idx[sb], cost[sa], cost[sb]
            e = nodes[sa] & nodes[sb]
            if dx and dy:
                e &= nodes[sa[0], sb[1]] & nodes[sb[0], sa[1]]
            length = VOX * math.hypot(dy, dx)
            w = length * 0.5 * (ca[e] + cb[e])
            rows += [ia[e], ib[e]]
            cols += [ib[e], ia[e]]
            wts += [w, w]
        rows, cols, wts = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
        return csr_matrix((wts, (rows, cols)), shape=(ny * nx, ny * nx))

    def from_robot(self, x, y):
        """Shortest paths from the robot at world (x, y) to every cell (Dijkstra or A*).
        Sets self.dist (ny x nx path costs, np.inf = unreachable), keep whatever path_to()
        needs, and return self.dist.
        """
        iy, ix = self.m.cell(x, y)
        iy, ix = int(np.clip(iy, 0, self.ny - 1)), int(np.clip(ix, 0, self.nx - 1))
        self.start = (iy, ix)
        nodes = self.passable.copy()
        cost = self.cost.copy()
        if not nodes[iy, ix]:
            # The robot stands inside the inflated zone (start of the run, after docking or after
            # a stop next to an obstacle). Let it drive out: cells near the robot that keep at
            # least as much room to real obstacles as the robot has now are allowed, but cost more.
            yy, xx = np.ogrid[:self.ny, :self.nx]
            near = (yy - iy) ** 2 + (xx - ix) ** 2 <= (R_ESCAPE / VOX) ** 2
            room = min(R_TIGHT - 0.05, self.d_occ[iy, ix] - 0.5 * VOX)
            esc = near & ~self.occ & (self.d_occ >= room)
            cost[esc & ~nodes] *= ESCAPE_COST
            nodes |= esc
            nodes[iy, ix] = True
        G = self._graph(nodes, cost)
        s = iy * self.nx + ix
        dist, pred = dijkstra(G, directed=True, indices=s, return_predecessors=True)
        dist[~nodes.reshape(-1)] = np.inf
        dist[s] = 0.0
        self.dist = dist.reshape(self.ny, self.nx)
        self.pred = pred
        return self.dist

    def path_to(self, iy, ix):
        """Return a path from the robot to cell (row iy, column ix) as a list of world (x, y)
        points, or None if that cell cannot be reached."""
        if self.dist is None or not self.m.inside(iy, ix) or not np.isfinite(self.dist[iy, ix]):
            return None
        s = self.start[0] * self.nx + self.start[1]
        k = iy * self.nx + ix
        cells = [k]
        while k != s:
            k = self.pred[k]
            if k < 0:
                return None
            cells.append(k)
        cells.reverse()
        return [self.m.center(c // self.nx, c % self.nx) for c in cells]


planner = Planner(vmap)


def plan(r_lethal=R_LETHAL, blocked_cells=None):
    """Update the planning map from the current map and run your shortest-path search from the robot:
    planner.update(r_lethal) then planner.from_robot(x, y). After it, planner.passable and
    planner.dist (and whatever else your Planner.update sets) are up to date and
    planner.path_to(iy, ix) gives paths."""
    planner.update(r_lethal, blocked_cells)
    rx, ry, _ = stretch.pose()
    planner.from_robot(rx, ry)


# =====================================================================================
# PART 3: path following (pure pursuit) with 3-D lidar obstacle checks
# =====================================================================================
def obstacle_points(pts):
    """Return x, y (base frame) of the lidar points (N x 3, base frame) that the robot could
    hit while driving. Return two arrays (px, py)."""
    if pts is None or len(pts) == 0:
        return np.zeros(0), np.zeros(0)
    pts = pts[~in_self(pts)]
    # height above the floor with the base's roll and pitch taken out (row 2 of R = world z)
    pose3d = last_scan_pose if last_scan_pose is not None else stretch.pose3d()
    z = pts @ pose3d[1][2]
    r = np.hypot(pts[:, 0], pts[:, 1])
    m = (z > FLOOR_Z) & (z < ROBOT_HEIGHT) & (r < OBST_RANGE) & ~ghost_points(pts, z)
    return pts[m, 0], pts[m, 1]


def footprint_dist(px, py):
    """Return the distance of each point (base frame) to the robot's outline (ROBOT_FOOTPRINT);
    0 for points inside it. Return an array."""
    xmin, xmax, ymin, ymax = ROBOT_FOOTPRINT
    if carrying:
        xmax, ymax = 0.142, 0.211
    px, py = np.asarray(px, float), np.asarray(py, float)
    dx = np.maximum(np.maximum(xmin - px, px - xmax), 0.0)
    dy = np.maximum(np.maximum(ymin - py, py - ymax), 0.0)
    return np.hypot(dx, dy)


def to_base_xy(wx, wy, pose):
    """World (x, y) arrays -> base frame (x, y) arrays for the planar pose (x, y, yaw)."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    dx, dy = np.asarray(wx) - x, np.asarray(wy) - y
    return c * dx + s * dy, -s * dx + c * dy


class ObstacleTracker:
    """Keeps the obstacle points of the newest scan in the WORLD frame, so between scans (10 Hz)
    they can be moved into the current base frame every control step (31 Hz)."""

    def __init__(self):
        self.w = np.zeros((0, 2))
        self.update(last_pts)

    def update(self, pts):
        """Call with the return value of sense() every step (None = no new scan, keep the old one)."""
        if pts is None:
            return
        px, py = obstacle_points(pts)
        t, rotation = last_scan_pose
        self.w = np.column_stack([px, py]) @ rotation[:2, :2].T + t[:2]

    def base(self, pose, r=1.2):
        """Obstacle points within r [m] of the robot, in the current base frame: (px, py)."""
        px, py = to_base_xy(self.w[:, 0], self.w[:, 1], pose)
        m = np.hypot(px, py) < r
        return px[m], py[m]


def map_points(pose, r=0.8):
    """Occupied map cells within r [m] of the robot, in the base frame: (px, py). They cover the
    spots the lidar cannot see right now (e.g. behind the mast) when the robot turns."""
    x, y, _ = pose
    iy, ix = vmap.cell(x, y)
    k = int(r / VOX) + 1
    y0, x0 = max(0, iy - k), max(0, ix - k)
    yy, xx = np.nonzero(vmap.occupied()[y0:iy + k + 1, x0:ix + k + 1])
    wx = vmap.x0 + (xx + x0 + 0.5) * VOX
    wy = vmap.y0 + (yy + y0 + 0.5) * VOX
    return to_base_xy(wx, wy, pose)


def _gap_ok(now, future, margin):
    """A motion is safe if the predicted gap stays above margin, or at least does not shrink
    (so the robot may drive along / away from something it is already close to)."""
    return future >= margin or (future > 0.007 and future >= now - 0.002)


def motion_ok(lidar, mapp, v, w, margin=STOP_MARGIN, horizon=tuple(np.linspace(0.05, 0.8, 13))):
    """Check a drive command (v, w) against obstacle points (base frame): roll the robot forward
    for up to `horizon` seconds and look at the smallest footprint gap.
    lidar, mapp : (px, py) of the live lidar points and of the map cells near the robot.
    Returns (ok, gap): gap = smallest predicted gap [m] to something the robot is closing in on
    (9.0 if it is not getting closer to anything)."""
    lx, ly = lidar
    mx, my = mapp
    keep = footprint_dist(mx, my) > 0          # map cells under the robot cannot get any closer
    mx, my = mx[keep], my[keep]
    live_now = footprint_dist(lx, ly)
    g_now = robust_min(live_now)
    hard_now = live_now.min(initial=9.0)
    m_now = footprint_dist(mx, my).min(initial=9.0)
    g_fut, m_fut, hard_fut = 9.0, 9.0, 9.0
    for t in horizon:
        th = w * t
        if abs(w) < 1e-6:
            dx, dy = v * t, 0.0
        else:
            dx, dy = v / w * math.sin(th), v / w * (1 - math.cos(th))
        c, s = math.cos(th), math.sin(th)
        qx, qy = c * (lx - dx) + s * (ly - dy), -s * (lx - dx) + c * (ly - dy)
        live_gap = footprint_dist(qx, qy)
        g_fut = min(g_fut, robust_min(live_gap))
        hard_fut = min(hard_fut, live_gap.min(initial=9.0))
        if len(mx):
            qx, qy = c * (mx - dx) + s * (my - dy), -s * (mx - dx) + c * (my - dy)
            m_fut = min(m_fut, float(footprint_dist(qx, qy).min()))
    ok = (_gap_ok(g_now, g_fut, margin) and _gap_ok(hard_now, hard_fut, 0.015)
          and _gap_ok(m_now, m_fut, min(margin, VOX / 2)))
    # the gap that matters for the speed: only if the robot is closing in on something
    closing = min(g_fut if g_fut < g_now - 0.004 else 9.0, m_fut if m_fut < m_now - 0.004 else 9.0)
    return ok, closing


def turn_ok(lidar, mapp, direction, angle=0.3):
    """Can the robot turn in place by `angle` [rad] in `direction` (+1 = left / counter-clockwise,
    -1 = right) without its outline (the rear corners swing out to R_SWING) touching anything?"""
    lx, ly = lidar
    mx, my = mapp
    keep = footprint_dist(mx, my) > 0
    mx, my = mx[keep], my[keep]
    live_now = footprint_dist(lx, ly)
    g_now = robust_min(live_now)
    hard_now = live_now.min(initial=9.0)
    m_now = footprint_dist(mx, my).min(initial=9.0)
    g_fut, m_fut, hard_fut = 9.0, 9.0, 9.0
    for a in np.linspace(0.0, angle, 8)[1:]:
        c, s = math.cos(direction * a), math.sin(direction * a)
        live_gap = footprint_dist(c * lx + s * ly, -s * lx + c * ly)
        g_fut = min(g_fut, robust_min(live_gap))
        hard_fut = min(hard_fut, live_gap.min(initial=9.0))
        if len(mx):
            m_fut = min(m_fut, float(footprint_dist(c * mx + s * my, -s * mx + c * my).min()))
    return (_gap_ok(g_now, g_fut, TURN_MARGIN) and _gap_ok(hard_now, hard_fut, 0.015)
            and _gap_ok(m_now, m_fut, VOX / 2))


def robust_min(d, k=3):
    """k-th smallest gap, or the true minimum when there are fewer returns.

    Use it instead of d.min() for lidar distances: a real obstacle returns many rays, a single
    stray ray returns one, so robust_min ignores the k-1 closest outliers."""
    if len(d) == 0:
        return 9.0
    rank = k - 1 if len(d) >= k else 0
    return float(np.partition(d, rank)[rank])


def gaps_front_rear(px, py):
    """Free distance [m] in front of and behind the robot: (front, rear).

    px, py : obstacle points in the base frame (from obstacle_points()).
    Uses footprint_dist() and robust_min(). Used by back_off(); handy in follow() too."""
    d = footprint_dist(px, py)
    return robust_min(d[px > ROBOT_FOOTPRINT[1] - 0.02]), robust_min(d[px < ROBOT_FOOTPRINT[0] + 0.02])


def mark_obstacle(blocked_cells, px, py):
    """Record close lidar returns for replanning the current route."""
    t, rotation = last_scan_pose
    xy = np.column_stack((px, py)) @ rotation[:2, :2].T + t[:2]
    iy, ix, valid = vmap._index(xy[:, 0], xy[:, 1])
    blocked_cells[iy[valid], ix[valid]] = True


def follow(path, v_max=V_MAX, tol=0.10, time_limit=None):
    """Drive along a list of world (x, y) points.
    Steers toward a point a bit ahead on the path (your Lab 3 controller works). Return
    'reached' (within tol of the last point), 'blocked' (an obstacle is too close: stop before
    touching it) or 'timeout'. Call step() and sense() every iteration.
    """
    if not path:
        return 'reached'
    P = np.asarray(path, float)
    obs = ObstacleTracker()
    t0 = robot.getTime()
    i = 0                                       # index of the path point closest to the robot
    best, t_best = 9e9, t0                      # progress watchdog
    while True:
        step()
        obs.update(sense())
        pose = stretch.pose()
        x, y, th = pose
        now = robot.getTime()
        d_goal = math.hypot(P[-1, 0] - x, P[-1, 1] - y)
        if d_goal < tol:
            stretch.stop()
            return 'reached'
        if time_limit is not None and now - t0 > time_limit:
            stretch.stop()
            return 'timeout'
        if d_goal < best - 0.02:
            best, t_best = d_goal, now
        elif now - t_best > 10.0:               # no progress for 10 s (e.g. stuck in a turn)
            stretch.stop()
            return 'timeout'

        # pure pursuit: closest path point (only moving forward along the path), then the first
        # point at least LOOKAHEAD away from the robot
        win = P[i:i + 40]
        i += int(np.argmin(np.hypot(win[:, 0] - x, win[:, 1] - y)))
        d = np.hypot(P[i:, 0] - x, P[i:, 1] - y)
        ahead = np.nonzero(d >= LOOKAHEAD)[0]
        j = i + int(ahead[0]) if len(ahead) else len(P) - 1
        tx, ty = P[j]
        alpha = wrap(math.atan2(ty - y, tx - x) - th)

        lidar, mapp = obs.base(pose), map_points(pose)
        if abs(alpha) > TURN_IN_PLACE:
            # large heading error: turn in place, if the rear corners have room to swing
            direction = 1.0 if alpha > 0 else -1.0
            if turn_ok(lidar, mapp, direction):
                stretch.drive(0.0, direction * float(np.clip(2.0 * abs(alpha), 0.3, W_MAX)))
                continue
            # no room to turn in place: try a slow forward arc instead
            v, w = 0.05, direction * 0.5
            if motion_ok(lidar, mapp, v, w)[0]:
                stretch.drive(v, w)
                continue
            stretch.stop()
            log(f'follow: no room to turn at ({x:.2f}, {y:.2f})')
            return 'blocked'

        L = max(math.hypot(tx - x, ty - y), 0.05)
        v = v_max * (1.0 - 0.5 * abs(alpha) / TURN_IN_PLACE)
        v = min(v, max(0.05, 0.8 * d_goal))     # slow down for the last few decimeters
        curv = 2.0 * math.sin(alpha) / L        # pure-pursuit curvature
        if abs(v * curv) > W_MAX:
            v = W_MAX / abs(curv)
        # slow down when the predicted gap shrinks, stop before touching
        ok, gap = motion_ok(lidar, mapp, v, v * curv)
        if gap < SLOW_GAP:
            v *= float(np.clip((gap - STOP_MARGIN) / (SLOW_GAP - STOP_MARGIN), 0.0, 1.0))
            v = max(v, 0.03)
            ok, gap = motion_ok(lidar, mapp, v, v * curv)
        if not ok:
            stretch.stop()
            log(f'follow: blocked at ({x:.2f}, {y:.2f}), gap {gap:.2f} m')
            return 'blocked'
        stretch.drive(v, v * curv)


def fresh_scan():
    """Wait (up to ~10 steps) for the next lidar scan and return it (base frame, N x 3).
    Use it when the robot stands still and you need a scan from where it is now."""
    for _ in range(10):
        step()
        pts = sense()
        if pts is not None:
            return pts
    if last_scan_pose is None:
        return None
    position, rotation = stretch.pose3d()
    last_position, last_rotation = last_scan_pose
    if (np.linalg.norm(position - last_position) < 0.012
            and np.linalg.norm(rotation - last_rotation) < 0.045):
        return last_pts
    return None


def back_off(dist=0.12):
    """Recovery after a stop: drive straight back (or forward) by up to `dist` [m], toward the side
    with more room, stopping early if that side gets close too. Call it after follow() returned
    'blocked', before you plan again."""
    if fresh_scan() is None:
        return
    pose = stretch.pose()
    obs = ObstacleTracker()
    choices = [v for v in (-0.06, 0.06)
               if motion_ok(obs.base(pose), map_points(pose), v, 0.0)[0]]
    if not choices:
        log('recovery: boxed in, holding position')
        return
    drive_straight(math.copysign(dist, choices[0]), v=0.06)


def rotate_to(theta, tol=0.01, time_limit=12.0):
    """Turn in place to the world heading theta [rad]."""
    obs = ObstacleTracker()
    t0 = robot.getTime()
    settled = 0
    while robot.getTime() - t0 < time_limit:
        step()
        obs.update(sense())
        pose = stretch.pose()
        err = wrap(theta - pose[2])
        if abs(err) < tol:
            stretch.stop()
            settled += 1
            if settled >= 3:                    # still within tol after the base has stopped
                return True
            continue
        settled = 0
        direction = 1.0 if err > 0 else -1.0
        if not turn_ok(obs.base(pose), map_points(pose), direction, angle=min(0.3, abs(err) + 0.05)):
            stretch.stop()
            log('rotate_to: no room to turn')
            return False
        stretch.drive(0.0, direction * float(np.clip(2.0 * abs(err), 0.08, W_MAX)))
    stretch.stop()
    return False


def go_to(x, y, theta=None, tol=0.10, attempts=6, time_limit=90):
    """Plan with the current map and drive to world (x, y), then turn to theta if given.
    Handle a blocked path (the map changes as the robot drives). Return True if the robot got
    there, False otherwise. time_limit [s] is for each attempt."""
    giy, gix = vmap.cell(x, y)
    blocked_cells = np.zeros((vmap.ny, vmap.nx), dtype=bool)
    for attempt in range(attempts):
        path = None
        for r in (R_LETHAL, R_TIGHT):           # the normal radius first, the tight one if needed
            plan(r, blocked_cells)
            path = planner.path_to(giy, gix)
            if path is not None:
                break
        if path is None:
            log(f'go_to: no path to ({x:.2f}, {y:.2f})')
            stretch.stop()
            viz['path'] = None
            return False
        path[-1] = (x, y)                        # the exact goal, not the cell center
        viz['path'] = path
        res = follow(path, tol=tol, time_limit=time_limit)
        if res == 'reached':
            viz['path'] = None
            if theta is None:
                return True
            if rotate_to(theta):
                return True
            res = 'blocked'
        if res == 'blocked':
            # Preserve the live warning for retries without permanently recording
            # a single scan's near-field artifacts in the apartment map.
            px, py = obstacle_points(fresh_scan())
            gap = footprint_dist(px, py)
            near = (gap > 0.0) & (gap < 0.20)
            if near.sum() >= 3:
                mark_obstacle(blocked_cells, px[near], py[near])
            back_off()
        log(f'go_to: {res}, re-planning (attempt {attempt + 1}/{attempts})')
    stretch.stop()
    viz['path'] = None
    return False


# =====================================================================================
# PROVIDED: mapping tour (the robot drives through the apartment while it maps, like Lab 5)
# =====================================================================================
# Waypoints through every room (x, y, look): with look=True the robot turns around once there,
# because the base hides the floor right behind the lidar. Driving between them uses YOUR
# planner (PART 2) and go_to / path follower (PART 3) on the map YOU are building (PART 1).
TOUR = [(-8.28, -4.92, True), (-8.93, -3.12, False), (-10.58, -2.67, True), (-8.68, -2.87, False),
        (-8.38, -1.02, True), (-8.62, -2.92, False), (-8.12, -4.77, False), (-6.43, -5.52, False),
        (-5.18, -4.72, False), (-4.93, -3.88, True), (-5.23, -4.77, False),
        (-5.33, -6.77, False), (-3.78, -7.52, True), (-1.78, -7.62, False), (-0.97, -7.22, True),
        (-2.12, -8.38, False), (-1.72, -10.42, True), (-1.82, -8.97, False), (-2.78, -7.62, False),
        (-4.58, -9.32, False), (-4.33, -10.52, True), (-4.93, -8.72, False), (-6.28, -9.18, True),
        (-7.03, -10.82, False), (-9.33, -11.67, True), (-6.78, -9.62, False), (-6.18, -7.82, False),
        (-7.43, -7.42, True), (-8.57, -7.32, True)]


def look_around():
    """Turn once in place (in three steps) if there is room to turn. The base hides the floor right
    behind the lidar, so turning fills in the map. Returns False (and does nothing) if something
    is inside the R_SWING circle."""
    px, py = obstacle_points(fresh_scan())
    if robust_min(np.hypot(px, py)[footprint_dist(px, py) > 0.0]) < R_SWING + 0.03:
        return False
    th = stretch.pose()[2]
    for k in (1, 2, 3):
        rotate_to(wrap(th + k * 2 * math.pi / 3), tol=0.05)
    return True


def closest_reachable(x, y, radius=1.5):
    """Reachable cell closest to world (x, y), within `radius` [m].

    Uses planner.dist (finite = reachable) and planner.passable, so call plan() first.
    Returns the world (x, y) of that cell, or None if there is none."""
    iy, ix = vmap.cell(x, y)
    r = int(radius / VOX)
    y0, x0 = max(0, iy - r), max(0, ix - r)
    sub = np.isfinite(planner.dist[y0:iy + r + 1, x0:ix + r + 1]) & planner.passable[y0:iy + r + 1, x0:ix + r + 1]
    if not sub.any():
        return None
    yy, xx = np.nonzero(sub)
    k = np.argmin((yy + y0 - iy) ** 2 + (xx + x0 - ix) ** 2)
    return vmap.center(yy[k] + y0, xx[k] + x0)


def explore():
    """The mapping tour: drive to every TOUR waypoint with YOUR go_to() while sense() keeps adding
    scans to YOUR map, and look_around() in each room. A waypoint that is not in known free space
    yet is approached as close as the map allows; one that cannot be reached within about two
    minutes is skipped. Prints progress ("tour waypoint k/N done")."""
    log('mapping tour...')
    viz['phase'] = 'mapping tour'
    t_start = robot.getTime()
    for k, (x, y, look) in enumerate(TOUR):
        viz['targets'] = [(0.0, 1, *vmap.cell(x, y))]
        for _ in range(2):
            plan()
            goal = (x, y) if planner.path_to(*vmap.cell(x, y)) is not None else closest_reachable(x, y)
            if goal is None:
                break
            if go_to(*goal, tol=0.25, attempts=2, time_limit=30) and math.hypot(goal[0] - x, goal[1] - y) < 0.3:
                break
            look_around()                         # see more, then try again
        if look:
            look_around()
        log(f'tour waypoint {k + 1}/{len(TOUR)} done')
    stretch.stop()
    viz['targets'] = None
    log(f'mapping tour took {(robot.getTime() - t_start) / 60:.1f} min')


# =====================================================================================
# PROVIDED: map check (runs after the mapping tour; your map must pass before the robot goes on)
# =====================================================================================
# Places that are obstacles in the apartment: walls, furniture, table tops / seats (overhangs:
# the floor below them is free, so only a map that uses points at all heights has them), and the
# goal stand. Each must be occupied in your map (within 10 cm).
MAP_CHECK_OBSTACLES = [(-1.68, -3.77), (-0.47, -12.27), (-9.68, -7.52), (-3.38, -6.42), (-5.88, -2.92),
                       (-11.32, -3.32), (-4.98, -11.27), (-7.98, -6.42), (-9.73, -9.57), (-7.58, -13.02),
                       (-4.68, -12.92), (-9.58, -6.12), (-3.53, -9.72), (-4.93, -0.52), (-2.28, -6.72),
                       (-4.47, -6.48), (-9.55, -7.50)]
MAP_CHECK_MIN_FREE = 65.0      # [m^2] free floor your map must cover (the apartment has ~83 m^2)
MAP_CHECK_MAX_SPECKS = 25      # lone obstacle specks (1-2 cells, nothing else within 0.3 m) allowed


def check_map():
    """Check the map after the mapping tour and stop with a report if it is not good enough.

    It checks five things (and prints PASS / FAIL for each):
      1. coverage   : at least MAP_CHECK_MIN_FREE m^2 of floor is free (vmap.free()).
      2. obstacles  : every point in MAP_CHECK_OBSTACLES is occupied (vmap.occupied()), at most one
                      may be missed. Table tops and seats only show up if you use lidar points at
                      all heights up to the top of the robot, not just a 2-D slice.
      3. free path  : no tour waypoint has an obstacle within 15 cm (the robot drove there, so
                      an obstacle there is a fake one).
      4. noise      : at most MAP_CHECK_MAX_SPECKS lone specks (noise that made it through your
                      threshold).
      5. planning   : with your planner (plan(), planner.dist), every room the tour stopped in can
                      be reached from where the robot is now.
    Returns True if all pass; raises AssertionError (with the report) if not.
    """
    occ, free = vmap.occupied(), vmap.free()
    report, ok = [], True

    def near(x, y, mask, r):
        iy, ix = vmap.cell(x, y)
        k = int(round(r / VOX))
        return bool(mask[max(0, iy - k):iy + k + 1, max(0, ix - k):ix + k + 1].any())

    def line(name, passed, msg):
        nonlocal ok
        ok &= passed
        report.append(f'  [{"PASS" if passed else "FAIL"}] {name:<10} {msg}')

    area = free.sum() * VOX * VOX
    line('coverage', area >= MAP_CHECK_MIN_FREE, f'{area:.1f} m^2 free floor (need >= {MAP_CHECK_MIN_FREE:.0f})')
    missed = [p for p in MAP_CHECK_OBSTACLES if not near(p[0], p[1], occ, 0.10)]
    line('obstacles', len(missed) <= 1, f'{len(MAP_CHECK_OBSTACLES) - len(missed)}/{len(MAP_CHECK_OBSTACLES)} known '
         f'obstacles in the map' + (f', missing near {[(round(x, 2), round(y, 2)) for x, y in missed]}' if missed else ''))
    fake = [(x, y) for x, y, _ in TOUR if near(x, y, occ, 0.15)]
    line('free path', not fake, f'{len(fake)} tour waypoints with a (fake) obstacle within 15 cm'
         + (f': {fake}' if fake else ''))
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
    specks = 0
    for k in np.nonzero(sizes <= 2)[0] + 1:
        comp = lab == k
        if not (ndimage.binary_dilation(comp, iterations=int(0.3 / VOX)) & occ & ~comp).any():
            specks += 1
    line('noise', specks <= MAP_CHECK_MAX_SPECKS, f'{specks} lone specks (allowed {MAP_CHECK_MAX_SPECKS})')
    plan()
    rooms = [(x, y) for x, y, look in TOUR if look]
    unreachable = []
    for x, y in rooms:
        iy, ix = vmap.cell(x, y)
        k = int(0.3 / VOX)
        if not np.isfinite(planner.dist[max(0, iy - k):iy + k + 1, max(0, ix - k):ix + k + 1]).any():
            unreachable.append((x, y))
    line('planning', not unreachable, f'{len(rooms) - len(unreachable)}/{len(rooms)} tour rooms reachable with '
         f'your planner' + (f', not: {unreachable}' if unreachable else ''))
    log('MAP CHECK ' + ('PASSED' if ok else 'FAILED') + '\n' + '\n'.join(report))
    assert ok, 'MAP CHECK FAILED: fix your map (PART 1) / planner (PART 2), see the report above'
    return True


# =====================================================================================
# PART 4: find the pick object in the map (pose = x, y, yaw of its long axis)
# =====================================================================================
def rect_fit(pts):
    """Return the minimum-area rectangle as (cx, cy, long-axis yaw, length, width)."""
    pts = np.unique(np.asarray(pts, dtype=float).reshape(-1, 2), axis=0)
    if len(pts) == 0:
        raise ValueError('rect_fit requires at least one point')
    if len(pts) == 1:
        return (*pts[0], 0.0, 0.0, 0.0)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except QhullError:
        delta = pts[-1] - pts[0]
        return (*(0.5 * (pts[0] + pts[-1])), math.atan2(delta[1], delta[0]) % math.pi,
                float(np.linalg.norm(delta)), 0.0)
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    u = np.column_stack((np.cos(angles), np.sin(angles)))
    v = np.column_stack((-u[:, 1], u[:, 0]))
    pu, pv = hull @ u.T, hull @ v.T
    lo_u, hi_u = pu.min(axis=0), pu.max(axis=0)
    lo_v, hi_v = pv.min(axis=0), pv.max(axis=0)
    du, dv = hi_u - lo_u, hi_v - lo_v
    k = int(np.argmin(du * dv))
    center = 0.5 * ((lo_u[k] + hi_u[k]) * u[k] + (lo_v[k] + hi_v[k]) * v[k])
    yaw = angles[k] + (math.pi / 2 if dv[k] > du[k] else 0)
    return (*center, yaw % math.pi, max(du[k], dv[k]), min(du[k], dv[k]))


def object_candidates():
    """Rank small components by footprint, vertical extent, isolation and lidar evidence."""
    width, length, height = OBJECT_SIZE
    occ = vmap.occupied()
    labels, _ = ndimage.label(occ, structure=np.ones((3, 3), dtype=bool))
    scored = []
    for label, region in enumerate(ndimage.find_objects(labels), 1):
        if max(s.stop - s.start for s in region) * VOX > 0.36:
            continue
        yy, xx = np.nonzero(labels[region] == label)
        yy, xx = yy + region[0].start, xx + region[1].start
        xy = np.column_stack(vmap.center(yy, xx))
        cx, cy, _, long, short = rect_fit(xy)
        if long > 0.28 or short > 0.18:
            continue
        counts = vmap.hits[yy, xx].sum(axis=0)
        # A few high returns from pitched scans can blur a cell above the actual top.
        robust_layers = np.flatnonzero(counts >= max(3, counts.sum() * 0.025))
        # Voxel centers can spread or shrink the apparent sides by about a cell.
        score = max(0.0, abs(long - length) - VOX) + max(0.0, abs(short - width) - VOX)
        if len(robust_layers):
            top = (robust_layers[-1] + 1) * VOX
            if top > 0.42 or top < 0.12:
                continue
            score += 2.0 * abs(top - height) + (0.12 if robust_layers[0] > 2 else 0.0)
        evidence = max(int(counts.sum()), int(vmap.col_hits[yy, xx].sum()))
        score += 0.32 / (1 + math.log1p(evidence / 35))
        scored.append((score, cx, cy))
    return [(cx, cy) for _, cx, cy in sorted(scored)]


def object_points(pts, guess, radius=0.16):
    """Return world-frame lidar hits near the candidate and above the floor."""
    if pts is None:
        return np.empty((0, 3))
    pose3d = last_scan_pose if pts is last_pts else stretch.pose3d()
    w = to_world(pts[~in_self(pts)], pose3d)
    m = (np.linalg.norm(w[:, :2] - guess, axis=1) < radius) & (w[:, 2] > 0.04) & (w[:, 2] < 0.44)
    return w[m]


def box_local(xy, center, yaw):
    """Coordinates along and across the box's long axis."""
    return np.column_stack(to_base_xy(xy[:, 0], xy[:, 1], (*center, yaw)))


def box_residual(xy, center, yaw):
    """Unsigned distance to a vertical face of the known box footprint."""
    width, length, _ = OBJECT_SIZE
    d = np.abs(box_local(xy, center, yaw)) - [length / 2, width / 2]
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.maximum(-np.max(d, axis=1), 0)


def fit_object(points, guess):
    """Fit the known box to raw returns and require evidence along both axes."""
    width, length, height = OBJECT_SIZE
    if len(points) < 16:
        return None
    xy = points[:, :2]
    # Give each small horizontal bin equal weight, even if a nearby face
    # returned many more rays than the other faces.
    bins, indices = np.unique(np.floor(xy / 0.008).astype(int), axis=0, return_index=True)
    if len(bins) < 8:
        return None
    sample = xy[indices]
    cx, cy, yaw, _, _ = rect_fit(sample)
    seeds = [(np.array([cx, cy]), yaw), (np.asarray(guess), yaw)]
    seeds.extend((np.asarray(guess), a) for a in np.arange(0, math.pi, math.pi / 12))
    best = None
    for center, angle in seeds:
        center = np.clip(center, np.asarray(guess) - 0.073, np.asarray(guess) + 0.073)
        fit = least_squares(
            lambda p: box_residual(sample, p[:2], p[2]),
            (*center, angle), bounds=([guess[0] - 0.074, guess[1] - 0.074, angle - 0.30],
                                      [guess[0] + 0.074, guess[1] + 0.074, angle + 0.30]),
            loss='soft_l1', f_scale=0.009, max_nfev=35)
        cx, cy, yaw = fit.x
        error = box_residual(xy, (cx, cy), yaw)
        hits = points[error < 0.017]
        if len(hits) < max(16, 0.65 * len(points)):
            continue
        local = box_local(hits[:, :2], (cx, cy), yaw)
        extent = np.ptp(local, axis=0)
        low, high = np.quantile(hits[:, 2], [0.05, 0.95])
        if (extent[0] < length - 0.035 or extent[1] < width - 0.025
                or high < height - 0.065 or high > height + 0.025 or high - low < 0.075):
            continue
        # A similar footprint that extends above the box is a leg, even when its
        # lower returns agree with the template.
        above = (points[:, 2] > height + 0.035) & (error < 0.022)
        if np.count_nonzero(above) >= max(3, 0.07 * len(hits)):
            continue
        score = np.minimum(error, 0.04).mean()
        if best is None or score < best[0]:
            best = (score, (cx, cy, yaw % math.pi, hits))
    return None if best is None else best[1]


def inspect_candidate(cx, cy):
    """Observe the candidate from separated, reachable viewpoints before accepting it."""
    target = np.array([cx, cy])
    views = []
    plan()
    for angle in np.arange(16) * math.pi / 8:
        for radius in (0.63, 0.78, 0.95):
            x, y = target + radius * np.array([math.cos(angle), math.sin(angle)])
            iy, ix = vmap.cell(x, y)
            if vmap.inside(iy, ix) and planner.passable[iy, ix] and np.isfinite(planner.dist[iy, ix]):
                views.append((float(planner.dist[iy, ix]), angle, x, y))
                break
    scans, observed = [], []
    for _, angle, x, y in sorted(views):
        if any(abs(wrap(angle - previous)) < math.pi / 3 for previous in observed):
            continue
        observed.append(angle)
        if go_to(x, y, math.atan2(cy - y, cx - x), tol=0.07, attempts=2, time_limit=45):
            points = object_points(fresh_scan(), target)
            if len(points):
                scans.append(points)
                found = fit_object(np.vstack(scans), target)
                if found is not None and len(scans) >= 2:
                    return found
        if len(observed) >= 4:
            break
    return fit_object(np.vstack(scans), target) if scans else None


def detect_object():
    """Inspect ranked map candidates until raw lidar confirms the box."""
    for cx, cy in object_candidates():
        found = inspect_candidate(cx, cy)
        if found is not None:
            log(f'object found at ({found[0]:.3f}, {found[1]:.3f}), yaw {math.degrees(found[2]):.1f} deg')
            return found
    return None


# =====================================================================================
# PART 5: manipulation - inverse kinematics (base pose + lift + arm) and pick and place
# =====================================================================================
# The wrist pivot and approximate collision envelopes come from Stretch3.proto.
WRIST_PIVOT = (-0.0214, -0.145)
PICK_LIFT = 0.025
CARRY_LIFT = 0.55
RELEASE_LIFT = PICK_LIFT + GOAL_PAD[2] + 0.016
STAND_HALF_WIDTH = 0.25
carrying = False


class ArmPose(NamedTuple):
    lift: float
    extension: float = 0.0
    yaw: float = 0.0


def base_pose_for(target_xy, u, arm_ext):
    """Return the base pose placing the gripper at target with its arm along u."""
    ux, uy = u
    theta = wrap(math.atan2(uy, ux) + math.pi / 2)
    c, s = math.cos(theta), math.sin(theta)
    gy = GRASP_Y0 - arm_ext
    return target_xy[0] - (c * GRASP_X - s * gy), target_xy[1] - (s * GRASP_X + c * gy), theta


def arm_poses(extension, placing):
    """Joint poses before and after contact. Each move changes just one joint."""
    if placing:
        return (
            (ArmPose(CARRY_LIFT, yaw=WRIST_STOW), ArmPose(CARRY_LIFT),
             ArmPose(CARRY_LIFT, extension), ArmPose(RELEASE_LIFT, extension)),
            (ArmPose(RELEASE_LIFT, extension), ArmPose(CARRY_LIFT, extension),
             ArmPose(CARRY_LIFT), ArmPose(CARRY_LIFT, yaw=WRIST_STOW)),
        )
    return (
        (ArmPose(LIFT_TRAVEL, yaw=WRIST_STOW), ArmPose(LIFT_TRAVEL),
         ArmPose(PICK_LIFT), ArmPose(PICK_LIFT, extension)),
        (ArmPose(PICK_LIFT, extension), ArmPose(0.17, extension), ArmPose(0.17),
         ArmPose(CARRY_LIFT), ArmPose(CARRY_LIFT, yaw=WRIST_STOW)),
    )


def scene_for_arm(target, theta, placing=False, scan=None):
    """Collect nearby obstacles, with separate exact geometry for the goal stand."""
    iy, ix = vmap.cell(*target)
    k = math.ceil(1.7 / VOX)
    y0, x0 = max(0, iy - k), max(0, ix - k)
    sy, sx = slice(y0, iy + k + 1), slice(x0, ix + k + 1)
    grid = vmap.hits[sy, sx]
    yy, xx, zz = np.nonzero(grid >= 3)
    mx, my = vmap.center(yy + y0, xx + x0)
    mapped = np.column_stack((mx, my, (zz + 0.5) * VOX))
    if not vmap.hits.any():
        # A 2-D-only map has no height information. Treat its occupied
        # columns as solid until the live observations show the workspace.
        yy, xx = np.nonzero(vmap.occupied()[sy, sx])
        mx, my = vmap.center(yy + y0, xx + x0)
        z = np.arange(FLOOR_Z, ROBOT_HEIGHT, VOX)
        mapped = np.column_stack((np.repeat(mx, len(z)), np.repeat(my, len(z)), np.tile(z, len(mx))))
    live = np.empty((0, 3)) if scan is None else to_world(scan[~in_self(scan)], last_scan_pose)
    live = live[(live[:, 2] > FLOOR_Z) & (np.linalg.norm(live[:, :2] - target, axis=1) < 1.7)]

    if placing:
        def outside_stand(points, pad):
            return ((np.abs(points[:, :2] - GOAL_PAD[:2]).max(axis=1) > STAND_HALF_WIDTH + pad)
                    | (points[:, 2] > GOAL_PAD[2] + pad))

        mapped = mapped[outside_stand(mapped, VOX / 2 + 0.008)]
        live = live[outside_stand(live, 0.009)]
        axis = np.linspace(-STAND_HALF_WIDTH, STAND_HALF_WIDTH, 21)
        zz = np.r_[np.arange(0.0, GOAL_PAD[2], 0.025), GOAL_PAD[2]]
        stand = np.stack(np.meshgrid(axis + GOAL_PAD[0], axis + GOAL_PAD[1], zz), axis=-1).reshape(-1, 3)
        return ((mapped, VOX / 2), (live, 0.012), (stand, 0.008))

    def outside_box(points, pad):
        width, length, height = OBJECT_SIZE
        local = np.abs(box_local(points[:, :2], target, theta - math.pi / 2))
        return ((local[:, 0] > length / 2 + pad) | (local[:, 1] > width / 2 + pad)
                | (points[:, 2] > height + pad))

    # This exclusion is limited to the detected box. The fingers are supposed
    # to touch it and it follows the gripper after capture.
    return ((mapped[outside_box(mapped, VOX * 1.1)], VOX / 2),
            (live[outside_box(live, 0.018)], 0.012))


def arm_path_clear(base, scene, poses, loaded):
    """Check the rail, wrist, fingers and payload throughout each joint move."""
    bx, by, heading = base
    clouds = []
    for points, margin in scene:
        near = points[np.hypot(points[:, 0] - bx, points[:, 1] - by) < 1.1]
        x, y = to_base_xy(near[:, 0], near[:, 1], base)
        clouds.append((x, y, near[:, 2], margin))

    for start, end in zip(poses, poses[1:]):
        delta = np.abs(np.subtract(end, start))
        count = max(1, math.ceil((delta[0] + delta[1] + 0.36 * delta[2]) / 0.018))
        for lift, extension, yaw in np.linspace(start, end, count + 1):
            px, py = WRIST_PIVOT[0], WRIST_PIVOT[1] - extension
            c, s = math.cos(yaw), math.sin(yaw)
            for x, y, z, pad in clouds:
                rail = ((x > -0.151 - pad) & (x < 0.004 + pad)
                        & (y > py - 0.018 - pad) & (y < 0.11 + pad)
                        & (z > lift + 0.141 - pad) & (z < lift + 0.264 + pad))
                side = c * (x - px) + s * (y - py)
                reach = s * (x - px) - c * (y - py)
                body = ((np.abs(side) < 0.066 + pad) & (reach > -0.080 - pad)
                        & (reach < 0.164 + pad) & (z > lift + 0.065 - pad)
                        & (z < lift + 0.224 + pad))
                finger_half_width = 0.073 if loaded else 0.125
                fingers = ((np.abs(side) < finger_half_width + pad) & (reach > 0.145 - pad)
                           & (reach < 0.306 + pad) & (z > lift + 0.083 - pad)
                           & (z < lift + 0.153 + pad))
                if np.any(rail | body | fingers):
                    return False
                if loaded:
                    width, length, height = OBJECT_SIZE
                    payload = ((np.abs(side) < width / 2 + pad + 0.009)
                               & (np.abs(reach - (WRIST_PIVOT[1] - GRASP_Y0)) < length / 2 + pad + 0.009)
                               & (z > lift - PICK_LIFT - pad)
                               & (z < lift - PICK_LIFT + height + pad))
                    if np.any(payload):
                        return False
    return True


def choose_base_pose(target_xy, directions, arm_options=(0.25, 0.30, 0.20, 0.35, 0.15, 0.40, 0.45),
                     check_sweep=True, *, placing=False, excluded=()):
    """Choose a reachable spot with room to turn and complete manipulation."""
    plan()
    ranked = []
    for ux, uy in directions:
        for extension in arm_options:
            if not ARM_RANGE[0] <= extension <= ARM_RANGE[1]:
                continue
            x, y, theta = base_pose_for(target_xy, (ux, uy), extension)
            key = (x, y, theta)
            if key in excluded:
                continue
            iy, ix = vmap.cell(x, y)
            if not vmap.inside(iy, ix) or not planner.passable[iy, ix]:
                continue
            cost = planner.dist[iy, ix]
            if not np.isfinite(cost):
                continue
            px, py = map_points(key)
            if (np.hypot(px, py) < R_SWING + 0.013).any():
                continue
            # Prefer some spare telescope travel for the final pose correction.
            ranked.append((float(cost) + 0.8 * abs(extension - 0.28), *key, extension))
    scenes = {}
    for candidate in sorted(ranked):
        _, x, y, theta, extension = candidate
        if not check_sweep:
            return candidate
        if theta not in scenes:
            scenes[theta] = scene_for_arm(target_xy, theta, placing)
        before, after = arm_poses(extension, placing)
        if (arm_path_clear((x, y, theta), scenes[theta], before, placing)
                and arm_path_clear((x, y, theta), scenes[theta], after, not placing)):
            return candidate
    return None


def drive_straight(dist, v=0.05):
    """Make the docking correction with the same live and mapped checks as navigation."""
    x0, y0, th0 = stretch.pose()
    obs = ObstacleTracker()
    t0 = robot.getTime()
    try:
        while robot.getTime() - t0 < 10:
            step()
            obs.update(sense())
            pose = stretch.pose()
            x, y, th = pose
            err = dist - ((x - x0) * math.cos(th0) + (y - y0) * math.sin(th0))
            if abs(err) < 0.005:
                return True
            speed = float(np.clip(1.5 * err, -v, v))
            turn = 2.0 * wrap(th0 - th)
            if not motion_ok(obs.base(pose), map_points(pose), speed, turn)[0]:
                return False
            stretch.drive(speed, turn)
        return False
    finally:
        stretch.stop()
        wait(0.25)


def refine_dock_target(target, yaw, scan):
    """Use visible box faces to correct translation along the measured axes."""
    width, length, height = OBJECT_SIZE
    points = object_points(scan, target, radius=0.13)
    points = points[points[:, 2] <= height + 0.018]
    local = box_local(points[:, :2], target, yaw)
    half = np.array([length, width]) / 2
    offsets = np.zeros(2)
    for i in range(2):
        face = (np.abs(np.abs(local[:, i]) - half[i]) < 0.024) & (np.abs(local[:, 1-i]) < half[1-i] - 0.009)
        if face.sum() >= 4:
            offsets[i] = np.clip(np.median(local[face, i] - np.sign(local[face, i]) * half[i]), -0.025, 0.025)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(target) + np.array([[c, -s], [s, c]]) @ offsets


def dock_at(target_xy, u, arm_ext, measure=False):
    """Park the base and measure the required extension from the settled pose."""
    x, y, theta = base_pose_for(target_xy, u, arm_ext)
    if not go_to(x, y, theta, tol=0.029, attempts=3):
        return None
    target = np.asarray(target_xy)
    scan = fresh_scan()
    if scan is None:
        return None
    if measure:
        target = refine_dock_target(target, theta - math.pi / 2, scan)
    pose = stretch.pose()
    tx, ty = to_base_xy(*target, pose)
    if abs(tx - GRASP_X) > 0.06 or not drive_straight(tx - GRASP_X):
        return None
    scan = fresh_scan()
    if scan is None:
        return None
    pose = stretch.pose()
    tx, ty = to_base_xy(*target, pose)
    extension = GRASP_Y0 - ty
    if abs(tx - GRASP_X) > 0.013 or abs(wrap(pose[2] - theta)) > 0.025:
        return None
    if not ARM_RANGE[0] + 0.003 <= extension <= ARM_RANGE[1] - 0.003:
        return None
    before, after = arm_poses(extension, placing=not measure)
    scene = scene_for_arm(target, pose[2], placing=not measure, scan=scan)
    if not (arm_path_clear(pose, scene, before, loaded=not measure)
            and arm_path_clear(pose, scene, after, loaded=measure)):
        log('dock: arm or payload sweep blocked')
        return None
    return extension


def stow(lift=LIFT_TRAVEL):
    """Retract before changing the height or yaw."""
    return move_arm(arm=0.0) and move_arm(lift=lift) and move_arm(yaw=WRIST_STOW)


def tuck_empty_gripper():
    """Close the empty fingers before rotating them past the mast."""
    stretch.set_gripper(0.0)
    return wait(1.5, lambda: max(abs(a) for a in stretch.fingers_pos()) < 0.03) and move_arm(yaw=WRIST_STOW)


def execute_arm(poses):
    """Execute the already-checked sequence with the base stopped."""
    stretch.stop()
    return all(move_arm(lift=p.lift, arm=p.extension, yaw=p.yaw) for p in poses)


def pick(obj):
    """Try both long-axis approach directions and retract the captured box."""
    global mapping, carrying
    x, y, yaw, _ = obj
    target = (x, y)
    u = (math.cos(yaw), math.sin(yaw))
    directions = (u, (-u[0], -u[1]))
    excluded = set()
    for _ in range(5):
        choice = choose_base_pose(target, directions, excluded=excluded)
        if choice is None:
            return False
        _, bx, by, theta, extension = choice
        excluded.add((bx, by, theta))
        arm = dock_at(target, (math.sin(theta), -math.cos(theta)), extension, measure=True)
        if arm is None:
            continue
        mapping = False
        before, after = arm_poses(arm, placing=False)
        if not execute_arm(before[1:2]) or not open_gripper() or not execute_arm(before[2:]):
            return False
        if close_gripper():
            carrying = True
            # Mask the box only after tucking it back over the base. Until then
            # the base stays still and the arm uses the checked path.
            if not execute_arm(after[1:]):
                return False
            extra_self_boxes.append((0.0, 0.128, 0.028, 0.206,
                                     CARRY_LIFT - PICK_LIFT - 0.02,
                                     CARRY_LIFT - PICK_LIFT + OBJECT_SIZE[2] + 0.02))
            log('box grasped and stowed')
            return True
        if (not open_gripper() or not execute_arm(tuple(reversed(before[1:-1])))
                or not tuck_empty_gripper()):
            return False
        mapping = True
        log('grasp missed; trying another approach')
    return False


def place():
    """Carry the box to the pad, lower it, release and withdraw safely."""
    global carrying
    target = GOAL_PAD[:2]
    # Align to the stand axes so the box and fingers have maximum edge clearance.
    directions = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    excluded = set()
    for _ in range(5):
        choice = choose_base_pose(target, directions, arm_options=(0.35, 0.40, 0.45, 0.49, 0.30, 0.25),
                                  placing=True, excluded=excluded)
        if choice is None:
            return False
        _, x, y, theta, extension = choice
        excluded.add((x, y, theta))
        arm = dock_at(target, (math.sin(theta), -math.cos(theta)), extension)
        if arm is None:
            continue
        before, after = arm_poses(arm, placing=True)
        if not execute_arm(before[1:]) or not open_gripper():
            return False
        carrying = False
        extra_self_boxes.clear()
        wait(0.45)
        if not execute_arm(after[1:-1]) or not tuck_empty_gripper():
            return False
        log('box released over the green pad')
        return True
    return False


# =====================================================================================
# PROVIDED: map display (400 x 400) and map pictures
# =====================================================================================
_disp = {}


def draw_map():
    """Draw the map on the robot's display (top left of the 3-D view): white = free, gray = unknown,
    black = obstacle (with a 3-D map: orange = low, brown = medium, black = tall), blue = current
    path (viz['path']), green = goals (viz['targets']) and the goal pad, magenta = detected object,
    red = robot. Called automatically about twice a second."""
    D = stretch.display
    if D is None:
        return
    W, H = D.getWidth(), D.getHeight()
    if not _disp:
        s = max(vmap.nx / W, vmap.ny / H)
        _disp.update(s=s, ix=np.clip((np.arange(W) * s).astype(int), 0, vmap.nx - 1),
                     iy=np.clip(((H - 1 - np.arange(H)) * s).astype(int), 0, vmap.ny - 1))
    occ, top = vmap.occupied(), vmap.top()
    img = np.full((vmap.ny, vmap.nx, 3), 110, np.uint8)
    img[vmap.free_count > 0] = (235, 235, 235)
    if top is None:                                      # 2-D map only
        img[occ] = (20, 20, 20)
    else:
        img[occ & (top < 0.4)] = (240, 140, 30)
        img[occ & (top >= 0.4) & (top < 1.0)] = (150, 80, 40)
        img[occ & (top >= 1.0)] = (20, 20, 20)
    out = img[_disp['iy']][:, _disp['ix']].copy()

    def dot(x, y, col, r=2):
        cx, cy = int((x - vmap.x0) / VOX / _disp['s']), int(H - 1 - (y - vmap.y0) / VOX / _disp['s'])
        out[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = col
    for t in viz['targets'] or []:
        dot(*vmap.center(t[2], t[3]), (30, 160, 30), 2)
    for p in (viz['path'] or [])[::2]:
        dot(p[0], p[1], (40, 90, 230), 1)
    if viz['obj'] is not None:
        dot(viz['obj'][0], viz['obj'][1], (230, 0, 200), 4)
    dot(GOAL_PAD[0], GOAL_PAD[1], (0, 170, 60), 4)
    x, y, th = stretch.pose()
    dot(x, y, (230, 30, 30), 4)
    for k in range(1, 6):
        dot(x + 0.06 * k * math.cos(th), y + 0.06 * k * math.sin(th), (230, 30, 30), 1)
    ir = D.imageNew(out.tobytes(), Display.RGB, W, H)
    D.imagePaste(ir, 0, 0, False)
    D.imageDelete(ir)
    D.setColor(0x202020)
    D.drawText(viz['phase'], 4, 4)


def save_maps():
    """Save map.npy (2-D: -1 unknown / 0 free / 1 occupied, rows = y, columns = x) and, if you built
    the 3-D map, map3d.npy (voxel hit counts). Called by main() after the mapping tour."""
    np.save('map.npy', np.where(vmap.occupied(), 1, np.where(vmap.free_count > 0, 0, -1)).astype(np.int8))
    log('map saved: map.npy (-1 unknown / 0 free / 1 occupied)')
    if vmap.hits.any():
        np.save('map3d.npy', vmap.hits)
        log('3-D map saved: map3d.npy (voxel hit counts)')


def save_map_pictures(obj=None):
    """Save map.png (top view, with the detected object `obj` = (x, y, yaw, ...) if given) and,
    with a 3-D map, map3d.png (voxels colored by height) for your report. Needs matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        occ = vmap.occupied()
        img = np.full(occ.shape, 0.6)
        img[vmap.free_count > 0] = 1.0
        img[occ] = 0.0
        ext = [vmap.x0, vmap.x0 + vmap.nx * VOX, vmap.y0, vmap.y0 + vmap.ny * VOX]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(img, cmap='gray', origin='lower', extent=ext, vmin=0, vmax=1)
        ax.plot(GOAL_PAD[0], GOAL_PAD[1], 's', color='tab:green', ms=9, label='goal pad')
        if obj is not None:
            ax.plot(obj[0], obj[1], 'o', color='magenta', ms=8, label='detected object')
            ax.arrow(obj[0], obj[1], 0.3 * math.cos(obj[2]), 0.3 * math.sin(obj[2]), color='magenta', width=0.02)
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('Lab 7 map (from the 3-D lidar)')
        ax.legend(loc='lower left')
        fig.savefig('map.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        v = vmap.voxels()
        if len(v) == 0:
            return                                       # no 3-D map (extra credit)
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(projection='3d')
        z = (v[:, 2] + 0.5) * VOX
        ax.scatter(vmap.x0 + (v[:, 1] + 0.5) * VOX, vmap.y0 + (v[:, 0] + 0.5) * VOX, z, c=z, cmap='viridis',
                   s=0.4, marker='s')
        ax.set_box_aspect((vmap.nx, vmap.ny, vmap.nz * 3))
        ax.view_init(elev=55, azim=-60)
        ax.set_title('Lab 7 3-D map (5 cm voxels, colored by height)')
        fig.savefig('map3d.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
    except Exception as ex:      # plotting is optional
        log('map pictures not written:', ex)


def save_path_picture(target=(-1.72, -10.42), fname='path.png'):
    """Save the map with a planned path from the robot to `target` (default: a far room)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plan()
    goal = closest_reachable(*target)
    if goal is None:
        log('path picture: no reachable goal')
        return
    path = np.array(planner.path_to(*vmap.cell(*goal)))
    occ = vmap.occupied()
    img = np.full(occ.shape + (3,), 0.6)                    # gray = unknown
    img[vmap.free_count > 0] = 1.0                          # white = free
    img[vmap.free() & ~planner.passable] = (1.0, 0.8, 0.8)  # pink = inflated (robot center can't go)
    img[occ] = 0.0                                          # black = obstacle
    ext = [vmap.x0, vmap.x0 + vmap.nx * VOX, vmap.y0, vmap.y0 + vmap.ny * VOX]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, origin='lower', extent=ext)
    ax.plot(path[:, 0], path[:, 1], '-', color='tab:blue', lw=2, label='planned path')
    rx, ry, _ = stretch.pose()
    ax.plot(rx, ry, 'o', color='red', ms=8, label='robot')
    ax.plot(goal[0], goal[1], '*', color='tab:green', ms=14, label='goal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(f'Planned path (inflation {R_LETHAL} m)')
    ax.legend(loc='lower left')
    fig.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close(fig)
    log('saved', fname)


# =====================================================================================
# Main
# =====================================================================================
def main():
    """The mission: stow the arm, mapping tour, save + check the map, find the object, pick it
    (up to 3 tries), carry it to the goal stand and place it."""
    # wait until the GPS and IMU give real numbers (they are NaN for the first step(s))
    while not (np.all(np.isfinite(stretch.gps.getValues()))
               and np.all(np.isfinite(stretch.imu.getRollPitchYaw()))):
        step()
    stretch.set_gripper(0.0)
    if not stow():
        return
    for _ in range(10):
        step()
        sense()
    planner.update()
    explore()
    save_maps()
    check_map()
    save_map_pictures()
    save_path_picture()
    viz['phase'] = 'detecting box'
    obj = detect_object()
    if obj is None:
        viz['phase'] = 'box not confirmed'
        log('mission stopped: no confirmed box')
        return
    viz['obj'] = obj
    save_map_pictures(obj)
    viz['phase'] = 'picking box'
    if not pick(obj):
        viz['phase'] = 'pickup stopped'
        log('mission stopped: pickup could not be completed')
        return
    viz['phase'] = 'delivering box'
    if not place():
        viz['phase'] = 'delivery stopped'
        log('mission stopped: delivery could not be completed')
        return
    viz['phase'] = 'mission complete'
    log('mission complete')


if __name__ == '__main__':
    try:
        main()
    finally:
        stretch.stop()
    while robot.step(TIMESTEP) != -1:
        viz_tick()

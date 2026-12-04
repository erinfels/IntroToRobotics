import numpy as np
import sys

try:
    from controller import Supervisor
except ImportError:
    print("ERROR: Must run inside Webots as Supervisor."); sys.exit(1)


# ============================================================
# Robot Interface (DO NOT MODIFY)
# ============================================================
class UR5eInterface:
    MOTOR_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    SENSOR_NAMES = [n + "_sensor" for n in MOTOR_NAMES]
    HAND_MOTORS_1 = ["finger_1_joint_1", "finger_2_joint_1", "finger_middle_joint_1"]
    HAND_MOTORS_2 = ["finger_1_joint_2", "finger_2_joint_2", "finger_middle_joint_2"]

    def __init__(self, robot):
        self.robot = robot
        self.timestep = int(robot.getBasicTimeStep())
        self.motors, self.sensors = [], []
        for i in range(6):
            m = robot.getDevice(self.MOTOR_NAMES[i])
            s = robot.getDevice(self.SENSOR_NAMES[i])
            s.enable(self.timestep); m.setVelocity(1.0)
            self.motors.append(m); self.sensors.append(s)
        self.hand_motors_1, self.hand_motors_2 = [], []
        for name in self.HAND_MOTORS_1:
            m = robot.getDevice(name)
            if m: self.hand_motors_1.append(m)
        for name in self.HAND_MOTORS_2:
            m = robot.getDevice(name)
            if m: self.hand_motors_2.append(m)
        for _ in range(10): robot.step(self.timestep)

    def get_joint_positions(self):
        return np.array([s.getValue() for s in self.sensors])

    def set_joint_positions(self, q):
        for i in range(6): self.motors[i].setPosition(float(q[i]))

    def set_speed(self, speed):
        for m in self.motors: m.setVelocity(speed)

    def open_gripper(self):
        for m in self.hand_motors_1: m.setPosition(0.05)
        for m in self.hand_motors_2: m.setPosition(0.0)

    def close_gripper(self):
        for m in self.hand_motors_1: m.setPosition(0.3)
        for m in self.hand_motors_2: m.setPosition(0.8)

    def wait(self, seconds):
        for _ in range(int(seconds * 1000 / self.timestep)):
            if self.robot.step(self.timestep) == -1: return

    def move_to(self, q, wait_time=3.0):
        self.set_joint_positions(q); self.wait(wait_time)
        return self.get_joint_positions()


# ============================================================
# Constants (DO NOT MODIFY)
# ============================================================
# UR5e Standard DH Parameters
UR5E_DH_A     = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
UR5E_DH_D     = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
UR5E_DH_ALPHA = [np.pi/2, 0.0, 0.0, np.pi/2, -np.pi/2, 0.0]
GRIPPER_OFFSET = 0.18  # Robotiq 3F gripper length

# Webots UR5e PROTO has a 180-deg Z rotation between PROTO frame and DH frame
R_PROTO = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
ROBOT_POS = None  # Set at runtime from Supervisor

HOME = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]


# ============================================================
# PROVIDED: Coordinate Transforms (DO NOT MODIFY)
# ============================================================
def _dh(a, d, alpha, theta):
    """Standard DH transformation matrix (one joint)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,   sa,     ca,    d   ],
        [0,   0,      0,     1   ]])


def world_to_base(pw):
    """Convert world position to DH base frame."""
    return R_PROTO.T @ (np.array(pw) - ROBOT_POS)


def base_to_world(pb):
    """Convert DH base frame position to world."""
    return R_PROTO @ np.array(pb) + ROBOT_POS


# ============================================================
# TASK 1: Forward Kinematics (15 pts)
# ============================================================
def forward_kinematics(q):
    """
    Compute the gripper tip position given joint angles.

    Parameters:
        q : array-like, 6 joint angles (radians)

    Returns:
        position : numpy array [x, y, z] in robot base frame
    """
    T = np.eye(4)
    T_offset = np.eye(4)
    T_offset[2, 3] = GRIPPER_OFFSET
    for i in range(6):
        T = T@_dh(UR5E_DH_A[i], UR5E_DH_D[i], UR5E_DH_ALPHA[i], q[i])  
    T = T@T_offset
    position = T[:3, -1]
    return position


# ============================================================
# TASK 2: Numerical Jacobian (15 pts)
# ============================================================
def compute_jacobian(q, delta=1e-5):
    """
    Compute the 3x6 position Jacobian using central finite differences.

    Parameters:
        q     : numpy array (6,) current joint angles
        delta : perturbation size

    Returns:
        J : numpy array (3, 6)
    """
    q = np.asarray(q, dtype=float)
    J = np.zeros((3, 6))
    for i in range(6):
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[i] += delta
        q_minus[i] -= delta
        J[:, i] = (forward_kinematics(q_plus) - forward_kinematics(q_minus)) / (2 * delta)
    return J


# ============================================================
# TASK 3: Define Waypoints (10 pts)
# ============================================================
def get_waypoints(block_world, bin_world):
    """
    Define the world-frame positions the gripper should visit.

    Parameters:
        block_world : [x, y, z] of block center in world frame
        bin_world   : [x, y, z] of bin center in world frame

    Returns:
        dict with keys: 'above_block', 'at_block', 'above_bin'
        Each value is a list [x, y, z] in world frame.
    """
    above_block = block_world.copy()
    at_block = block_world.copy()
    above_bin = bin_world.copy()
    
    above_block[2] = block_world[2] + 0.15
    at_block[2] = block_world[2] + 0.02
    above_bin[2] = bin_world[2] + 0.1
    
    return {'above_block':above_block,'at_block':at_block,'above_bin':above_bin}
    
    
#Extra credit
def get_stack_waypoints(block_world, stack_world):
    wp = get_waypoints(block_world, stack_world)

    travel_z = max(block_world[2], stack_world[2]) + 0.20
    wp["above_block"][2] = travel_z
    wp["above_bin"][2] = travel_z

    wp["at_block"] = [
        block_world[0],
        block_world[1],
        block_world[2] + 0.02,
    ]
    wp["at_stack"] = [
        stack_world[0],
        stack_world[1],
        stack_world[2] + 0.02,
    ]
    return wp

# ============================================================
# TASK 4: Gradient Descent IK (20 pts)
# ============================================================
def gradient_descent_ik(target_world, q_init, learning_rate, max_iters, tolerance):
    """
    Find joint angles that place the gripper at target_world.

    Parameters:
        target_world   : [x, y, z] desired position in world frame
        q_init         : starting joint angles (numpy array of 6)
        learning_rate  : step size (default 0.5)
        max_iters      : maximum number of joint updates
        tolerance      : converge when error < this (meters)

    Returns:
        q_solution : numpy array of 6 joint angles
        converged  : bool
        errors     : list of position error at each iteration
    """
    target_base = world_to_base(target_world)
    q = np.array(q_init, dtype=float, copy=True)
    errors = []

    for iters in range(max_iters + 1):
        error = target_base - forward_kinematics(q)
        error_norm = np.linalg.norm(error)
        errors.append(float(error_norm))

        if error_norm < tolerance:
            return q, True, errors

        if iters == max_iters:
            break

        J = compute_jacobian(q)
        q += learning_rate * (J.T @ error)

    return q, False, errors


# ============================================================
# TASK 5: Pick and Place Sequence (10 pts)
# ============================================================
def pick_and_place(arm, block_world, bin_world):
    wp = get_waypoints(block_world, bin_world)

    def go(target, q_start):
        q, ok, errs = gradient_descent_ik(target, q_start, 2, 2000, 1e-3)
        print(f"IK -> {target}: converged={ok}, final err={errs[-1]:.4f} m")
        total_iter = len(errs)
        fk_out = forward_kinematics(q)
        print(f"Joint angles -> {q}: , Forward Kinematics output -> {fk_out}, Total Iterations={total_iter}")
        arm.move_to(q)
        return q

    arm.move_to(HOME)
    arm.open_gripper(); arm.wait(1.0)

    q = go(wp['above_block'], np.array(HOME))
    q = go(wp['at_block'], q)
    arm.close_gripper(); arm.wait(1.5)
    q = go(wp['above_block'], q)
    q = go(wp['above_bin'], q)
    arm.open_gripper(); arm.wait(1.5)
    arm.move_to(HOME)


# ============================================================
# TASK 6: Extra Credit
# ============================================================
TASK = "block_stack"  # or "pick_and_place"


def stack_gripper(arm, closed):
    targets = (
        (0.30, 0.80, -0.58)
        if closed
        else (0.05, 0.00, -0.0523)
    )

    for finger in ("finger_1", "finger_2", "finger_middle"):
        for joint, target in enumerate(targets, start=1):
            motor = arm.robot.getDevice(f"{finger}_joint_{joint}")
            motor.setVelocity(0.4)
            motor.setPosition(target)

    arm.wait(3.0)


def block_stack(arm, robot):
    order = ["GRAY_BLOCK", "GREEN_BLOCK", "BLUE_BLOCK", "RED_BLOCK"]

    def get_node(name):
        node = robot.getFromDef(name)
        return node

    blocks = [get_node(name) for name in order]
    stack_zone = get_node("STACK_ZONE")

    stack_gripper(arm, False)
    arm.move_to(HOME)
    arm.wait(1.0)
    arm.set_speed(0.3)

    stack = list(stack_zone.getPosition())

    stack[2] = blocks[0].getPosition()[2]

    def go(target):
        q, ok, errors = gradient_descent_ik(
            target,
            arm.get_joint_positions(),
            0.5,
            15000,
            1e-3,
        )

        distance = np.max(np.abs(q - arm.get_joint_positions()))
        arm.move_to(q, wait_time=max(3.0, distance / 0.3 + 1.0))

    for name, node in zip(order, blocks):
        print(f"\nStacking {name}")

        block = list(node.getPosition())
        wp = get_stack_waypoints(block, stack)

        stack_gripper(arm, False)
        go(wp["above_block"])
        go(wp["at_block"])
        stack_gripper(arm, True)

        go(wp["above_block"])

  
        go(wp["above_bin"])
        go(wp["at_stack"])
        arm.wait(0.5)

        stack_gripper(arm, False)
        go(wp["above_bin"])
        arm.wait(1.0)

   
        stack[2] += 0.05
        print(f"{name} placed.")

    arm.set_speed(1.0)
    print("Stacking sequence finished.")


# ============================================================
# MAIN
# ============================================================
def main():
    global ROBOT_POS

    robot = Supervisor()
    arm = UR5eInterface(robot)
    ROBOT_POS = np.array(robot.getSelf().getPosition())

    if TASK == "block_stack":
        block_stack(arm, robot)

    elif TASK == "pick_and_place":
        block = list(robot.getFromDef("BLOCK").getPosition())
        bin_pos = list(robot.getFromDef("BIN").getPosition())
        pick_and_place(arm, block, bin_pos)

    else:
        raise ValueError(f"Unknown TASK: {TASK}")


if __name__ == "__main__":
    main()
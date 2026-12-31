# Same as solution/camera.py: nothing to write in this file.
"""Actions and camera paths for Matrix-Game 3.0 (steps 6 and 7). Needs only numpy.

Matrix-Game 3.0 takes two inputs for every video frame: a keyboard vector of 6 numbers
(W, S, A, D and two keys it does not use) and a mouse vector of 2 numbers (pitch, yaw). Its
code turns them into a camera path with fixed rules, in `compute_next_pose_from_action`
(utils/utils.py at commit 51913b2, linked in the README): W or S moves 12.35 units forward
or back per frame, A or D the same sideways, and a mouse value m turns the camera by
15 * m degrees per frame (values below 0.02 count as zero). Its interactive mode and its
benchmark actions use mouse values of 0.1, so 1.5 degrees per frame. The model is told
the path twice: as the actions, and as camera rays (Plücker embeddings) computed from
the poses.

`next_pose` repeats that rule without torch, so tests can check the paths I script.
`camera_to_world` repeats `get_extrinsics` (utils/cam_utils.py), which turns a pose into
a camera matrix, so `expected_image_motion` can work out which way the picture should
move for each command according to the model's own camera geometry.

A video of n chunks has 57 + 40 * (n - 1) frames: the first chunk makes 57 frames, each
later chunk 40 more.
"""

from __future__ import annotations

import numpy as np

WSAD_OFFSET = 12.35  # units per frame for one direction key
DIAGONAL_OFFSET = 8.73  # 12.35 / sqrt(2), when a forward and a side key are both held
MOUSE_SENSITIVITY = 15.0  # degrees per frame per unit of mouse
MOUSE_DEADZONE = 0.02
CAM = 0.1  # the mouse value of Matrix-Game's own interactive keys (I, K, J, L)
FIRST_CHUNK, CHUNK = 57, 40

# keyboard (W, S, A, D, unused, unused), mouse (pitch, yaw). The names follow the keys
# Matrix-Game's interactive mode prints: I up, K down, J left, L right (camera) and
# W, S, A, D (movement).
PRIMITIVES: dict[str, tuple[tuple[float, ...], tuple[float, float]]] = {
    "idle": ((0, 0, 0, 0, 0, 0), (0, 0)),
    "forward": ((1, 0, 0, 0, 0, 0), (0, 0)),
    "back": ((0, 1, 0, 0, 0, 0), (0, 0)),
    "strafe_left": ((0, 0, 1, 0, 0, 0), (0, 0)),
    "strafe_right": ((0, 0, 0, 1, 0, 0), (0, 0)),
    "turn_left": ((0, 0, 0, 0, 0, 0), (0, -CAM)),
    "turn_right": ((0, 0, 0, 0, 0, 0), (0, CAM)),
    "look_up": ((0, 0, 0, 0, 0, 0), (CAM, 0)),
    "look_down": ((0, 0, 0, 0, 0, 0), (-CAM, 0)),
}

# Which way the picture should move under each held command, judging by the command's
# name, in image coordinates (x to the right, y down). "u" and "v" are the mean optical
# flow across and down the image; "radial" is the mean flow away from the centre, positive
# when the picture grows outwards (moving forward) and negative when it shrinks.
EXPECTED_BY_NAME: dict[str, tuple[str, int]] = {
    "turn_right": ("u", -1),  # turning right moves the scene to the left
    "turn_left": ("u", +1),
    "strafe_right": ("u", -1),
    "strafe_left": ("u", +1),
    "look_up": ("v", +1),  # looking up moves the scene down the image
    "look_down": ("v", -1),
    "forward": ("radial", +1),
    "back": ("radial", -1),
}

# The memory test of step 6: look at the object, turn right 180 degrees (120 frames at
# 1.5 degrees), walk 48 frames away from it, turn right another 180 degrees to face it,
# and walk the same 48 frames back. The camera ends exactly where and how it started.
MEMORY_PATH: list[tuple[str, int]] = [
    ("idle", 8),
    ("turn_right", 120),
    ("forward", 48),
    ("turn_right", 120),
    ("forward", 48),
]


def num_frames(chunks: int) -> int:
    """Frames in a video of `chunks` chunks."""
    return FIRST_CHUNK + CHUNK * (chunks - 1)


def chunks_for(frames: int) -> int:
    """The fewest chunks whose video has at least `frames` frames."""
    if frames <= FIRST_CHUNK:
        return 1
    return 1 + -(-(frames - FIRST_CHUNK) // CHUNK)


def wrap_degrees(angle: float) -> float:
    """An angle in degrees, moved into (-180, 180]."""
    while angle > 180:
        angle -= 360
    while angle <= -180:
        angle += 360
    return angle


def next_pose(pose: np.ndarray, keyboard, mouse) -> np.ndarray:
    """The pose (x, y, z, pitch, yaw) one frame after `pose` under one frame's input.

    The same rule as Matrix-Game's `compute_next_pose_from_action`: the mouse turns the
    camera (with a dead zone), then the keys move it in the camera's own frame, using the
    average of the old and new yaw. Its yaw is kept in [-180, 180] (it lets 180 itself
    stay, as here). Angles are added in float32, as in their code (the mouse values are
    float32 tensors there), so a yaw that lands on 180 wraps the same way.
    """
    x, y, z = (float(v) for v in pose[:3])
    pitch, yaw = np.float32(pose[3]), np.float32(pose[4])
    w, s, a, d = (float(k) for k in keyboard[:4])
    mouse_pitch, mouse_yaw = np.float32(mouse[0]), np.float32(mouse[1])
    zero, gain = np.float32(0.0), np.float32(MOUSE_SENSITIVITY)
    d_pitch = gain * mouse_pitch if abs(mouse_pitch) >= MOUSE_DEADZONE else zero
    d_yaw = gain * mouse_yaw if abs(mouse_yaw) >= MOUSE_DEADZONE else zero
    new_pitch = pitch + d_pitch
    new_yaw = yaw + d_yaw
    while new_yaw > 180:
        new_yaw -= np.float32(360)
    while new_yaw < -180:
        new_yaw += np.float32(360)
    forward = WSAD_OFFSET if w > 0.5 and s < 0.5 else -WSAD_OFFSET if s > 0.5 and w < 0.5 else 0.0
    right = WSAD_OFFSET if d > 0.5 and a < 0.5 else -WSAD_OFFSET if a > 0.5 and d < 0.5 else 0.0
    if abs(forward) > 0.1 and abs(right) > 0.1:
        forward = np.sign(forward) * DIAGONAL_OFFSET
        right = np.sign(right) * DIAGONAL_OFFSET
    heading = np.deg2rad(float((yaw + new_yaw) / 2.0))
    dx = np.cos(heading) * forward - np.sin(heading) * right
    dy = np.sin(heading) * forward + np.cos(heading) * right
    return np.array([x + dx, y + dy, z, float(new_pitch), float(new_yaw)])


def integrate(keyboard: np.ndarray, mouse: np.ndarray) -> np.ndarray:
    """Poses (T, 5) for T frames of input; frame 0 is at the origin, looking along x.

    As in Matrix-Game, the input of frame t moves the camera from frame t to frame t + 1,
    so the last frame's input is not used. Poses are stored as float32, as theirs are, so
    a yaw of exactly 180 degrees wraps the same way.
    """
    poses = np.zeros((len(keyboard), 5), dtype=np.float32)
    for t in range(len(keyboard) - 1):
        poses[t + 1] = next_pose(poses[t], keyboard[t], mouse[t])
    return poses


def script(segments: list[tuple[str, int]], total: int | None = None):
    """Keyboard (T, 6) and mouse (T, 2) arrays that hold each named primitive for its
    number of frames, padded with "idle" up to `total` frames if given."""
    keys, mice = [], []
    for name, frames in segments:
        k, m = PRIMITIVES[name]
        keys += [k] * frames
        mice += [m] * frames
    if total is not None:
        if total < len(keys):
            raise ValueError(f"the script has {len(keys)} frames, more than {total}")
        k, m = PRIMITIVES["idle"]
        keys += [k] * (total - len(keys))
        mice += [m] * (total - len(mice))
    return np.array(keys, dtype=np.float32), np.array(mice, dtype=np.float32)


def segment_starts(segments: list[tuple[str, int]]) -> list[int]:
    """The frame at which each segment starts; the last entry is where the script ends."""
    starts = [0]
    for _, frames in segments:
        starts.append(starts[-1] + frames)
    return starts


def camera_to_world(pose) -> np.ndarray:
    """The 4 x 4 camera-to-world matrix Matrix-Game builds from a pose (get_extrinsics).

    Rotation: yaw about the world z axis, then pitch about y, then roll (always 0) about
    x, times a fixed matrix that maps the camera's axes (x right, y down, z forward in
    the image) onto the world's (z forward along x, x right along y, y down along -z).
    Positions are scaled by 0.01.
    """
    pitch, yaw = np.deg2rad(pose[3]), np.deg2rad(pose[4])
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    ry = np.array(
        [[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]]
    )
    r_init = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]])
    c2w = np.eye(4)
    c2w[:3, :3] = rz @ ry @ r_init
    c2w[:3, 3] = np.asarray(pose[:3], dtype=float) * 0.01
    return c2w


def project(point_world, pose, width: int = 1280, height: int = 704) -> np.ndarray:
    """Pixel (x, y) of a world point seen from `pose`, with Matrix-Game's intrinsics
    (get_intrinsics: a 90 degree field of view across both the width and the height)."""
    fx, fy = width / 2.0, height / 2.0  # width / (2 tan 45°), height / (2 tan 45°)
    w2c = np.linalg.inv(camera_to_world(pose))
    p = w2c @ np.append(np.asarray(point_world, dtype=float), 1.0)
    return np.array([fx * p[0] / p[2] + width / 2.0, fy * p[1] / p[2] + height / 2.0])


def expected_image_motion(name: str, frames: int = 4) -> np.ndarray:
    """Which way a point ahead of the camera moves in the image (dx, dy, in pixels) when
    `name` is held for `frames` frames, by Matrix-Game's camera geometry.

    The point sits 1 world unit ahead of the camera and a little to the side and above
    the centre, so sideways motion and forward motion both move it. This is the motion
    the camera path that the model is given implies; whether the model's pictures follow
    it is what step 7 measures.
    """
    keyboard, mouse = script([(name, frames + 1)])
    poses = integrate(keyboard, mouse)
    point = np.array([1.0, 0.2, 0.1])  # world: x ahead, y to the right, z up
    return project(point, poses[-1]) - project(point, poses[0])

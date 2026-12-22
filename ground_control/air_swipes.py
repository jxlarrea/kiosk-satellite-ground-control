"""Air Swipes: streaming directional hand-swipe detection for Compass navigation.

A kiosk watches its own 16x12 motion grid at idle cost and streams short 15 fps
640x480 JPEG bursts here only while local movement is active. Each kiosk socket
keeps its own ``AirSwipeSession`` so Online TSM-MobileNetV2's 10 causal temporal
shift buffers, 4-frame trajectory window and return-to-rest debt carry cleanly
from frame to frame:

- **Light**: single-stream FP32 Online TSM-MobileNetV2 on a face-anchored 4:3
  224x288 gesture window (cutting out dead ceiling on tilted desk tablets while
  keeping wide horizontal sweep room), paired with adaptive noise-floor gating,
  contrast-invariant swept-area kinematics and 1-step + 2-step ballistic
  centroid velocity checks that reject slow return-to-rest hand glides, small
  fidgets and high-contrast shirt graphics unconditionally.
- **Accurate**: runs the same face-anchored 4:3 224x288 stream at desk and
  medium range, and adds YOLOv10 hand localization plus a second 4:3 causal TSM
  stream zoomed up to 2x when the person or hand is far away (1.7 to 3 m).

When ``require_looking`` is on, SCRFD's 3D head yaw and pitch verify that
someone is facing the screen before a swipe commits, and tell the kiosk to
snooze burst streaming during continuous side-desk movement when nobody is
looking at the kiosk.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .engine import LEAN_CUDA, GpuThread, open_session, run_options, session_options

INPUT_H = 224
INPUT_W = 288
NUM_CLASSES = 27
SHIFT_SHAPES: tuple[tuple[int, int, int, int], ...] = tuple(
    (1, c, INPUT_H // st, INPUT_W // st)
    for c, st in zip((3, 4, 4, 8, 8, 8, 12, 12, 20, 20), (4, 8, 8, 16, 16, 16, 16, 16, 32, 32))
)

GRID_W = 16
GRID_H = 12
HIST_LEN = 5
WINDOW_LEN = 4
CONFIRM_STREAK = 2
QUIET_RESET_FRAMES = 4

MIN_GLOBAL_COOLDOWN_S = 0.48
MIN_SAME_DIR_GAP_S = 0.72
MIN_REVERSAL_GAP_S = 0.72
COMMITTED_DISPLACED_S = 3.20
UNCOMMITTED_DISPLACED_S = 1.20
RESET_SHIELD_S = 0.95
LOOKING_HOLD_S = 3.20
IDLE_RESET_S = 1.80
FAR_FACE_MAX_WIDTH = 0.085
FAR_HAND_MAX_SIZE = 0.10

# Allow slight head movement up to 32.5 degrees while swiping on a desk tablet
# while rejecting side-monitor posture (33.5 to 40 degrees) and turned-away heads.
SWIPE_YAW_MAX_DEG = 32.5
SWIPE_PITCH_MIN_DEG = -35.0
SWIPE_PITCH_MAX_DEG = 20.0
SWIPE_FACE_MIN_WIDTH = 0.045

DIR_NONE = 0
DIR_LEFT = 1
DIR_RIGHT = 2
DIR_UP = 3
DIR_DOWN = 4

# 20BN-Jester directional class indices (full-hand swipe + two-finger slide).
CLS_OTHER = 0
CLS_NO_GESTURE = 2
CLS_SLIDE_DOWN = 10
CLS_SLIDE_LEFT = 11
CLS_SLIDE_RIGHT = 12
CLS_SLIDE_UP = 13
CLS_SWIPE_DOWN = 15
CLS_SWIPE_LEFT = 16
CLS_SWIPE_RIGHT = 17
CLS_SWIPE_UP = 18

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

_GX = (np.arange(INPUT_W) * GRID_W) // INPUT_W
_GY = (np.arange(INPUT_H) * GRID_H) // INPUT_H
_PROJ_Y = np.zeros((GRID_H, INPUT_H), dtype=np.float32)
for _y in range(GRID_H):
    _idx = np.where(_GY == _y)[0]
    _PROJ_Y[_y, _idx] = 1.0 / len(_idx)
_PROJ_X = np.zeros((INPUT_W, GRID_W), dtype=np.float32)
for _x in range(GRID_W):
    _idx = np.where(_GX == _x)[0]
    _PROJ_X[_idx, _x] = 1.0 / len(_idx)
_GY_GRID, _GX_GRID = np.mgrid[0:GRID_H, 0:GRID_W].astype(np.float32)


def _dir_name(d: int) -> str:
    return {DIR_LEFT: "left", DIR_RIGHT: "right", DIR_UP: "up", DIR_DOWN: "down"}.get(d, "")


def _opposite_of(d: int) -> int:
    return {DIR_LEFT: DIR_RIGHT, DIR_RIGHT: DIR_LEFT, DIR_UP: DIR_DOWN, DIR_DOWN: DIR_UP}.get(d, DIR_NONE)


def _step_along(direction: int, sx: float, sy: float) -> float:
    if direction == DIR_LEFT:
        return sx
    if direction == DIR_RIGHT:
        return -sx
    if direction == DIR_UP:
        return -sy
    if direction == DIR_DOWN:
        return sy
    return 0.0


def _chord_along(direction: int, dx: float, dy: float) -> float:
    if direction == DIR_LEFT:
        return dx
    if direction == DIR_RIGHT:
        return -dx
    if direction == DIR_UP:
        return -dy
    if direction == DIR_DOWN:
        return dy
    return 0.0


def _r(v: float) -> float:
    return round(float(v), 4)


def swipe_facing(face: dict[str, Any]) -> bool:
    """Whether a face detected by SCRFD is looking toward the kiosk for air swipes."""
    box = face.get("box") or [0.0, 0.0, 0.0, 0.0]
    if float(box[2]) < SWIPE_FACE_MIN_WIDTH:
        return False
    if face.get("frontal") is True:
        return True
    yaw = face.get("yaw")
    pitch = face.get("pitch")
    if yaw is None or pitch is None:
        return False
    if not (float(yaw) <= SWIPE_YAW_MAX_DEG and SWIPE_PITCH_MIN_DEG <= float(pitch) <= SWIPE_PITCH_MAX_DEG):
        return False
    pts = face.get("points") or []
    if pts and not all(-0.02 <= p[0] <= 1.02 and -0.02 <= p[1] <= 1.02 for p in pts):
        return False
    return True


def prepare_rect_crop(
    rgb: np.ndarray,
    crop_u: float,
    crop_v: float,
    crop_scale: float,
    *,
    mirror: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Extract a 4:3 ROI from upright ``rgb``, resize to 224x288 (HxW) and
    return ``(nchw_fp32, luma_grid_12x16, norm_box_xywh)``."""
    h, w = rgb.shape[:2]
    max_ch = min(h, max(1, int(round(w * 3 / 4))))
    max_cw = min(w, max(1, int(round(max_ch * 4 / 3))))
    if crop_scale >= 0.999:
        cw, ch = max_cw, max_ch
    else:
        cw = max(min(max_cw, 84), min(max_cw, int(round(crop_scale * max_cw))))
        ch = max(min(max_ch, 64), min(max_ch, int(round(crop_scale * max_ch))))
    ux0 = max(0, min(w - cw, int(round(crop_u * w - cw * 0.5))))
    uy0 = max(0, min(h - ch, int(round(crop_v * h - ch * 0.5))))
    sub = rgb[uy0:uy0 + ch, ux0:ux0 + cw]
    if not mirror:
        sub = sub[:, ::-1]
    patch = (sub if sub.shape[0] == INPUT_H and sub.shape[1] == INPUT_W
             else np.asarray(Image.fromarray(sub).resize((INPUT_W, INPUT_H), Image.BILINEAR)))
    pf = patch.astype(np.float32)
    luma = 0.299 * pf[:, :, 0] + 0.587 * pf[:, :, 1] + 0.114 * pf[:, :, 2]
    grid = _PROJ_Y @ luma @ _PROJ_X
    x = ((pf.transpose(2, 0, 1) * (1.0 / 255.0)) - _MEAN) / _STD
    box = [_r(ux0 / w), _r(uy0 / h), _r(cw / w), _r(ch / h)]
    return np.ascontiguousarray(x[None], np.float32), grid, box


def _shifted_sad(prev_g: np.ndarray, curr_g: np.ndarray, dx: int, dy: int) -> float:
    y0 = max(0, -dy)
    y1 = GRID_H - max(0, dy)
    x0 = max(0, -dx)
    x1 = GRID_W - max(0, dx)
    return float(np.abs(curr_g[y0 + dy:y1 + dy, x0 + dx:x1 + dx] - prev_g[y0:y1, x0:x1]).mean())


def compute_grid_metrics(prev_g: np.ndarray, curr_g: np.ndarray) -> tuple[float, float, float, float, float]:
    """Contrast-invariant swept-area kinematics and shifted-grid optical flow.

    Subtracting an adaptive noise gate derived from the per-frame median cell diff
    rejects high-ISO low-light sensor grain, while saturating per-cell weights to
    ``[0, 1]`` measures the true swept silhouette area ``(hand_size * speed * dt)``
    independently of background or shirt-graphic contrast.
    """
    diff = np.abs(curr_g - prev_g)
    med = float(np.median(diff))
    gate = max(4.8, 3.2 * med)
    excess = np.maximum(0.0, diff - gate)
    w = np.minimum(excess / 5.5, 1.0)
    area = float(w.sum())
    if area >= 3.2:
        cx = float((w * _GX_GRID).sum() / area)
        cy = float((w * _GY_GRID).sum() / area)
        cg_c = prev_g + np.clip(curr_g - prev_g, -20.0, 20.0)
        vx1 = _shifted_sad(prev_g, cg_c, -1, 0) - _shifted_sad(prev_g, cg_c, 1, 0)
        vx2 = _shifted_sad(prev_g, cg_c, -2, 0) - _shifted_sad(prev_g, cg_c, 2, 0)
        vy1 = _shifted_sad(prev_g, cg_c, 0, -1) - _shifted_sad(prev_g, cg_c, 0, 1)
        vy2 = _shifted_sad(prev_g, cg_c, 0, -2) - _shifted_sad(prev_g, cg_c, 0, 2)
        vx = vx1 if abs(vx1) >= abs(vx2) * 0.75 else vx2
        vy = vy1 if abs(vy1) >= abs(vy2) * 0.75 else vy2
    else:
        cx, cy, vx, vy = -1.0, -1.0, 0.0, 0.0
    return vx, vy, area, cx, cy


class AirSwipeModel:
    """Online TSM-MobileNetV2 (FP32, 224x288, 10 causal temporal shift buffers)."""

    def __init__(self, path: Path, threads: int, use_cuda: bool, gpu: GpuThread,
                 keep_memory: bool = False, openvino: Any = None) -> None:
        self._gpu = gpu
        self._ov = openvino.model(path, shapes=1) if openvino is not None else None
        if self._ov is not None:
            self.session = None
            self.on_gpu = getattr(self._ov, "on_gpu", True)
            self._inputs = list(self._ov.inputs)
            if self._ov.outputs != 11 or len(self._inputs) != 11:
                raise ValueError(f"{path.name} is not an Online TSM air-swipe model")
        else:
            so = session_options(threads)
            so.log_severity_level = 3
            self.session = gpu(open_session, path, so, use_cuda, LEAN_CUDA)
            self.on_gpu = self.session.get_providers()[0] == "CUDAExecutionProvider"
            self._inputs = [i.name for i in self.session.get_inputs()]
            if len(self.session.get_outputs()) != 11 or len(self._inputs) != 11:
                raise ValueError(f"{path.name} is not an Online TSM air-swipe model")
            self._after_run = run_options(self.on_gpu and not keep_memory)

    @staticmethod
    def zero_shifts() -> list[np.ndarray]:
        return [np.zeros(shape, dtype=np.float32) for shape in SHIFT_SHAPES]

    def step(self, x: np.ndarray, shifts: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Run one causal step on ``x`` ``[1, 3, 224, 288]`` and ``shifts``, returning ``(logits_27, next_shifts)``."""
        feeds = {self._inputs[0]: x}
        for i in range(10):
            feeds[self._inputs[1 + i]] = shifts[i]
        if self._ov is not None:
            outs = self._gpu(self._ov.run, feeds)
        else:
            outs = self._gpu(self.session.run, None, feeds, self._after_run)
        return outs[0][0], outs[1:]


@dataclass
class SwipeStep:
    """Result of one air-swipe frame on Ground Control."""
    direction: str | None
    faces: list[dict[str, Any]] | None
    hand: dict[str, Any] | None
    crops: list[list[float]]
    snooze: bool
    ms: dict[str, float]


@dataclass
class _StreamEval:
    cand: dict[str, Any] | None
    raw: dict[int, float]
    env: dict[int, float]
    area: float
    peak_area: float
    dx: float
    dy: float
    traj_dir: int
    best_dir: int
    cur_step_x: float
    cur_step_y: float
    steps_1: dict[int, float]
    steps_2: dict[int, float]
    quiet_settled: bool
    box: list[float]


class _CausalStream:
    """One causal TSM + swept-area ballistic trajectory stream for a locked 4:3 gesture window."""

    def __init__(self, crop: tuple[float, float, float]) -> None:
        self.crop = crop
        self.shifts = AirSwipeModel.zero_shifts()
        self.primed = False
        self.prev_grid: np.ndarray | None = None
        self.env_dirs = [0.0] * 5
        self.hist_cx = [-1.0] * HIST_LEN
        self.hist_cy = [-1.0] * HIST_LEN
        self.hist_area = [0.0] * HIST_LEN
        self.hist_svx = [0.0] * HIST_LEN
        self.hist_svy = [0.0] * HIST_LEN
        self.hist_count = 0
        self.hist_write = 0
        self.smooth_vx = 0.0
        self.smooth_vy = 0.0
        self.streak_dir = DIR_NONE
        self.streak_count = 0
        self.quiet_streak = 0

    def reset_burst(self, crop: tuple[float, float, float]) -> None:
        if any(abs(a - b) > 0.14 for a, b in zip(self.crop, crop)):
            self.shifts = AirSwipeModel.zero_shifts()
            self.primed = False
            self.prev_grid = None
        self.crop = crop
        self._reset_motion()
        self.quiet_streak = 0

    def _reset_motion(self) -> None:
        self.env_dirs = [0.0] * 5
        self.hist_count = 0
        self.hist_write = 0
        self.smooth_vx = 0.0
        self.smooth_vy = 0.0
        self.streak_dir = DIR_NONE
        self.streak_count = 0

    def clear_after_commit(self) -> None:
        self.env_dirs = [0.0] * 5
        self.streak_dir = DIR_NONE
        self.streak_count = 0

    def prime(self, model: AirSwipeModel, rgb: np.ndarray, *, mirror: bool) -> list[float]:
        x, grid, box = prepare_rect_crop(rgb, *self.crop, mirror=mirror)
        passes = 1 if self.primed else 2
        for _ in range(passes):
            _, self.shifts = model.step(x, self.shifts)
        self.primed = True
        self.prev_grid = grid
        return box

    def evaluate(
        self,
        model: AirSwipeModel,
        rgb: np.ndarray,
        *,
        mirror: bool,
        sensitivity: int,
    ) -> _StreamEval:
        x, grid, box = prepare_rect_crop(rgb, *self.crop, mirror=mirror)
        if not self.primed:
            for _ in range(2):
                _, self.shifts = model.step(x, self.shifts)
            self.primed = True
        prev_g = self.prev_grid if self.prev_grid is not None else grid
        self.prev_grid = grid
        logits, self.shifts = model.step(x, self.shifts)

        vx, vy, area, cx, cy = compute_grid_metrics(prev_g, grid)
        if area < 2.2:
            self.quiet_streak += 1
        else:
            self.quiet_streak = 0

        self.smooth_vx = 0.40 * self.smooth_vx + 0.60 * vx
        self.smooth_vy = 0.40 * self.smooth_vy + 0.60 * vy

        self.hist_cx[self.hist_write] = cx
        self.hist_cy[self.hist_write] = cy
        self.hist_area[self.hist_write] = area
        self.hist_svx[self.hist_write] = self.smooth_vx
        self.hist_svy[self.hist_write] = self.smooth_vy
        self.hist_write = (self.hist_write + 1) % HIST_LEN
        if self.hist_count < HIST_LEN:
            self.hist_count += 1

        e = np.exp(np.clip(logits - logits.max(), -40.0, 0.0))
        probs = e / e.sum()
        raw = {
            DIR_LEFT: float(probs[CLS_SWIPE_LEFT] + probs[CLS_SLIDE_LEFT]),
            DIR_RIGHT: float(probs[CLS_SWIPE_RIGHT] + probs[CLS_SLIDE_RIGHT]),
            DIR_UP: float(probs[CLS_SWIPE_UP] + probs[CLS_SLIDE_UP]),
            DIR_DOWN: float(probs[CLS_SWIPE_DOWN] + probs[CLS_SLIDE_DOWN]),
        }
        p_idle = float(probs[CLS_OTHER] + probs[CLS_NO_GESTURE])
        for d in (DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN):
            self.env_dirs[d] = max(0.72 * self.env_dirs[d], raw[d])

        win = min(self.hist_count, WINDOW_LEN)
        areas_win: list[float] = []
        peak_pos_vx = peak_neg_vx = peak_pos_vy = peak_neg_vy = 0.0
        pts_x: list[float] = []
        pts_y: list[float] = []
        max_pos_x = max_neg_x = max_pos_y = max_neg_y = 0.0
        max_2pos_x = max_2neg_x = max_2pos_y = max_2neg_y = 0.0
        prev_vx = prev_vy = prev2_vx = prev2_vy = -1.0
        cur_step_x = cur_step_y = 0.0
        for k in range(win):
            idx = (self.hist_write - win + k + HIST_LEN) % HIST_LEN
            areas_win.append(self.hist_area[idx])
            svx_k = self.hist_svx[idx]
            svy_k = self.hist_svy[idx]
            if svx_k > peak_pos_vx:
                peak_pos_vx = svx_k
            if -svx_k > peak_neg_vx:
                peak_neg_vx = -svx_k
            if svy_k > peak_pos_vy:
                peak_pos_vy = svy_k
            if -svy_k > peak_neg_vy:
                peak_neg_vy = -svy_k
            if self.hist_cx[idx] >= 0.0:
                pts_x.append(self.hist_cx[idx])
                pts_y.append(self.hist_cy[idx])
                if prev_vx >= 0.0:
                    sx = self.hist_cx[idx] - prev_vx
                    sy = self.hist_cy[idx] - prev_vy
                    if k == win - 1:
                        cur_step_x, cur_step_y = sx, sy
                    if sx > max_pos_x:
                        max_pos_x = sx
                    if -sx > max_neg_x:
                        max_neg_x = -sx
                    if sy > max_pos_y:
                        max_pos_y = sy
                    if -sy > max_neg_y:
                        max_neg_y = -sy
                if prev2_vx >= 0.0:
                    s2x = self.hist_cx[idx] - prev2_vx
                    s2y = self.hist_cy[idx] - prev2_vy
                    if s2x > max_2pos_x:
                        max_2pos_x = s2x
                    if -s2x > max_2neg_x:
                        max_2neg_x = -s2x
                    if s2y > max_2pos_y:
                        max_2pos_y = s2y
                    if -s2y > max_2neg_y:
                        max_2neg_y = -s2y
                prev2_vx, prev2_vy = prev_vx, prev_vy
                prev_vx, prev_vy = self.hist_cx[idx], self.hist_cy[idx]
            else:
                prev2_vx = prev2_vy = prev_vx = prev_vy = -1.0

        areas_sorted = sorted(areas_win, reverse=True)
        peak_area = areas_sorted[0] if areas_sorted else 0.0
        second_area = areas_sorted[1] if len(areas_sorted) >= 2 else 0.0
        dx = (pts_x[-1] - pts_x[0]) if len(pts_x) >= 2 else 0.0
        dy = (pts_y[-1] - pts_y[0]) if len(pts_y) >= 2 else 0.0
        env = {d: self.env_dirs[d] for d in (DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN)}
        steps_1 = {
            DIR_LEFT: max_pos_x,
            DIR_RIGHT: max_neg_x,
            DIR_UP: max_neg_y,
            DIR_DOWN: max_pos_y,
        }
        steps_2 = {
            DIR_LEFT: max_2pos_x,
            DIR_RIGHT: max_2neg_x,
            DIR_UP: max_2neg_y,
            DIR_DOWN: max_2pos_y,
        }
        best_dir = max((DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN), key=lambda d: self.env_dirs[d])
        best_prob = self.env_dirs[best_dir]

        traj_dir = DIR_NONE
        if abs(dx) >= 1.8 or abs(dy) >= 1.8:
            if abs(dx) >= abs(dy) * 1.25:
                traj_dir = DIR_LEFT if dx > 0 else DIR_RIGHT
            elif abs(dy) >= abs(dx) * 1.15:
                traj_dir = DIR_DOWN if dy > 0 else DIR_UP

        if self.quiet_streak >= QUIET_RESET_FRAMES:
            self._reset_motion()
            return _StreamEval(
                None, raw, env, area, peak_area, dx, dy, traj_dir, best_dir,
                cur_step_x, cur_step_y, steps_1, steps_2, True, box,
            )

        sens = max(1, min(100, sensitivity))
        t_sens = (sens - 1) / 99.0
        min_prob = 0.68 - t_sens * 0.20
        min_area_h = 11.1 - t_sens * 1.8
        min_area_up = 12.1 - t_sens * 1.8
        min_area_dn = 11.5 - t_sens * 1.8
        min_step_h = 1.44 - t_sens * 0.20
        min_2step_h = 2.24 - t_sens * 0.28
        min_step_up = 1.44 - t_sens * 0.22
        min_2step_up = 2.68 - t_sens * 0.28
        min_step_dn = 1.44 - t_sens * 0.22
        min_2step_dn = 2.56 - t_sens * 0.32
        if self.crop[2] < 0.66:
            min_area_h *= 0.92
            min_area_up *= 0.92
            min_area_dn *= 0.92

        cand_dir = best_dir
        cand_prob = best_prob
        if traj_dir != DIR_NONE and cand_dir != traj_dir:
            if self.env_dirs[traj_dir] >= min_prob * 0.75:
                cand_dir = traj_dir
                cand_prob = self.env_dirs[traj_dir]
            else:
                self.streak_count = 0
                return _StreamEval(
                    None, raw, env, area, peak_area, dx, dy, traj_dir, best_dir,
                    cur_step_x, cur_step_y, steps_1, steps_2, False, box,
                )

        horiz_ratio = 1.55 if dy > 0.55 else 0.90
        if cand_dir == DIR_LEFT:
            traj_ok = (dx >= 1.60 and peak_pos_vx >= 0.14 and abs(dx) >= abs(dy) * horiz_ratio
                       and max_pos_x >= min_step_h and max_2pos_x >= min_2step_h)
            req_area, req_st, req_2st = min_area_h, min_step_h, min_2step_h
            p_step, p_2step = max_pos_x, max_2pos_x
        elif cand_dir == DIR_RIGHT:
            traj_ok = (dx <= -1.60 and peak_neg_vx >= 0.14 and abs(dx) >= abs(dy) * horiz_ratio
                       and max_neg_x >= min_step_h and max_2neg_x >= min_2step_h)
            req_area, req_st, req_2st = min_area_h, min_step_h, min_2step_h
            p_step, p_2step = max_neg_x, max_2neg_x
        elif cand_dir == DIR_DOWN:
            traj_ok = (dy >= 1.60 and peak_pos_vy >= 0.12 and abs(dy) >= abs(dx) * 0.88
                       and max_pos_y >= min_step_dn and max_2pos_y >= min_2step_dn)
            req_area, req_st, req_2st = min_area_dn, min_step_dn, min_2step_dn
            p_step, p_2step = max_pos_y, max_2pos_y
        elif cand_dir == DIR_UP:
            traj_ok = (dy <= -1.60 and peak_neg_vy >= 0.12 and abs(dy) >= abs(dx) * 0.88
                       and max_neg_y >= min_step_up and max_2neg_y >= min_2step_up)
            req_area, req_st, req_2st = min_area_up, min_step_up, min_2step_up
            p_step, p_2step = max_neg_y, max_2neg_y
        else:
            traj_ok = False
            req_area = req_st = req_2st = 99.0
            p_step = p_2step = 0.0

        if not traj_ok or peak_area < req_area or second_area < req_area * 0.60:
            self.streak_count = 0
            return _StreamEval(
                None, raw, env, area, peak_area, dx, dy, traj_dir, best_dir,
                cur_step_x, cur_step_y, steps_1, steps_2, False, box,
            )

        fast_snap = (
            raw[cand_dir] >= max(0.86, min_prob + 0.16)
            and p_idle <= 0.06
            and p_step >= req_st * 1.04
            and p_2step >= req_2st * 1.14
            and peak_area >= req_area * 1.12
        )
        cand = {
            "dir": cand_dir,
            "prob": cand_prob,
            "p_idle": p_idle,
            "min_prob": min_prob,
            "req_area": req_area,
            "peak_area": peak_area,
            "req_step": req_st,
            "req_2step": req_2st,
            "dx": dx,
            "dy": dy,
            "peak_step": p_step,
            "peak_2step": p_2step,
            "fast_snap": fast_snap,
        }
        return _StreamEval(
            cand, raw, env, area, peak_area, dx, dy, traj_dir, best_dir,
            cur_step_x, cur_step_y, steps_1, steps_2, False, box,
        )


def choose_crops(
    face_box: list[float] | None,
    hand_box: list[float] | None,
    *,
    accurate: bool,
) -> list[tuple[float, float, float]]:
    """Select a face-anchored 4:3 gesture window (cutting out dead ceiling on tilted
    desk tablets while preserving wide horizontal sweep room), and add a second
    zoomed 4:3 window in Accurate mode when the person or hand is far away."""
    if face_box is not None:
        fx, fy, fw, fh = face_box
        fcx, fcy = fx + fw * 0.5, fy + fh * 0.5
        base_scale = max(0.68, min(1.0, fw * 5.6))
        base_cu = max(0.26, min(0.74, 0.5 + 0.35 * (fcx - 0.5)))
        base_cv = max(0.22, min(0.88, fcy + fw * 1.15))
        base = (base_cu, base_cv, base_scale)
        if not accurate or fw >= FAR_FACE_MAX_WIDTH:
            return [base]
        z_scale = max(0.46, min(0.64, fw * 7.6))
        z_cu = max(0.12, min(0.88, fcx))
        z_cv = max(0.15, min(0.88, fcy + fw * 1.2))
        return [base, (z_cu, z_cv, z_scale)]
    base = (0.5, 0.5, 1.0)
    if accurate and hand_box is not None:
        hx, hy, hw, hh = hand_box
        h_size = max(hw, hh)
        if h_size < FAR_HAND_MAX_SIZE:
            z_scale = max(0.46, min(0.72, h_size * 6.8))
            z_cu = max(0.10, min(0.90, hx + hw * 0.5))
            z_cv = max(0.12, min(0.88, hy + hh * 0.5 - hh * 0.45))
            return [base, (z_cu, z_cv, z_scale)]
    return [base]


class AirSwipeSession:
    """Stateful per-kiosk air-swipe processor for one ``/api/vision`` connection."""

    def __init__(
        self,
        model: AirSwipeModel,
        *,
        accurate: bool,
        face_fn: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
        hand_fn: Callable[[np.ndarray], dict[str, Any] | None] | None = None,
    ) -> None:
        self.model = model
        self.accurate = accurate
        self._face_fn = face_fn
        self._hand_fn = hand_fn if accurate else None

        self._streams: list[_CausalStream] = [_CausalStream((0.5, 0.5, 1.0))]
        self._burst_frames = 0
        self._hand_locked = False
        self._last_step_at = 0.0

        self.looking_until = 0.0
        self._last_gaze_check_at = 0.0
        self._face_box: list[float] | None = None
        self._face_at = 0.0
        self._hand_box: list[float] | None = None
        self._hand_at = 0.0
        self._last_grabbing_at = 0.0

        self._last_commit_at = 0.0
        self._last_commit_dir = DIR_NONE
        self._latched_dir = DIR_NONE
        self._latched_rearmed = True
        self._rearm_low_streak = 0

        # Two-state physical hand displacement tracker (NEUTRAL vs DISPLACED) + reset shield:
        # Tracks both committed swipes and missed primary swipe attempts so neither slower
        # return-to-rest palm glides nor brisk hand-position resets after a missed or
        # end-of-arm-reversed swipe can fire an opposite-direction false swipe.
        self._disp_dir = DIR_NONE
        self._disp_committed = False
        self._disp_at = 0.0
        self._disp_until = 0.0
        self._disp_area = 0.0
        self._disp_step = 0.0
        self._disp_2step = 0.0
        self._disp_chord = 0.0
        self._return_travel = 0.0
        self._return_peak_step = 0.0
        self._return_peak_2step = 0.0
        self._return_peak_area = 0.0
        self._absorbing_ret_dir = DIR_NONE
        self._absorbing_until = 0.0
        self._shield_dir = DIR_NONE
        self._shield_until = 0.0
        self._shield_ref_step = 0.0
        self._shield_ref_2step = 0.0
        self._shield_ref_area = 0.0

    def note_faces(self, faces: list[dict[str, Any]] | None, now: float) -> bool:
        """Update gaze hold and person framing from an SCRFD result. Returns whether someone is looking."""
        self._last_gaze_check_at = now
        if faces:
            self._face_box = list(faces[0]["box"])
            self._face_at = now
            if any(swipe_facing(f) for f in faces):
                self.looking_until = now + LOOKING_HOLD_S
                return True
            self.looking_until = 0.0
            return False
        if self.looking_until > now + 0.45:
            self.looking_until = now + 0.45
        return now < self.looking_until

    def note_hand(self, hand: dict[str, Any] | None, now: float, *, from_burst: bool = False) -> None:
        if not hand or not hand.get("box"):
            return
        gesture = hand.get("gesture")
        if gesture in ("grabbing", "fist") and float(hand.get("score") or 0.0) >= 0.45:
            self._last_grabbing_at = now
            if not from_burst:
                return
        if from_burst or self._last_step_at <= 0.0 or (now - self._last_step_at) > 0.65:
            self._hand_box = list(hand["box"])
            self._hand_at = now
            self._hand_locked = True

    def _needs_hand_locator(self, now: float) -> bool:
        return self._face_box is None or (now - self._face_at) > 10.0

    def _wanted_crops(self, now: float) -> list[tuple[float, float, float]]:
        face_box = self._face_box if (now - self._face_at <= 10.0) else None
        hand_box = self._hand_box if (self.accurate and now - self._hand_at <= 2.5) else None
        return choose_crops(face_box, hand_box, accurate=self.accurate)

    def _sync_streams(self, now: float) -> None:
        wanted = self._wanted_crops(now)
        while len(self._streams) < len(wanted):
            self._streams.append(_CausalStream(wanted[len(self._streams)]))
        if len(self._streams) > len(wanted):
            self._streams = self._streams[:len(wanted)]
        for st, crop in zip(self._streams, wanted):
            st.reset_burst(crop)

    def step(
        self,
        rgb: np.ndarray,
        *,
        now: float | None = None,
        burst_start: bool = False,
        prewake: bool = False,
        mirror: bool = True,
        sensitivity: int = 50,
        require_looking: bool = True,
    ) -> SwipeStep:
        now = time.time() if now is None else now
        idle_gap = self._last_step_at > 0.0 and (now - self._last_step_at) > IDLE_RESET_S
        prev_step_at = self._last_step_at
        self._last_step_at = now
        # Only reset motion trajectory on burst_start when the stream has actually been
        # quiet for >0.55 s so rapid back-to-back swipes never chop the 4-frame window.
        new_burst = idle_gap or (burst_start and (prev_step_at <= 0.0 or (now - prev_step_at) > 0.55))

        ms: dict[str, float] = {}
        faces: list[dict[str, Any]] | None = None
        hand: dict[str, Any] | None = None

        if idle_gap:
            self._disp_dir = DIR_NONE
            self._return_travel = 0.0
            self._return_peak_step = 0.0
            self._return_peak_2step = 0.0
            self._return_peak_area = 0.0
            self._absorbing_ret_dir = DIR_NONE
            self._shield_dir = DIR_NONE
        elif new_burst and self._disp_dir != DIR_NONE and (
            now >= self._disp_until or not self._disp_committed or self._return_travel >= 0.80
        ):
            self._disp_dir = DIR_NONE
            self._return_travel = 0.0
            self._return_peak_step = 0.0
            self._return_peak_2step = 0.0
            self._return_peak_area = 0.0

        if new_burst:
            self._burst_frames = 0
            self._hand_locked = False
            self._latched_rearmed = True
            self._rearm_low_streak = 0
            need_face = (
                self._face_fn is not None
                and ((require_looking and now >= self.looking_until - 0.8) or (now - self._face_at > 4.0))
            )
            if need_face:
                tf = time.perf_counter()
                faces = self._face_fn(rgb)
                ms["face"] = round((time.perf_counter() - tf) * 1000, 1)
                looking = self.note_faces(faces, now)
                if require_looking and not looking and faces:
                    return SwipeStep(None, faces, None, [], True, ms)

        if (
            self.accurate
            and self._hand_fn is not None
            and not prewake
            and self._needs_hand_locator(now)
            and (new_burst or (not self._hand_locked and self._burst_frames in (0, 2)))
        ):
            th = time.perf_counter()
            hand = self._hand_fn(rgb)
            ms["hand_box"] = round((time.perf_counter() - th) * 1000, 1)
            self.note_hand(hand, now, from_burst=True)
            if not new_burst and hand and hand.get("box"):
                self._sync_streams(now)

        if new_burst:
            self._sync_streams(now)

        ts = time.perf_counter()
        if prewake:
            if new_burst:
                crops = [st.prime(self.model, rgb, mirror=mirror) for st in self._streams]
                ms["swipes"] = round((time.perf_counter() - ts) * 1000, 1)
            else:
                crops = [[0.0, 0.0, 1.0, 1.0]]
                ms["swipes"] = 0.0
            return SwipeStep(None, faces, hand, crops, False, ms)

        self._burst_frames += 1
        evals = [st.evaluate(self.model, rgb, mirror=mirror, sensitivity=sensitivity) for st in self._streams]
        crops = [ev.box for ev in evals]
        ms["swipes"] = round((time.perf_counter() - ts) * 1000, 1)

        all_settled = all(ev.quiet_settled for ev in evals)
        max_area = max(ev.area for ev in evals)

        if self._absorbing_ret_dir != DIR_NONE:
            best_abs_along = max(
                _step_along(self._absorbing_ret_dir, ev.cur_step_x, ev.cur_step_y) for ev in evals
            )
            if all_settled or now >= self._absorbing_until:
                self._absorbing_ret_dir = DIR_NONE
            elif max_area >= 3.2 and best_abs_along >= 0.15:
                self._absorbing_until = max(self._absorbing_until, now + 0.28)

        if self._disp_dir != DIR_NONE:
            ret_dir = _opposite_of(self._disp_dir)
            min_wait = 0.24 if self._disp_committed else 0.10
            if now >= self._disp_until:
                self._disp_dir = DIR_NONE
                self._return_travel = 0.0
                self._return_peak_step = 0.0
                self._return_peak_2step = 0.0
                self._return_peak_area = 0.0
            elif (now - self._disp_at) >= min_wait:
                best_along = max(_step_along(ret_dir, ev.cur_step_x, ev.cur_step_y) for ev in evals)
                if max_area >= 3.2 and best_along >= 0.18:
                    self._return_travel += best_along
                    self._return_peak_step = max(
                        self._return_peak_step, max(ev.steps_1[ret_dir] for ev in evals)
                    )
                    self._return_peak_2step = max(
                        self._return_peak_2step, max(ev.steps_2[ret_dir] for ev in evals)
                    )
                    self._return_peak_area = max(
                        self._return_peak_area, max(ev.peak_area for ev in evals)
                    )
                    self._absorbing_ret_dir = ret_dir
                    self._absorbing_until = max(self._absorbing_until, now + 0.30)
                elif self._return_travel >= 0.95 and (max_area < 3.5 or best_along <= -0.15):
                    if (
                        self._disp_committed
                        and self._return_peak_2step >= max(2.05, self._disp_2step * 0.82)
                        and self._return_peak_area >= max(9.5, self._disp_area * 0.78)
                    ):
                        self._shield_dir = self._disp_dir
                        self._shield_until = now + RESET_SHIELD_S
                        self._shield_ref_step = self._return_peak_step
                        self._shield_ref_2step = self._return_peak_2step
                        self._shield_ref_area = self._return_peak_area
                    self._absorbing_ret_dir = ret_dir
                    self._absorbing_until = max(self._absorbing_until, now + 0.28)
                    self._disp_dir = DIR_NONE
                    self._return_travel = 0.0
                    self._return_peak_step = 0.0
                    self._return_peak_2step = 0.0
                    self._return_peak_area = 0.0

        if all_settled:
            self._latched_rearmed = True
            self._rearm_low_streak = 0
            wanted = self._wanted_crops(now)
            if len(wanted) != len(self._streams) or any(
                any(abs(a - b) > 0.08 for a, b in zip(st.crop, wc))
                for st, wc in zip(self._streams, wanted)
            ):
                self._sync_streams(now)

        sens = max(1, min(100, sensitivity))
        min_area_h = 11.1 - ((sens - 1) / 99.0) * 1.8

        if not self._latched_rearmed and self._latched_dir != DIR_NONE:
            max_raw = max(ev.raw.get(self._latched_dir, 0.0) for ev in evals)
            opp_dir = _opposite_of(self._latched_dir)
            opp_step = any(_step_along(opp_dir, ev.cur_step_x, ev.cur_step_y) > 0.20 for ev in evals)
            if max_raw < 0.20 and (max_area < min_area_h * 0.60 or opp_step):
                self._rearm_low_streak += 1
                if self._rearm_low_streak >= 2:
                    self._latched_rearmed = True
            else:
                self._rearm_low_streak = 0

        if not all_settled:
            lead_ev = max(evals, key=lambda item: item.peak_area)
            u_dir = lead_ev.traj_dir if lead_ev.traj_dir != DIR_NONE else lead_ev.best_dir
            u_forward = _step_along(u_dir, lead_ev.cur_step_x, lead_ev.cur_step_y)
            since_last = (now - self._last_commit_at) if self._last_commit_at > 0.0 else 99.0
            if (
                self._disp_dir == DIR_NONE
                and u_dir != DIR_NONE
                and u_dir != self._absorbing_ret_dir
                and since_last >= 0.45
                and lead_ev.area >= 5.0
                and u_forward >= 0.35
            ):
                u_s1 = lead_ev.steps_1[u_dir]
                u_s2 = lead_ev.steps_2[u_dir]
                u_ch = _chord_along(u_dir, lead_ev.dx, lead_ev.dy)
                tsm_backed = (
                    lead_ev.env[u_dir] >= 0.48
                    and lead_ev.raw[u_dir] >= 0.30
                    and lead_ev.peak_area >= 7.5
                    and u_ch >= 1.45
                    and u_s1 >= 1.00
                    and u_s2 >= 1.55
                )
                kin_backed = (
                    lead_ev.traj_dir == u_dir
                    and lead_ev.peak_area >= 8.8
                    and u_ch >= 1.75
                    and u_s1 >= 1.18
                    and u_s2 >= 1.85
                    and (
                        (u_dir in (DIR_LEFT, DIR_RIGHT) and abs(lead_ev.dx) >= abs(lead_ev.dy) * 1.35)
                        or (u_dir in (DIR_UP, DIR_DOWN) and abs(lead_ev.dy) >= abs(lead_ev.dx) * 1.25)
                    )
                )
                if (tsm_backed or kin_backed) and not (u_dir == self._shield_dir and now < self._shield_until):
                    self._disp_dir = u_dir
                    self._disp_committed = False
                    self._disp_at = now
                    self._disp_until = now + UNCOMMITTED_DISPLACED_S
                    self._disp_area = lead_ev.peak_area
                    self._disp_step = u_s1
                    self._disp_2step = u_s2
                    self._disp_chord = u_ch
                    self._return_travel = 0.0
                    self._return_peak_step = 0.0
                    self._return_peak_2step = 0.0
                    self._return_peak_area = 0.0
            elif (
                self._disp_dir != DIR_NONE
                and not self._disp_committed
                and u_dir == self._disp_dir
                and lead_ev.area >= 4.5
                and u_forward >= 0.20
            ):
                self._disp_at = now
                self._disp_until = now + UNCOMMITTED_DISPLACED_S
                self._disp_area = max(self._disp_area, lead_ev.peak_area)
                self._disp_step = max(self._disp_step, lead_ev.steps_1[self._disp_dir])
                self._disp_2step = max(self._disp_2step, lead_ev.steps_2[self._disp_dir])

        for st, ev in zip(self._streams, evals):
            cand = ev.cand
            if cand is None:
                continue
            cand_dir = cand["dir"]
            since_s = (now - self._last_commit_at) if self._last_commit_at > 0.0 else 99.0
            if since_s < MIN_GLOBAL_COOLDOWN_S:
                if cand_dir == self._last_commit_dir and self._disp_dir == cand_dir:
                    self._disp_until = max(self._disp_until, now + COMMITTED_DISPLACED_S)
                st.streak_count = 0
                continue
            if cand_dir == self._latched_dir and not self._latched_rearmed:
                st.streak_count = 0
                continue
            if cand_dir == self._last_commit_dir and since_s < MIN_SAME_DIR_GAP_S:
                if self._disp_dir == cand_dir:
                    self._disp_until = max(self._disp_until, now + COMMITTED_DISPLACED_S)
                st.streak_count = 0
                continue

            horiz = cand_dir in (DIR_LEFT, DIR_RIGHT)
            chord = abs(cand["dx"]) if horiz else abs(cand["dy"])
            dropping = horiz and cand["dy"] > 0.45

            if cand_dir == self._shield_dir and now < self._shield_until:
                if (
                    dropping
                    or cand["peak_step"] < max(cand["req_step"] * 1.22, self._shield_ref_step * 0.96)
                    or cand["peak_2step"] < max(cand["req_2step"] * 1.22, self._shield_ref_2step * 0.98)
                    or cand["peak_area"] < max(cand["req_area"] * 1.12, self._shield_ref_area * 0.90)
                ):
                    st.streak_count = 0
                    continue

            if self._disp_dir == _opposite_of(cand_dir) and now < self._disp_until:
                age = now - self._disp_at
                if self._disp_committed:
                    rel_k = 0.94 if age <= 1.60 else 0.80
                    floor_s = 1.22 if age <= 1.60 else 1.15
                    if (
                        age < MIN_REVERSAL_GAP_S
                        or dropping
                        or cand["peak_step"] < max(cand["req_step"] * floor_s, self._disp_step * rel_k)
                        or cand["peak_2step"] < max(cand["req_2step"] * floor_s, self._disp_2step * rel_k)
                        or cand["peak_area"] < max(
                            cand["req_area"] * 1.12,
                            self._disp_area * (0.86 if age <= 1.60 else 0.78),
                        )
                        or chord < max(2.65, self._disp_chord * (0.82 if age <= 1.60 else 0.72))
                    ):
                        self._return_travel = max(self._return_travel, chord)
                        self._return_peak_step = max(self._return_peak_step, cand["peak_step"])
                        self._return_peak_2step = max(self._return_peak_2step, cand["peak_2step"])
                        self._return_peak_area = max(self._return_peak_area, cand["peak_area"])
                        self._absorbing_ret_dir = cand_dir
                        self._absorbing_until = max(self._absorbing_until, now + 0.30)
                        st.streak_count = 0
                        continue
                else:
                    if (
                        dropping
                        or cand["peak_step"] < max(cand["req_step"] * 1.30, self._disp_step * 0.98)
                        or cand["peak_2step"] < max(cand["req_2step"] * 1.30, self._disp_2step * 1.15)
                        or cand["peak_area"] < max(cand["req_area"] * 1.18, self._disp_area * 1.05)
                    ):
                        self._return_travel = max(self._return_travel, chord)
                        self._absorbing_ret_dir = cand_dir
                        self._absorbing_until = max(self._absorbing_until, now + 0.30)
                        st.streak_count = 0
                        continue

            if cand["prob"] >= cand["min_prob"] and cand["p_idle"] <= 0.25:
                if st.streak_dir == cand_dir:
                    st.streak_count += 1
                else:
                    st.streak_dir = cand_dir
                    st.streak_count = 1
                if st.streak_count >= CONFIRM_STREAK or cand["fast_snap"]:
                    if require_looking and now >= self.looking_until and self._face_fn is not None:
                        if faces is None:
                            tf = time.perf_counter()
                            faces = self._face_fn(rgb)
                            ms["face"] = round((time.perf_counter() - tf) * 1000, 1)
                        if not self.note_faces(faces, now):
                            for o_st in self._streams:
                                o_st.clear_after_commit()
                            return SwipeStep(None, faces, hand, crops, True, ms)
                    chosen = _dir_name(cand_dir)
                    self._last_commit_at = now
                    self._last_commit_dir = cand_dir
                    self._latched_dir = cand_dir
                    self._latched_rearmed = False
                    self._rearm_low_streak = 0
                    self._disp_dir = cand_dir
                    self._disp_committed = True
                    self._disp_at = now
                    self._disp_until = now + COMMITTED_DISPLACED_S
                    self._disp_area = cand["peak_area"]
                    self._disp_step = cand["peak_step"]
                    self._disp_2step = cand["peak_2step"]
                    self._disp_chord = chord
                    self._return_travel = 0.0
                    self._return_peak_step = 0.0
                    self._return_peak_2step = 0.0
                    self._return_peak_area = 0.0
                    self._absorbing_ret_dir = DIR_NONE
                    self._shield_dir = DIR_NONE
                    for o_st in self._streams:
                        o_st.clear_after_commit()
                    return SwipeStep(chosen, faces, hand, crops, False, ms)
            else:
                st.streak_dir = DIR_NONE
                st.streak_count = 0

        if (
            require_looking
            and now >= self.looking_until
            and self._burst_frames >= 5
            and self._face_fn is not None
            and (now - self._last_gaze_check_at) >= 0.45
        ):
            tf = time.perf_counter()
            faces = self._face_fn(rgb)
            ms["face"] = round((time.perf_counter() - tf) * 1000, 1)
            if not self.note_faces(faces, now):
                return SwipeStep(None, faces, hand, crops, True, ms)

        return SwipeStep(None, faces, hand, crops, False, ms)

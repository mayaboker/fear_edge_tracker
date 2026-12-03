"""Capture-time Kalman state and recovery geometry."""
from dataclasses import dataclass
import numpy as np

from . import parameters as params

Box = tuple[float, float, float, float]


def observation(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2, w * h, w / h])


def clip(box, width, height):
    x, y, w, h = box
    x0, y0 = max(0., x), max(0., y)
    x1, y1 = min(width, x + w), min(height, y + h)
    return (x0, y0, x1-x0, y1-y0) if x1 > x0 and y1 > y0 else None


def iou(a, b):
    x, y, w, h = b
    intersection = clip((a[0]-x, a[1]-y, a[2], a[3]), w, h)
    if intersection is None:
        return 0.
    overlap = intersection[2] * intersection[3]
    return overlap / (a[2]*a[3] + w*h - overlap)


def map_box(box, pose):
    x, y, w, h = box
    center = pose @ np.array([x+w/2, y+h/2, 1.])
    return (float(center[0]-w/2), float(center[1]-h/2), w, h)


@dataclass
class Estimate:
    time: float
    state: np.ndarray
    covariance: np.ndarray
    noise: np.ndarray

    @classmethod
    def seed(cls, time, box):
        z = observation(box)
        scale = np.array([1., 1., z[2], z[3]])
        noise = np.diag(params.MEASUREMENT_VARIANCE * scale**2)
        covariance = np.zeros((7, 7))
        covariance[:4, :4] = noise
        covariance[4:, 4:] = np.diag(params.INITIAL_VELOCITY_VARIANCE * np.array([1., 1., z[2]**2]))
        return cls(time, np.r_[z, 0., 0., 0.], covariance, noise)

    def predict(self, time):
        dt = time-self.time
        transition = np.eye(7)
        transition[:3, 4:] = np.eye(3)*dt
        acceleration = np.vstack((np.eye(3)*dt**2/2, np.zeros((1, 3)), np.eye(3)*dt))
        process = np.diag(params.PROCESS_ACCELERATION_VARIANCE)
        process[2, 2] *= self.noise[2, 2]/params.MEASUREMENT_VARIANCE[2]
        covariance = transition @ self.covariance @ transition.T + acceleration @ process @ acceleration.T
        covariance[3, 3] += self.noise[3, 3]*dt
        state = transition @ self.state
        if state[2] <= 0:
            state[2], state[6] = self.state[2], 0.
        return Estimate(time, state, covariance, self.noise)

    def geometry(self, pose):
        cx, cy, area, ratio = self.state[:4]
        ratio = max(ratio, 1e-6)
        w, h = np.sqrt(area*ratio), np.sqrt(area/ratio)
        rotation = pose[:2, :2]
        sigma = np.sqrt(np.maximum(0., np.diag(rotation @ self.covariance[:2, :2] @ rotation.T)))
        return map_box((cx-w/2, cy-h/2, w, h), pose), tuple(sigma), tuple(rotation @ self.state[4:6])

    def residual(self, box):
        return observation(box)-self.state[:4]

    def distance_squared(self, box):
        residual = self.residual(box)
        return float(residual @ np.linalg.solve(self.covariance[:4, :4]+self.noise, residual))

    def accepts(self, box):
        return self.distance_squared(box) <= params.MOTION_GATE

    def correct(self, box):
        gain = np.linalg.solve(self.covariance[:4, :4]+self.noise, self.covariance[:4, :]).T
        residual_map = np.eye(7)
        residual_map[:, :4] -= gain
        state = self.state + gain @ self.residual(box)
        state[2:4] = np.maximum(state[2:4], 1e-6)
        covariance = residual_map @ self.covariance @ residual_map.T + gain @ self.noise @ gain.T
        return Estimate(self.time, state, covariance, self.noise)


def recovery_crop(box, sigma, velocity, reference, width, height, hint=False):
    crop, _ = recovery_geometry(box, sigma, velocity, reference, width, height, hint=hint)
    return crop


def recovery_geometry(box, sigma, velocity, reference, width, height, *, hint=False, retry=False, weak_hint=False):
    bounds, forward = [], []
    minimum = params.RECOVERY_RETRY_CROP_SCALE if retry else params.RECOVERY_MIN_CROP_SCALE
    for start, size, std, speed, ref, edge in zip(box[:2], box[2:], sigma, velocity, reference[2:], (width, height)):
        cap = max(1, int(edge*params.RECOVERY_FRAME_FRACTION))
        if hint or weak_hint:
            scale = params.RECOVERY_WEAK_HINT_SCALE if weak_hint else params.RECOVERY_HINT_SCALE
            total = min(cap, size*scale)
            left = start+(size-total)/2
            forward.append(0.)
        else:
            base = min(cap, size+2*params.RECOVERY_SIGMA_MARGIN*std)
            lead = min(cap-base, abs(speed)*params.RECOVERY_LOOKAHEAD_SECONDS, size*params.RECOVERY_MAX_LEAD_SCALE)
            total = min(cap, max(base+lead, minimum*ref))
            behind = 1-params.RECOVERY_TRAILING_FRACTION if speed < 0 else params.RECOVERY_TRAILING_FRACTION
            left = start-(total-size-lead)/2-lead*behind
            forward.append(float(np.copysign(lead*(1-params.RECOVERY_TRAILING_FRACTION), speed)))
        bounds.append((max(0, min(edge, int(np.floor(left)))),
                       max(0, min(edge, min(int(np.floor(left))+cap, int(np.ceil(left+total)))))))
    (x0, x1), (y0, y1) = bounds
    crop = (x0, y0, x1-x0, y1-y0) if x1 > x0 and y1 > y0 else None
    center = tuple(float(start+size/2) for start, size in zip(box[:2], box[2:]))
    motion = (center, tuple(start+delta for start, delta in zip(center, forward)))
    return crop, motion

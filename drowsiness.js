export const EYE_LANDMARKS = {
  left: [362, 385, 387, 263, 373, 380],
  right: [33, 160, 158, 133, 153, 144],
};

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function calculateEyeAspectRatio(landmarks, indices) {
  if (!landmarks || indices.length !== 6) return null;
  const points = indices.map((index) => landmarks[index]);
  if (points.some((point) => !point || !Number.isFinite(point.x) || !Number.isFinite(point.y))) return null;

  const horizontal = distance(points[0], points[3]);
  if (horizontal === 0) return null;
  return (distance(points[1], points[5]) + distance(points[2], points[4])) / (2 * horizontal);
}

export function calculateAverageEyeAspectRatio(landmarks) {
  const left = calculateEyeAspectRatio(landmarks, EYE_LANDMARKS.left);
  const right = calculateEyeAspectRatio(landmarks, EYE_LANDMARKS.right);
  if (left === null || right === null) return null;
  return (left + right) / 2;
}

export class DrowsinessMonitor {
  constructor({ threshold = 0.21, closureDurationMs = 1500 } = {}) {
    this.threshold = threshold;
    this.closureDurationMs = closureDurationMs;
    this.closedSince = null;
  }

  update(eyeAspectRatio, now) {
    if (!Number.isFinite(eyeAspectRatio) || !Number.isFinite(now)) {
      this.closedSince = null;
      return { eyesClosed: false, alert: false, closedForMs: 0 };
    }

    if (eyeAspectRatio >= this.threshold) {
      this.closedSince = null;
      return { eyesClosed: false, alert: false, closedForMs: 0 };
    }

    if (this.closedSince === null) this.closedSince = now;
    const closedForMs = Math.max(0, now - this.closedSince);
    return {
      eyesClosed: true,
      alert: closedForMs >= this.closureDurationMs,
      closedForMs,
    };
  }

  reset() {
    this.closedSince = null;
  }
}

import assert from "node:assert/strict";
import test from "node:test";
import {
  calculateAverageEyeAspectRatio,
  calculateEyeAspectRatio,
  DrowsinessMonitor,
} from "../drowsiness.js";

test("eye aspect ratio is calculated from six eye landmarks", () => {
  const landmarks = [
    { x: 0, y: 1 }, { x: 1, y: 0.5 }, { x: 1, y: 0.5 },
    { x: 4, y: 1 }, { x: 3, y: 1.5 }, { x: 3, y: 1.5 },
  ];
  assert.ok(Math.abs(calculateEyeAspectRatio(landmarks, [0, 1, 2, 3, 4, 5]) - Math.sqrt(5) / 4) < 1e-12);
});

test("invalid or incomplete landmarks do not produce a ratio", () => {
  assert.equal(calculateEyeAspectRatio([], [0, 1, 2, 3, 4, 5]), null);
  assert.equal(calculateEyeAspectRatio([{ x: 0, y: 0 }], [0, 1, 2, 3, 4, 5]), null);
  assert.equal(calculateAverageEyeAspectRatio([]), null);
});

test("drowsiness alert triggers only after sustained eye closure", () => {
  const monitor = new DrowsinessMonitor({ threshold: 0.2, closureDurationMs: 1500 });
  assert.deepEqual(monitor.update(0.1, 1000), { eyesClosed: true, alert: false, closedForMs: 0 });
  assert.equal(monitor.update(0.1, 2499).alert, false);
  assert.equal(monitor.update(0.1, 2500).alert, true);
});

test("opening eyes or losing face tracking resets the closure timer", () => {
  const monitor = new DrowsinessMonitor({ threshold: 0.2, closureDurationMs: 1500 });
  monitor.update(0.1, 1000);
  assert.equal(monitor.update(0.3, 2000).alert, false);
  monitor.update(0.1, 3000);
  assert.equal(monitor.update(null, 4000).eyesClosed, false);
  assert.equal(monitor.update(0.1, 4500).closedForMs, 0);
});

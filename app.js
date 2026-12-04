import { calculateAverageEyeAspectRatio, DrowsinessMonitor } from "./drowsiness.js";

const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const VISION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0";
const camera = document.querySelector("#camera");
const toggleButton = document.querySelector("#toggle-monitoring");
const monitor = new DrowsinessMonitor();

let faceLandmarker;
let cameraStream;
let monitoring = false;
let frameRequest;
let audioContext;
let alarmTimer;
let alarmOscillators = [];
let lastVideoTime = -1;

const els = {
  alertCard: document.querySelector("#alert-card"),
  alertDetail: document.querySelector("#alert-detail"),
  alertTitle: document.querySelector("#alert-title"),
  cameraMessage: document.querySelector("#camera-message"),
  cameraPlaceholder: document.querySelector("#camera-placeholder"),
  eyeStatus: document.querySelector("#eye-status"),
  frameCaption: document.querySelector("#frame-caption"),
  liveBadge: document.querySelector("#live-badge"),
  sessionState: document.querySelector("#session-state"),
  stateIndicator: document.querySelector("#state-indicator"),
  trackingStatus: document.querySelector("#tracking-status"),
};

function setSessionState(message, state = "") {
  els.sessionState.textContent = message;
  els.sessionState.className = `session-state ${state}`;
}

function setAlert(alerting) {
  els.alertCard.classList.toggle("alerting", alerting);
  els.alertTitle.textContent = alerting ? "Drowsiness detected" : "You're looking alert";
  els.alertDetail.textContent = alerting
    ? "Eyes closed too long. Take a break as soon as it is safe."
    : "No prolonged eye closure detected.";
  if (alerting) startAlarm();
  else stopAlarm();
}

async function loadFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  const { FaceLandmarker, FilesetResolver } = await import(`${VISION_CDN}/vision_bundle.mjs`);
  const vision = await FilesetResolver.forVisionTasks(`${VISION_CDN}/wasm`);
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: false,
  });
  return faceLandmarker;
}

function startAlarm() {
  if (!audioContext || alarmTimer) return;
  const playTone = (frequency, offset) => {
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.type = "square";
    oscillator.frequency.value = frequency;
    gain.gain.value = 0;
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start();
    alarmOscillators.push({ oscillator, gain, offset });
  };
  playTone(880, 0);
  playTone(660, 0.2);
  const startedAt = audioContext.currentTime;
  alarmTimer = window.setInterval(() => {
    const elapsed = (audioContext.currentTime - startedAt) % 0.8;
    for (const { gain, offset } of alarmOscillators) {
      const active = elapsed >= offset && elapsed < offset + 0.16;
      gain.gain.setTargetAtTime(active ? 0.28 : 0, audioContext.currentTime, 0.015);
    }
  }, 50);
}

function stopAlarm() {
  if (alarmTimer) window.clearInterval(alarmTimer);
  alarmTimer = null;
  for (const { oscillator, gain } of alarmOscillators) {
    gain.gain.cancelScheduledValues(audioContext.currentTime);
    gain.gain.setTargetAtTime(0, audioContext.currentTime, 0.02);
    oscillator.stop(audioContext.currentTime + 0.1);
  }
  alarmOscillators = [];
}

function showTrackingResult(landmarks, now) {
  const eyeAspectRatio = calculateAverageEyeAspectRatio(landmarks);
  const result = monitor.update(eyeAspectRatio, now);
  els.trackingStatus.textContent = eyeAspectRatio === null ? "Face not found" : "Active";
  els.trackingStatus.className = `metric-value ${eyeAspectRatio === null ? "" : "good"}`;
  els.eyeStatus.textContent = eyeAspectRatio === null
    ? "Not detected"
    : result.eyesClosed
      ? `Closed · ${(result.closedForMs / 1000).toFixed(1)}s`
      : "Open";
  els.eyeStatus.className = `metric-value ${result.alert ? "bad" : result.eyesClosed ? "" : "good"}`;
  setAlert(result.alert);
  if (eyeAspectRatio === null) {
    els.alertTitle.textContent = "Face not detected";
    els.alertDetail.textContent = "Adjust the camera so your face is clearly visible.";
    setSessionState("Face not detected");
    return;
  }
  if (result.eyesClosed && !result.alert) {
    els.alertTitle.textContent = "Eyes closed briefly";
    els.alertDetail.textContent = "An alarm will sound if your eyes stay closed.";
  }
  setSessionState(result.alert ? "Drowsiness alert" : "Monitoring active", result.alert ? "danger" : "active");
}

function detectFrame() {
  if (!monitoring || camera.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    frameRequest = requestAnimationFrame(detectFrame);
    return;
  }
  if (camera.currentTime !== lastVideoTime) {
    lastVideoTime = camera.currentTime;
    const result = faceLandmarker.detectForVideo(camera, performance.now());
    const landmarks = result.faceLandmarks?.[0] ?? null;
    showTrackingResult(landmarks, performance.now());
  }
  frameRequest = requestAnimationFrame(detectFrame);
}

async function startMonitoring() {
  toggleButton.disabled = true;
  els.cameraMessage.textContent = "Requesting camera access…";
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera access requires a secure connection (HTTPS or localhost).");
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    camera.srcObject = cameraStream;
    await camera.play();
    els.cameraMessage.textContent = "Loading face tracking model…";
    await loadFaceLandmarker();
    audioContext = new AudioContext();
    await audioContext.resume();
    monitoring = true;
    monitor.reset();
    lastVideoTime = -1;
    document.querySelector("#video-frame").classList.add("is-active");
    els.liveBadge.classList.add("is-live");
    els.liveBadge.innerHTML = "<span></span> LIVE";
    els.frameCaption.textContent = "LIVE · PROCESSING ON DEVICE";
    els.cameraMessage.textContent = "Keep your face centered and eyes visible.";
    els.trackingStatus.textContent = "Searching…";
    els.trackingStatus.className = "metric-value";
    els.eyeStatus.textContent = "—";
    els.alertTitle.textContent = "Looking for your face";
    els.alertDetail.textContent = "Keep your face centered in the camera.";
    toggleButton.textContent = "Stop monitoring";
    toggleButton.classList.add("stop-button");
    toggleButton.insertAdjacentHTML("beforeend", ' <span aria-hidden="true">×</span>');
    toggleButton.disabled = false;
    setSessionState("Monitoring active", "active");
    frameRequest = requestAnimationFrame(detectFrame);
  } catch (error) {
    stopMonitoring();
    els.cameraMessage.textContent = error.name === "NotAllowedError"
      ? "Camera permission is needed to monitor."
      : error.message || "Unable to start camera monitoring.";
    els.alertTitle.textContent = "Camera unavailable";
    els.alertDetail.textContent = "Check your camera connection and browser permissions, then try again.";
    toggleButton.disabled = false;
  }
}

function stopMonitoring() {
  monitoring = false;
  cancelAnimationFrame(frameRequest);
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  camera.srcObject = null;
  if (audioContext) {
    stopAlarm();
    audioContext.close();
    audioContext = null;
  }
  monitor.reset();
  document.querySelector("#video-frame").classList.remove("is-active");
  els.liveBadge.classList.remove("is-live");
  els.liveBadge.innerHTML = "<span></span> STANDBY";
  els.frameCaption.textContent = "CAMERA NOT CONNECTED";
  els.trackingStatus.textContent = "Inactive";
  els.trackingStatus.className = "metric-value";
  els.eyeStatus.textContent = "—";
  els.alertCard.classList.remove("alerting");
  els.alertTitle.textContent = "Ready when you are";
  els.alertDetail.textContent = "Start a session to enable driver monitoring.";
  els.cameraMessage.textContent = "Good lighting helps improve detection.";
  toggleButton.disabled = false;
  toggleButton.classList.remove("stop-button");
  toggleButton.innerHTML = 'Start monitoring <span aria-hidden="true">→</span>';
  setSessionState("Monitoring off");
}

toggleButton.addEventListener("click", () => {
  if (monitoring) stopMonitoring();
  else startMonitoring();
});

window.addEventListener("pagehide", stopMonitoring);

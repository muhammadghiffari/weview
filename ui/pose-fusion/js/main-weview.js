/**
 * WeView — webcam pose demo (MediaPipe) next to a simulated WiFi (CSI) pose.
 *
 * Derived from RuView's ui/pose-fusion/js/main.js (MIT, ruvnet and
 * contributors), whose loop, embedding view and RSSI code are reused here.
 *
 * Real: the webcam skeleton, computed in this tab by MediaPipe Pose Landmarker.
 * Simulated: everything on the WiFi side (CSI heatmap, RSSI, WiFi skeleton).
 * The WiFi skeleton is always a placeholder and is drawn dashed and labelled.
 * A local sensing server is only contacted when the user asks for it
 * (Connect button, or ?ws=ws://localhost:8765/ws/sensing in the URL).
 */

import { CsiSimulator } from './csi-simulator.js?v=13';
import { CanvasRenderer } from './canvas-renderer.js?v=13';
import { KEYPOINT_NAMES } from './pose-decoder.js?v=13';

// === MediaPipe CDN ===
const MP_VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MP_WASM = `${MP_VISION_CDN}/wasm`;
const MP_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task';

// === State ===
let mode = 'dual';
let isRunning = false;
let isPaused = false;
let startTime = 0;
let frameCount = 0;
let fps = 0;
let lastFpsTime = 0;
let confidenceThreshold = 0.3;
let poseLandmarker = null;
let mpLoading = false;

const latency = { video: 0, csi: 0, fusion: 0, total: 0 };

// === Components ===
const csiSimulator = new CsiSimulator({ subcarriers: 52, timeWindow: 56 });
const renderer = new CanvasRenderer();
// One hue instead of a rainbow: brighter is stronger, amber or green is the source.
renderer._heatmapColor = (v) => {
  const [r, g, b] = _badgeLive === 'live' ? [95, 224, 164] : [245, 184, 79];
  const k = 0.06 + 0.94 * v ** 1.5;
  return `rgb(${Math.round(6 + (r - 6) * k)}, ${Math.round(8 + (g - 8) * k)}, ${Math.round(13 + (b - 13) * k)})`;
};
// Same colours as the page: blue is the webcam, amber is simulated.
Object.assign(renderer.colors, {
  joint: '#86b8ff', jointGlow: 'rgba(134, 184, 255, 0.35)', limb: '#b4d2ff', limbGlow: 'rgba(134, 184, 255, 0.12)',
  csiJoint: '#f5b84f', csiLimb: '#f5b84f', videoEmb: '#86b8ff', csiEmb: '#f5b84f', fusedEmb: '#adb4b8',
});

// === DOM Elements ===
const webcamEl = document.getElementById('webcam');
const skeletonCanvas = document.getElementById('skeleton-canvas');
const skeletonCtx = skeletonCanvas.getContext('2d');
const csiCanvas = document.getElementById('csi-canvas');
const csiCtx = csiCanvas.getContext('2d');
const embeddingCanvas = document.getElementById('embedding-canvas');
const embeddingCtx = embeddingCanvas.getContext('2d');

const modeGroup = document.getElementById('mode-group');
const statusLabel = document.getElementById('status-label');
const fpsDisplay = document.getElementById('fps-display');
const cameraPrompt = document.getElementById('camera-prompt');
const startCameraBtn = document.getElementById('start-camera-btn');
const pauseBtn = document.getElementById('pause-btn');
const confSlider = document.getElementById('confidence-slider');
const confValue = document.getElementById('confidence-value');
const wsUrlInput = document.getElementById('ws-url');
const connectWsBtn = document.getElementById('connect-ws-btn');

const videoBar = document.getElementById('video-bar');
const csiBar = document.getElementById('csi-bar');
const videoBarVal = document.getElementById('video-bar-val');
const csiBarVal = document.getElementById('csi-bar-val');
const latVideoEl = document.getElementById('lat-video');
const latCsiEl = document.getElementById('lat-csi');
const latTotalEl = document.getElementById('lat-total');
const poseStateEl = document.getElementById('pose-state');
const promptTextEl = document.getElementById('camera-prompt-text');
const csiBadgeEl = document.getElementById('csi-source-badge');
const simulatedOnlyBtn = document.getElementById('simulated-only-btn');
const wsStatusEl = document.getElementById('ws-status');
const morePanel = document.getElementById('more-panel');
const backendEl = document.getElementById('cnn-backend');

const rssiValueEl = document.getElementById('rssi-value');
const rssiSparkCanvas = document.getElementById('rssi-sparkline');
const rssiSparkCtx = rssiSparkCanvas ? rssiSparkCanvas.getContext('2d') : null;
const rssiHistory = [];
const RSSI_HISTORY_MAX = 80;

// Last detected MediaPipe keypoints (normalized 0-1)
let lastMpKeypoints = null;
let lastMpConfidence = 0;
let cameraActive = false;
let mpFailed = false;
let lastPersonSeen = 0;   // performance.now() of the last frame with a person

// ── Visible state line (camera denied, model loading, no person) ─────────────

function setPoseState(text, warn = false) {
  if (!poseStateEl) return;
  if (poseStateEl.textContent !== text) poseStateEl.textContent = text;
  poseStateEl.classList.toggle('warn', warn);
}

// ── MediaPipe Loader ──────────────────────────────────────────────────────────

async function loadMediaPipe() {
  if (poseLandmarker || mpLoading) return;
  mpLoading = true;
  mpFailed = false;
  statusLabel.textContent = 'Loading the pose model';
  if (backendEl) backendEl.textContent = 'MediaPipe Pose Landmarker (lite), loading…';

  try {
    const vision = await import(/* @vite-ignore */ `${MP_VISION_CDN}/vision_bundle.mjs`);
    const { FilesetResolver, PoseLandmarker } = vision;
    const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
    poseLandmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MP_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numPoses: 1,
    });
    statusLabel.textContent = 'Webcam on';
    if (backendEl) backendEl.textContent = 'MediaPipe Pose Landmarker (lite), running in this tab';
  } catch (e) {
    mpFailed = true;
    console.warn('[PoseFusion] MediaPipe did not load:', e && e.message ? e.message : e);
    statusLabel.textContent = 'Pose model not loaded';
    if (backendEl) backendEl.textContent = 'MediaPipe Pose Landmarker did not load';
  } finally {
    mpLoading = false;
  }
}

// ── COCO 17 keypoint names mapping from MediaPipe 33 landmarks ────────────────
// MediaPipe returns 33 landmarks; we map to COCO 17 keypoints.
const MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

// Lower body joint indices (COCO): 11=l_hip, 12=r_hip, 13=l_knee, 14=r_knee, 15=l_ankle, 16=r_ankle
const LOWER_BODY = new Set([11, 12, 13, 14, 15, 16]);

function mediapipeToKeypoints(landmarks) {
  if (!landmarks || landmarks.length < 29) return null;

  // First pass: check if the camera actually shows the lower body.
  // If shoulder landmarks (MP indices 11,12) are in the bottom 40% of frame,
  // that means the person is close / only upper body visible.
  const lShoulder = landmarks[11];
  const rShoulder = landmarks[12];
  const shoulderY = ((lShoulder?.y || 0.5) + (rShoulder?.y || 0.5)) / 2;
  // If shoulders are in lower half of frame, lower body is likely NOT visible
  const lowerBodyVisible = shoulderY < 0.55;

  const kps = [];
  for (let i = 0; i < 17; i++) {
    const lm = landmarks[MP_TO_COCO[i]];
    if (!lm) { kps.push({ x: 0.5, y: 0.5, confidence: 0, name: KEYPOINT_NAMES[i] }); continue; }

    let conf = lm.visibility ?? 0;

    // Suppress lower body joints when they're clearly not visible in frame
    if (LOWER_BODY.has(i) && !lowerBodyVisible) {
      conf = 0; // Force to zero — these are hallucinated by the model
    }

    kps.push({
      x: 1 - lm.x,  // mirror for front-facing camera
      y: lm.y,
      confidence: conf,
      name: KEYPOINT_NAMES[i],
    });
  }
  return kps;
}

// ── Camera ────────────────────────────────────────────────────────────────────

let camStream = null;

function stopStream() {
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  camStream = null;
  webcamEl.srcObject = null;
}

async function startCamera() {
  cameraPrompt.style.display = 'none';
  setPoseState('Requesting camera access…');
  stopStream(); // "Try again" must not leave an earlier stream running
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw Object.assign(new Error('This browser does not expose a camera API (it needs HTTPS or localhost).'), { name: 'NotSupportedError' });
    }
    const stream = camStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    webcamEl.srcObject = stream;
    await webcamEl.play();
    cameraActive = true;
    lastPersonSeen = performance.now();
    statusLabel.textContent = 'Webcam on';
    resizeCanvases();
    // Load MediaPipe in background
    loadMediaPipe();
  } catch (err) {
    stopStream(); // play() can fail after getUserMedia succeeded; release the camera
    cameraActive = false;
    const name = err && err.name ? err.name : 'Error';
    const reason = name === 'NotAllowedError' ? 'Camera access was denied.'
      : name === 'NotFoundError' ? 'No camera was found.'
      : name === 'NotReadableError' ? 'The camera is in use by another app.'
      : (err && err.message) || 'The camera could not be started.';
    console.warn('[PoseFusion] Camera unavailable:', name);
    setPoseState('');
    cameraPrompt.style.display = 'flex';
    promptTextEl.textContent = `${reason} Allow camera access in the browser and try again, or continue without it.`;
    promptTextEl.classList.add('error');
    startCameraBtn.textContent = 'Try again';
    statusLabel.textContent = 'Webcam off';
  }
}

// ── Init ──────────────────────────────────────────────────────────────────────

// Source reported by the server's JSON frames ("esp32", "simulated", ...).
// A server started with --source simulate must not turn the badges to LIVE.
let serverSource = null;

async function connectServer(url) {
  if (!url) return;
  connectWsBtn.textContent = 'Connecting…';
  serverSource = null;
  const ok = await csiSimulator.connectLive(url);
  if (ok && csiSimulator.ws) {
    csiSimulator.ws.addEventListener('message', (evt) => {
      if (typeof evt.data !== 'string') return;
      try { serverSource = JSON.parse(evt.data).source ?? serverSource; } catch { /* not JSON */ }
    });
  }
  connectWsBtn.textContent = ok ? 'Reconnect' : 'Connect';
  wsStatusEl.textContent = ok
    ? 'Connected. The WiFi skeleton stays simulated.'
    : `No answer from ${url}. Check that the server is running and the address is right.`;
}

function init() {
  resizeCanvases();
  window.addEventListener('resize', resizeCanvases);

  modeGroup.addEventListener('change', (e) => { mode = e.target.value; updateModeUI(); });
  startCameraBtn.addEventListener('click', startCamera);
  simulatedOnlyBtn.addEventListener('click', () => {
    mode = 'csi';
    const option = modeGroup.querySelector('[value="csi"]');
    option.checked = true;
    updateModeUI();
    option.focus();
  });
  morePanel.addEventListener('toggle', resizeCanvases);
  pauseBtn.addEventListener('click', () => {
    isPaused = !isPaused;
    pauseBtn.textContent = isPaused ? 'Resume' : 'Pause';
    pauseBtn.setAttribute('aria-pressed', String(isPaused));
  });
  confSlider.addEventListener('input', (e) => {
    confidenceThreshold = parseFloat(e.target.value);
    confValue.textContent = confidenceThreshold.toFixed(2);
  });

  // The sensing server is only contacted on request: the Connect button or ?ws=<url>.
  connectWsBtn.addEventListener('click', () => connectServer(wsUrlInput.value.trim()));
  wsUrlInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') connectServer(wsUrlInput.value.trim()); });
  const wsParam = new URLSearchParams(window.location.search).get('ws');
  if (wsParam && /^wss?:\/\//.test(wsParam)) {
    wsUrlInput.value = wsParam;
    wsUrlInput.closest('details').open = true;
    connectServer(wsParam);
  }

  updateModeUI();
  startTime = performance.now() / 1000;
  isRunning = true;
  requestAnimationFrame(mainLoop);
}

function updateModeUI() {
  const needsVideo = mode !== 'csi';
  cameraPrompt.style.display = (needsVideo && !cameraActive) ? 'flex' : 'none';
}

function resizeCanvases() {
  const videoPanel = document.querySelector('.video-panel');
  if (videoPanel) {
    const rect = videoPanel.getBoundingClientRect();
    skeletonCanvas.width = rect.width;
    skeletonCanvas.height = rect.height;
  }
  if (rssiSparkCanvas) rssiSparkCanvas.width = Math.max(200, rssiSparkCanvas.clientWidth);
  csiCanvas.width = Math.max(200, csiCanvas.parentElement.clientWidth);
  csiCanvas.height = 120;
  embeddingCanvas.width = Math.max(200, embeddingCanvas.parentElement.clientWidth);
  embeddingCanvas.height = 140;
}

// ── Main Loop ─────────────────────────────────────────────────────────────────

let _lastMpTs = 0;
let _loopErrorShown = false;

function mainLoop(timestamp) {
  if (!isRunning) return;
  requestAnimationFrame(mainLoop);
  if (isPaused) return;

  try {
    const elapsed = performance.now() / 1000 - startTime;
    const totalStart = performance.now();

    // ── Video Pipeline (MediaPipe) ──
    let videoKeypoints = null;
    let videoConfidence = 0;

    if (mode !== 'csi' && cameraActive && poseLandmarker && webcamEl.readyState >= 2) {
      const now = performance.now();
      if (now - _lastMpTs > 33) {  // ~30fps cap
        _lastMpTs = now;
        const t0 = performance.now();
        try {
          const result = poseLandmarker.detectForVideo(webcamEl, now);
          if (result.landmarks && result.landmarks.length > 0) {
            videoKeypoints = mediapipeToKeypoints(result.landmarks[0]);
            if (videoKeypoints) {
              videoConfidence = videoKeypoints.reduce((s, k) => s + k.confidence, 0) / videoKeypoints.length;
              lastMpKeypoints = videoKeypoints;
              lastMpConfidence = videoConfidence;
              lastPersonSeen = now;

              // Drive the simulator from the webcam so the simulated side moves with you
              const noseKp = videoKeypoints[0];
              csiSimulator.updatePersonState(
                videoConfidence > 0.3 ? 1.0 : 0,
                noseKp.x, noseKp.y,
                videoConfidence
              );
            }
          } else {
            // Nobody in frame: drop the last pose instead of freezing it on screen,
            // and let the simulated WiFi person decay (the decay runs in updatePersonState).
            lastMpKeypoints = null;
            lastMpConfidence = 0;
            csiSimulator.updatePersonState(0, 0.5, 0.5, 0);
          }
        } catch (e) { /* skip frame */ }
        latency.video = performance.now() - t0;
      } else {
        // Reuse last result
        videoKeypoints = lastMpKeypoints;
        videoConfidence = lastMpConfidence;
      }
    }

    // ── CSI Pipeline ──
    let csiKeypoints = null;
    let csiConfidence = 0;

    if (mode !== 'video') {
      const t0 = performance.now();
      const csiFrame = csiSimulator.nextFrame(elapsed);

      // Generate synthetic CSI-based keypoints (simulated through-wall pose)
      // WiFi-only mode has no camera input, so the simulator gets a simulated person.
      if (mode === 'csi') csiSimulator.updatePersonState(1.0, 0.5, 0.5, 0.3);
      const csiPresence = csiSimulator.personPresence || 0;
      if (csiPresence > 0.1) {
        csiKeypoints = generateCsiKeypoints(elapsed, csiPresence);
        csiConfidence = csiPresence * 0.7;
      }

      // Draw CSI heatmap
      const heatmap = csiSimulator.getHeatmapData();
      renderer.drawCsiHeatmap(csiCtx, heatmap, csiCanvas.width, csiCanvas.height);

      latency.csi = performance.now() - t0;
    }

    // ── Fusion ──
    const t0f = performance.now();
    let finalKeypoints = null;

    if ((mode === 'dual' || mode === 'video') && videoKeypoints) {
      // Only draw what the camera sees. Simulated WiFi keypoints are never
      // mixed into measured webcam joints; hidden joints stay hidden.
      finalKeypoints = videoKeypoints;
    } else if (mode === 'dual' && !videoKeypoints && csiKeypoints) {
      finalKeypoints = csiKeypoints;
    } else if (mode === 'csi') {
      finalKeypoints = csiKeypoints;
    }
    const placeholderPose = !!finalKeypoints && finalKeypoints === csiKeypoints;

    latency.fusion = performance.now() - t0f;

    // ── Render Skeleton ──
    // The simulated WiFi skeleton is a placeholder: dashed limbs and a label.
    skeletonCtx.setLineDash(placeholderPose ? [6, 5] : []);
    renderer.drawSkeleton(skeletonCtx, withNeck(finalKeypoints), skeletonCanvas.width, skeletonCanvas.height, {
      minConfidence: confidenceThreshold,
      color: placeholderPose ? 'amber' : 'green',
    });
    skeletonCtx.setLineDash([]);
    if (placeholderPose) drawPlaceholderLabel(skeletonCtx, finalKeypoints, skeletonCanvas.width, skeletonCanvas.height);
    updatePoseState(videoKeypoints);

    // ── Render Embedding Space ──
    updateEmbeddingViz(embeddingCtx, videoKeypoints, csiKeypoints, finalKeypoints);

    // ── Update UI ──
    latency.total = performance.now() - totalStart;

    frameCount++;
    if (timestamp - lastFpsTime > 500) {
      fps = Math.round(frameCount * 1000 / (timestamp - lastFpsTime));
      lastFpsTime = timestamp;
      frameCount = 0;
      fpsDisplay.textContent = `${fps} FPS`;
    }

    const vc = videoConfidence;
    const cc = csiConfidence;
    videoBar.style.width = `${vc * 100}%`;
    csiBar.style.width = `${cc * 100}%`;
    videoBarVal.textContent = `${Math.round(vc * 100)}%`;
    csiBarVal.textContent = `${Math.round(cc * 100)}%`;

    latVideoEl.textContent = `${latency.video.toFixed(1)}ms`;
    latCsiEl.textContent = `${latency.csi.toFixed(1)}ms`;
    latTotalEl.textContent = `${latency.total.toFixed(1)}ms`;

    // RSSI
    updateRssi(csiSimulator.rssiDbm);
    updateSourceBadges();

  } catch (err) {
    if (!_loopErrorShown) {
      _loopErrorShown = true;
      console.error('[MainLoop]', err);
    }
  }
}

// RuView's renderer joins head and shoulders through a neck point (index 25)
// that the 17 COCO joints do not have. Add it, midway between the shoulders.
const HIDDEN_JOINT = { x: 0, y: 0, confidence: 0, name: '' };
function withNeck(kps) {
  if (!kps) return [];
  const [l, r] = [kps[5], kps[6]];
  const neck = { x: (l.x + r.x) / 2, y: (l.y + r.y) / 2, confidence: Math.min(l.confidence, r.confidence), name: 'neck' };
  return [...kps, ...Array(8).fill(HIDDEN_JOINT), neck];
}

// ── CSI Keypoint Generator (simulated through-wall pose) ──────────────────────

function generateCsiKeypoints(elapsed, presence) {
  const sway = Math.sin(elapsed * 0.8) * 0.03;
  const breathe = Math.sin(elapsed * 1.5) * 0.005;
  const walk = Math.sin(elapsed * 1.2) * 0.02;
  const cx = 0.5 + sway;
  const cy = 0.45;
  const s = 0.6; // body height as a share of the canvas height
  // x is a share of the width, so correct it or wide canvases stretch the body.
  const a = skeletonCanvas.width > 0 ? skeletonCanvas.height / skeletonCanvas.width : 1;

  const kps = [
    { x: cx, y: cy - s * 0.45, confidence: presence * 0.6 },           // nose
    { x: cx - s * 0.03 * a, y: cy - s * 0.47, confidence: presence * 0.5 },   // l_eye
    { x: cx + s * 0.03 * a, y: cy - s * 0.47, confidence: presence * 0.5 },   // r_eye
    { x: cx - s * 0.06 * a, y: cy - s * 0.44, confidence: presence * 0.4 },    // l_ear
    { x: cx + s * 0.06 * a, y: cy - s * 0.44, confidence: presence * 0.4 },    // r_ear
    { x: cx - s * 0.22 * a, y: cy - s * 0.25 + breathe, confidence: presence * 0.7 }, // l_shoulder
    { x: cx + s * 0.22 * a, y: cy - s * 0.25 + breathe, confidence: presence * 0.7 }, // r_shoulder
    { x: cx - s * 0.28 * a, y: cy + walk, confidence: presence * 0.55 },    // l_elbow
    { x: cx + s * 0.28 * a, y: cy + walk, confidence: presence * 0.55 },    // r_elbow
    { x: cx - s * 0.3 * a, y: cy + s * 0.15 - walk, confidence: presence * 0.45 },  // l_wrist
    { x: cx + s * 0.3 * a, y: cy + s * 0.15 + walk, confidence: presence * 0.45 },  // r_wrist
    { x: cx - s * 0.12 * a, y: cy + s * 0.25, confidence: presence * 0.65 },  // l_hip
    { x: cx + s * 0.12 * a, y: cy + s * 0.25, confidence: presence * 0.65 },  // r_hip
    { x: cx - s * 0.14 * a + walk, y: cy + s * 0.5, confidence: presence * 0.55 },  // l_knee
    { x: cx + s * 0.14 * a - walk, y: cy + s * 0.5, confidence: presence * 0.55 },  // r_knee
    { x: cx - s * 0.12 * a + walk * 1.2, y: cy + s * 0.72, confidence: presence * 0.5 }, // l_ankle
    { x: cx + s * 0.12 * a - walk * 1.2, y: cy + s * 0.72, confidence: presence * 0.5 }, // r_ankle
  ];

  for (let i = 0; i < kps.length; i++) kps[i].name = KEYPOINT_NAMES[i];
  return kps;
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function drawPlaceholderLabel(ctx, kps, width, height) {
  const anchor = kps[0];
  if (!anchor) return;
  const text = 'Simulated WiFi pose';
  const x = Math.min(Math.max(anchor.x * width, 120), width - 120);
  const y = Math.max(anchor.y * height - 28, 18);
  ctx.save();
  ctx.globalAlpha = 1;
  // The canvas is mirrored with CSS (scaleX(-1)); flip the text back so it reads normally.
  ctx.translate(x, y);
  ctx.scale(-1, 1);
  ctx.font = '600 13px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const w = ctx.measureText(text).width + 14;
  ctx.fillStyle = 'rgba(8, 12, 20, 0.85)';
  ctx.fillRect(-w / 2, -10, w, 20);
  ctx.fillStyle = '#f5b84f';
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function updatePoseState(videoKeypoints) {
  if (mode === 'csi') return setPoseState('The dashed skeleton is simulated, not measured.');
  if (!cameraActive) return setPoseState('');
  if (mpLoading) return setPoseState('Loading the MediaPipe pose model…');
  if (mpFailed) return setPoseState('The pose model did not load (offline or blocked CDN). The video still shows, without a skeleton.', true);
  if (poseLandmarker && !videoKeypoints && performance.now() - lastPersonSeen > 1000) {
    return setPoseState('No person in frame. Step back so your head and shoulders are visible.');
  }
  return setPoseState('');
}

let _badgeLive = null;
function updateSourceBadges() {
  const simulatedServer = typeof serverSource === 'string' && /sim/i.test(serverSource);
  const live = csiSimulator.isLive === true && !simulatedServer;
  const state = live ? 'live' : simulatedServer && csiSimulator.isLive ? 'server-sim' : 'sim';
  if (state === _badgeLive) return;
  _badgeLive = state;
  csiBadgeEl.textContent = state === 'live' ? 'From server' : state === 'server-sim' ? 'Server, simulated' : 'Simulated';
  csiBadgeEl.className = `source source--${live ? 'live' : 'sim'}`;
}

// Simple embedding viz from keypoint positions
const embHistory = { video: [], csi: [], fused: [] };

function updateEmbeddingViz(ctx, vkps, ckps, fkps) {
  const project = (kps) => {
    if (!kps || kps.length < 5) return null;
    // PCA-like: use first 2 principal components of keypoint positions
    let sx = 0, sy = 0;
    for (const k of kps) { sx += k.x * k.confidence; sy += k.y * k.confidence; }
    return [sx / kps.length - 0.5, sy / kps.length - 0.5];
  };

  const vp = project(vkps), cp = project(ckps), fp = project(fkps);
  if (vp) { embHistory.video.push(vp); if (embHistory.video.length > 60) embHistory.video.shift(); }
  if (cp) { embHistory.csi.push(cp); if (embHistory.csi.length > 60) embHistory.csi.shift(); }
  if (fp) { embHistory.fused.push(fp); if (embHistory.fused.length > 60) embHistory.fused.shift(); }

  renderer.drawEmbeddingSpace(ctx, embHistory, embeddingCanvas.width, embeddingCanvas.height);
}

// ── RSSI ──────────────────────────────────────────────────────────────────────

function updateRssi(dbm) {
  const clamped = Math.max(-100, Math.min(-30, dbm));
  rssiValueEl.textContent = `${Math.round(clamped)} dBm`;
  rssiHistory.push(clamped);
  if (rssiHistory.length > RSSI_HISTORY_MAX) rssiHistory.shift();
  drawRssiSparkline();
}

function drawRssiSparkline() {
  if (!rssiSparkCtx || rssiHistory.length < 2) return;
  const w = rssiSparkCanvas.width, h = rssiSparkCanvas.height, ctx = rssiSparkCtx;
  ctx.clearRect(0, 0, w, h);
  const len = rssiHistory.length;
  const step = w / (RSSI_HISTORY_MAX - 1);
  ctx.beginPath();
  for (let i = 0; i < len; i++) {
    const x = (RSSI_HISTORY_MAX - len + i) * step;
    const y = h - ((rssiHistory[i] + 100) / 70) * h;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = _badgeLive === 'live' ? '#5fe0a4' : '#f5b84f';
  ctx.lineWidth = 1.5;
  ctx.setLineDash(_badgeLive === 'live' ? [] : [5, 3]);
  ctx.stroke();
  ctx.setLineDash([]);
}

// Boot
document.addEventListener('DOMContentLoaded', init);

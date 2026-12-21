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

// === DOM Elements ===
const webcamEl = document.getElementById('webcam');
const skeletonCanvas = document.getElementById('skeleton-canvas');
const skeletonCtx = skeletonCanvas.getContext('2d');
const csiCanvas = document.getElementById('csi-canvas');
const csiCtx = csiCanvas.getContext('2d');
const embeddingCanvas = document.getElementById('embedding-canvas');
const embeddingCtx = embeddingCanvas.getContext('2d');

const modeSelect = document.getElementById('mode-select');
const statusDot = document.getElementById('status-dot');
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
const fusedBar = document.getElementById('fused-bar');
const videoBarVal = document.getElementById('video-bar-val');
const csiBarVal = document.getElementById('csi-bar-val');
const fusedBarVal = document.getElementById('fused-bar-val');
const latVideoEl = document.getElementById('lat-video');
const latCsiEl = document.getElementById('lat-csi');
const latFusionEl = document.getElementById('lat-fusion');
const latTotalEl = document.getElementById('lat-total');
const poseStateEl = document.getElementById('pose-state');
const promptTextEl = document.getElementById('camera-prompt-text');
const csiBadgeEl = document.getElementById('csi-source-badge');
const rssiBadgeEl = document.getElementById('rssi-source-badge');
const backendEl = document.getElementById('cnn-backend');

const rssiBarEl = document.getElementById('rssi-bar');
const rssiValueEl = document.getElementById('rssi-value');
const rssiQualityEl = document.getElementById('rssi-quality');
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
  statusLabel.textContent = 'LOADING MODEL';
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
    statusLabel.textContent = 'CAMERA ON';
    if (backendEl) backendEl.textContent = 'MediaPipe Pose Landmarker (lite), running in this tab';
  } catch (e) {
    mpFailed = true;
    console.warn('[PoseFusion] MediaPipe did not load:', e && e.message ? e.message : e);
    statusLabel.textContent = 'NO MODEL';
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
    statusDot.classList.remove('offline');
    statusLabel.textContent = 'CAMERA ON';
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
    promptTextEl.textContent = `${reason} Allow camera access in the browser and try again, or choose "WiFi only (simulated)".`;
    promptTextEl.classList.add('error');
    startCameraBtn.textContent = 'Try again';
    statusLabel.textContent = 'NO CAMERA';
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
  connectWsBtn.textContent = ok ? 'Socket open' : 'Not reachable';
  connectWsBtn.classList.toggle('active', ok);
}

function init() {
  resizeCanvases();
  window.addEventListener('resize', resizeCanvases);

  modeSelect.addEventListener('change', (e) => { mode = e.target.value; updateModeUI(); });
  startCameraBtn.addEventListener('click', startCamera);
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
  const labelMap = { dual: 'DUAL', video: 'WEBCAM ONLY', csi: 'WIFI ONLY (SIMULATED)' };
  const modeLabel = document.getElementById('mode-label');
  const promptLabel = document.getElementById('prompt-mode-label');
  if (modeLabel) modeLabel.textContent = labelMap[mode] || mode;
  if (promptLabel) promptLabel.textContent = labelMap[mode] || mode;
}

function resizeCanvases() {
  const videoPanel = document.querySelector('.video-panel');
  if (videoPanel) {
    const rect = videoPanel.getBoundingClientRect();
    skeletonCanvas.width = rect.width;
    skeletonCanvas.height = rect.height;
  }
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
    renderer.drawSkeleton(skeletonCtx, finalKeypoints || [], skeletonCanvas.width, skeletonCanvas.height, {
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
    const fc = finalKeypoints ? finalKeypoints.reduce((s, k) => s + k.confidence, 0) / finalKeypoints.length : 0;
    videoBar.style.width = `${vc * 100}%`;
    csiBar.style.width = `${cc * 100}%`;
    fusedBar.style.width = `${fc * 100}%`;
    videoBarVal.textContent = `${Math.round(vc * 100)}%`;
    csiBarVal.textContent = `${Math.round(cc * 100)}%`;
    fusedBarVal.textContent = placeholderPose ? 'sim' : `${Math.round(fc * 100)}%`;

    latVideoEl.textContent = `${latency.video.toFixed(1)}ms`;
    latCsiEl.textContent = `${latency.csi.toFixed(1)}ms`;
    latFusionEl.textContent = `${latency.fusion.toFixed(1)}ms`;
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

// ── CSI Keypoint Generator (simulated through-wall pose) ──────────────────────

function generateCsiKeypoints(elapsed, presence) {
  const sway = Math.sin(elapsed * 0.8) * 0.03;
  const breathe = Math.sin(elapsed * 1.5) * 0.005;
  const walk = Math.sin(elapsed * 1.2) * 0.02;
  const cx = 0.5 + sway;
  const cy = 0.45;
  const s = 0.25; // scale

  const kps = [
    { x: cx, y: cy - s * 0.45, confidence: presence * 0.6 },           // nose
    { x: cx - 0.015, y: cy - s * 0.47, confidence: presence * 0.5 },   // l_eye
    { x: cx + 0.015, y: cy - s * 0.47, confidence: presence * 0.5 },   // r_eye
    { x: cx - 0.03, y: cy - s * 0.44, confidence: presence * 0.4 },    // l_ear
    { x: cx + 0.03, y: cy - s * 0.44, confidence: presence * 0.4 },    // r_ear
    { x: cx - s * 0.22, y: cy - s * 0.25 + breathe, confidence: presence * 0.7 }, // l_shoulder
    { x: cx + s * 0.22, y: cy - s * 0.25 + breathe, confidence: presence * 0.7 }, // r_shoulder
    { x: cx - s * 0.28, y: cy + walk, confidence: presence * 0.55 },    // l_elbow
    { x: cx + s * 0.28, y: cy + walk, confidence: presence * 0.55 },    // r_elbow
    { x: cx - s * 0.3, y: cy + s * 0.15 - walk, confidence: presence * 0.45 },  // l_wrist
    { x: cx + s * 0.3, y: cy + s * 0.15 + walk, confidence: presence * 0.45 },  // r_wrist
    { x: cx - s * 0.12, y: cy + s * 0.25, confidence: presence * 0.65 },  // l_hip
    { x: cx + s * 0.12, y: cy + s * 0.25, confidence: presence * 0.65 },  // r_hip
    { x: cx - s * 0.14 + walk, y: cy + s * 0.5, confidence: presence * 0.55 },  // l_knee
    { x: cx + s * 0.14 - walk, y: cy + s * 0.5, confidence: presence * 0.55 },  // r_knee
    { x: cx - s * 0.12 + walk * 1.2, y: cy + s * 0.72, confidence: presence * 0.5 }, // l_ankle
    { x: cx + s * 0.12 - walk * 1.2, y: cy + s * 0.72, confidence: presence * 0.5 }, // r_ankle
  ];

  for (let i = 0; i < kps.length; i++) kps[i].name = KEYPOINT_NAMES[i];
  return kps;
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function drawPlaceholderLabel(ctx, kps, width, height) {
  const anchor = kps[0];
  if (!anchor) return;
  const text = 'placeholder · simulated WiFi pose';
  const x = Math.min(Math.max(anchor.x * width, 120), width - 120);
  const y = Math.max(anchor.y * height - 28, 18);
  ctx.save();
  ctx.globalAlpha = 1;
  // The canvas is mirrored with CSS (scaleX(-1)); flip the text back so it reads normally.
  ctx.translate(x, y);
  ctx.scale(-1, 1);
  ctx.font = '600 12px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const w = ctx.measureText(text).width + 14;
  ctx.fillStyle = 'rgba(8, 12, 20, 0.85)';
  ctx.fillRect(-w / 2, -10, w, 20);
  ctx.fillStyle = '#ffb020';
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function updatePoseState(videoKeypoints) {
  if (mode === 'csi') return setPoseState('WiFi only: the dashed skeleton is simulated, not measured.');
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
  for (const el of [csiBadgeEl, rssiBadgeEl]) {
    if (!el) continue;
    el.textContent = state === 'live' ? 'LIVE' : state === 'server-sim' ? 'SERVER (SIMULATED)' : 'SIMULATED';
    el.classList.toggle('live', state === 'live');
  }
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
  if (!rssiBarEl) return;
  const clamped = Math.max(-100, Math.min(-30, dbm));
  const pct = ((clamped + 100) / 70) * 100;
  rssiBarEl.style.width = `${pct}%`;
  rssiValueEl.textContent = `${Math.round(clamped)} dBm`;
  let quality;
  if (clamped > -50) quality = 'Excellent';
  else if (clamped > -60) quality = 'Good';
  else if (clamped > -70) quality = 'Fair';
  else if (clamped > -80) quality = 'Weak';
  else quality = 'Poor';
  rssiQualityEl.textContent = quality;
  if (clamped > -60) rssiValueEl.style.color = 'var(--green-glow)';
  else if (clamped > -75) rssiValueEl.style.color = 'var(--amber)';
  else rssiValueEl.style.color = 'var(--red-alert)';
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
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, 'rgba(0,210,120,0.3)');
  grad.addColorStop(1, 'rgba(0,210,120,0)');
  ctx.beginPath();
  for (let i = 0; i < len; i++) {
    const x = (RSSI_HISTORY_MAX - len + i) * step;
    const y = h - ((rssiHistory[i] + 100) / 70) * h;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  const lastX = (RSSI_HISTORY_MAX - 1) * step;
  const firstX = (RSSI_HISTORY_MAX - len) * step;
  ctx.lineTo(lastX, h); ctx.lineTo(firstX, h); ctx.closePath();
  ctx.fillStyle = grad; ctx.fill();
  ctx.beginPath();
  for (let i = 0; i < len; i++) {
    const x = (RSSI_HISTORY_MAX - len + i) * step;
    const y = h - ((rssiHistory[i] + 100) / 70) * h;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#00d878'; ctx.lineWidth = 1.5; ctx.stroke();
  const ly = h - ((rssiHistory[len - 1] + 100) / 70) * h;
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 300);
  ctx.beginPath(); ctx.arc(lastX, ly, 2 + pulse, 0, Math.PI * 2);
  ctx.fillStyle = '#00d878'; ctx.fill();
}

// Boot
document.addEventListener('DOMContentLoaded', init);

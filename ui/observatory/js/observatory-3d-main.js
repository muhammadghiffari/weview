/**
 * Observatory 3D — Realistic DensePose Main Orchestrator
 * Derived from RuView's ui/observatory/js/main.js (MIT, ruvnet and
 * contributors); much of the scene and animation code comes from there.
 * Reuses existing modules: DemoDataGenerator, PoseSystem, ScenarioProps,
 * PostProcessing, NebulaBackground, HudController.
 * Adds: RealisticBody meshes + CVHybridManager fusion.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { DemoDataGenerator } from './demo-data.js';
import { PostProcessing } from './post-processing.js';
import { PoseSystem } from './pose-system.js';
import { ScenarioProps } from './scenario-props.js';
import { HudController, DEFAULTS, SETTINGS_VERSION } from './hud-controller.js';
import { RealisticBody } from './realistic-body.js';
import { CVHybridManager } from './cv-hybrid-manager.js';
import { SceneMarkers } from './scene-markers.js';
import { Inspector } from './inspector.js';

const MAX_BODIES = 4;
const STORE_KEY = 'weview-observatory-settings';
const DEFAULT_SCENARIO = 'two_walking';
const PAGE_DEFAULTS = { bloom: 0.22, bloomRadius: 0.35, bloomThresh: 0.55, vignette: 0, grain: 0, chromatic: 0, exposure: 1, ambient: 0.3, field: 0.4, renderMode: 'hologram' };
const TINTS = ['#4dd9f2', '#a58bff', '#5fe0a4', '#ff8fa6'];
const BACKGROUND = 0x06080d;
const LOOK_AT = new THREE.Vector3(0.7, 0.8, -0.8);
const WIDE_VIEW = new THREE.Vector3(3.3, 3.4, 7);
const TALL_VIEW = new THREE.Vector3(6.2, 5, 8.8);
const VIEWS = {
  top: { from: new THREE.Vector3(0, 13, 0.01), at: new THREE.Vector3(0, 0, 0) },
  front: { from: new THREE.Vector3(0, 1.5, 11.5), at: new THREE.Vector3(0, 1.3, 0) },
};

// What each generated scene shows. RuView's own descriptions read like sensor
// claims, and nothing in this view is sensed.
const SCENES = {
  empty_room: 'Nobody in the room.',
  single_breathing: 'One person standing still and breathing.',
  two_walking: 'Two people walking.',
  fall_event: 'One person falls.',
  sleep_monitoring: 'One person asleep.',
  intrusion_detect: 'Someone enters an empty room.',
  gesture_control: 'One person making hand gestures.',
  crowd_occupancy: 'Four people sharing the room.',
  search_rescue: 'A search for someone behind a wall.',
  elderly_care: 'One person walking slowly.',
  fitness_tracking: 'One person exercising.',
  security_patrol: 'One person walking a patrol route.',
};

class Observatory3D {
  constructor() {
    this._canvas = document.getElementById('observatory-canvas');
    this._stage = document.getElementById('stage');
    this.settings = { ...DEFAULTS, ...PAGE_DEFAULTS, scenario: DEFAULT_SCENARIO };
    try {
      const v = localStorage.getItem('weview-settings-version');
      if (v === SETTINGS_VERSION) {
        const s = localStorage.getItem(STORE_KEY);
        if (s) Object.assign(this.settings, JSON.parse(s));
      }
    } catch {}

    // Renderer (capped DPR at 1.5 to reduce fillrate overdraw on HiDPI laptops)
    this._renderer = new THREE.WebGLRenderer({ canvas: this._canvas, antialias: true, powerPreference: 'high-performance' });
    this._renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    const [viewW, viewH] = this._viewSize();
    this._renderer.setSize(viewW, viewH);
    this._renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this._renderer.toneMappingExposure = this.settings.exposure;
    this._renderer.shadowMap.enabled = true;
    this._renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this._renderer.info.autoReset = false;

    // Scene
    this._scene = new THREE.Scene();
    this._scene.background = new THREE.Color(BACKGROUND);
    this._scene.fog = new THREE.FogExp2(BACKGROUND, 0.03);

    // Camera
    this._camera = new THREE.PerspectiveCamera(this.settings.fov, viewW / viewH, 0.1, 300);
    this._camera.position.copy(this._defaultView());
    this._camera.lookAt(LOOK_AT);

    // Controls
    this._controls = new OrbitControls(this._camera, this._canvas);
    this._controls.enableDamping = true;
    this._controls.dampingFactor = 0.06;
    this._controls.rotateSpeed = 0.75;
    this._controls.zoomSpeed = 0.85;
    this._controls.minDistance = 2;
    this._controls.maxDistance = 25;
    this._controls.maxPolarAngle = Math.PI * 0.88;
    this._controls.target.copy(LOOK_AT);
    this._controls.update();

    this._cameraTransition = null;
    this._camDesiredPos = new THREE.Vector3();
    this._camDefaultTarget = LOOK_AT.clone();
    this._controls.addEventListener('start', () => { this._cameraTransition = null; });

    this._clock = new THREE.Clock();

    // Data
    this._demoData = new DemoDataGenerator();
    this._demoData.setCycleDuration(this.settings.cycle || 30);
    const params = new URLSearchParams(window.location.search);
    const scene = params.get('scene');
    if (scene && (scene in SCENES || scene === 'auto')) this.settings.scenario = scene;
    this._demoData.setScenario(this.settings.scenario);
    this._currentData = null;

    // Build scene
    this._setupLighting();
    this._buildRoom();
    this._buildRouter();
    this._poseSystem = new PoseSystem();
    this._scenarioProps = new ScenarioProps(this._scene);
    this._buildSignalField();

    // Realistic bodies (replaces wireframe FigurePool)
    this._bodies = [];
    for (let i = 0; i < MAX_BODIES; i++) {
      const body = new RealisticBody(this._scene, this.settings.renderMode, TINTS[i]);
      this._bodies.push(body);
      this._styleBody(body);
    }

    this._markers = new SceneMarkers(this._scene, document.getElementById('labels'), TINTS);
    this._markers.addSource('Router', [-4, 1.15, -3]);
    this._markers.addSource('Sensor', [2, 1.15, 1.5]);
    this._inspector = new Inspector();

    // Post-processing (half-res bloom reduces overdraw with identical soft glow)
    this._postProcessing = new PostProcessing(this._renderer, this._scene, this._camera);
    // Tone mapping and sRGB conversion; without this pass the composer shows
    // linear values and the whole scene looks far too dark.
    this._postProcessing.composer.addPass(new OutputPass());
    this._applyPostSettings();
    this._postProcessing._bloomPass.setSize(
      Math.max(1, Math.floor(viewW * 0.5)),
      Math.max(1, Math.floor(viewH * 0.5))
    );

    // HUD
    this._hud = new HudController(this);
    // RuView's HUD module, adapted: plain scene descriptions, no good/bad
    // colouring of simulated vital signs, and settings saved under this
    // page's key instead of the original observatory's.
    // The module would caption any server feed "Live measurements", even one
    // that reports simulated data, so this page writes its own caption.
    this._hud._updateScenarioDescription = () => {};
    const setText = this._hud._setText.bind(this._hud);
    this._hud._setText = (id, value) => { if (id !== 'scenario-description') setText(id, value); };
    this._hud._setColor = () => {};
    this._hud._setBarColor = () => {};
    this._hud.updateSparkline = data => this._drawSignalTrend(data?.features?.mean_rssi);
    this._hud.saveSettings = () => this._saveSettings();
    // Patch: HudController expects _figurePool — provide no-op
    this._figurePool = { applyColors: () => {}, update: () => {} };

    // CV Hybrid
    this._cvManager = new CVHybridManager(
      document.getElementById('webcam'),
      document.getElementById('cv-skeleton-canvas')
    );
    this._cvManager.onFused = (kps, vc, wc, fc) => this._onCVFusion(vc, wc, fc);
    this._initCVUI();

    // Per-person smoothed state trackers
    this._personStates = [];
    for (let i = 0; i < MAX_BODIES; i++) {
      this._personStates.push({
        smoothX: 0, smoothY: 0, smoothZ: 0,
        smoothFacing: 0,
        currentPose: 'standing',
        targetPose: 'standing',
        poseBlend: 1.0,
        visible: false,
        fadeIn: 0,
        lastMotionScore: 0,
        initialized: false,
      });
    }

    // State
    this._autopilot = false;
    this._autoAngle = 0;
    this._fpsFrames = 0;
    this._fpsTime = 0;
    this._fpsValue = 60;
    this._frameSamples = [];
    this._showFps = false;
    this._qualityLevel = 2;
    this._primaryKeypoints = null;
    this._lastDensePoseTime = -1;
    this._lastDensePoseHasPerson = null;
    this._provenanceKey = '';
    this._lastFocusedBeforeSettings = null;

    // WebSocket (opt-in via ?ws= query param or Settings -> Data)
    this._ws = null;
    this._liveData = null;

    // Input & UI wiring
    this._initKeyboard();
    this._initBottomControls();
    this._initViewport();
    // NOTE: We don't call _hud.initSettings() because observatory-3d.html
    // has a different settings layout. We init our own settings safely.
    this._initOwnSettings();
    this._hud.initQuickSelect();
    this._initExtraSettings();
    new ResizeObserver(() => this._onResize()).observe(this._stage);

    // Expose read-only diagnostics for performance verification
    window.__observatoryMetrics = () => {
      const avgMs = this._frameSamples.length
        ? this._frameSamples.reduce((a, b) => a + b, 0) / this._frameSamples.length
        : 16.67;
      return {
        fps: this._fpsValue,
        avgFrameMs: Number(avgMs.toFixed(2)),
        drawCalls: this._renderer.info.render.calls,
        triangles: this._renderer.info.render.triangles,
        pixelRatio: this._renderer.getPixelRatio(),
      };
    };

    // Connect live WebSocket only when explicitly requested via ?ws= or saved ws config
    const wsParam = params.get('ws');
    if (wsParam) {
      this.settings.dataSource = 'ws';
      this.settings.wsUrl = wsParam;
      const dsSel = document.getElementById('opt-data-source');
      if (dsSel) dsSel.value = 'ws';
      const wsInp = document.getElementById('opt-ws-url');
      if (wsInp) wsInp.value = wsParam;
      const wsRow = document.getElementById('ws-url-row');
      if (wsRow) wsRow.style.display = 'grid';
      this._connectWS(wsParam);
    } else if (this.settings.dataSource === 'ws' && this.settings.wsUrl) {
      this._connectWS(this.settings.wsUrl);
    } else {
      this.settings.dataSource = 'demo';
    }

    this._animate();
  }

  // ---- Scene buttons ----
  _initBottomControls() {
    document.getElementById('btn-hint-orbit')?.addEventListener('click', () => this._toggleAutopilot());
    document.getElementById('btn-hint-pause')?.addEventListener('click', () => this._togglePause());
  }

  _viewSize() {
    return [Math.max(1, this._stage.clientWidth), Math.max(1, this._stage.clientHeight)];
  }

  _defaultView() {
    const [w, h] = this._viewSize();
    return w / h < 1 ? TALL_VIEW : WIDE_VIEW;
  }

  _saveSettings() {
    try {
      localStorage.setItem('weview-settings-version', SETTINGS_VERSION);
      localStorage.setItem(STORE_KEY, JSON.stringify(this.settings));
    } catch { /* storage blocked: settings last for this visit */ }
  }

  _toggleAutopilot() {
    this._autopilot = !this._autopilot;
    this._controls.enabled = !this._autopilot;
    if (this._autopilot) {
      this._cameraTransition = null;
      this._autoAngle = Math.atan2(this._camera.position.x, this._camera.position.z);
    }
    const btn = document.getElementById('btn-hint-orbit');
    if (btn) btn.setAttribute('aria-pressed', this._autopilot ? 'true' : 'false');
  }

  _cycleScenario() {
    this._demoData.cycleScenario();
  }

  _cycleRenderMode() {
    const modes = ['hologram', 'realistic', 'densepose'];
    this._setRenderMode(modes[(modes.indexOf(this.settings.renderMode) + 1) % modes.length]);
    this._saveSettings();
  }

  _setRenderMode(mode) {
    this.settings.renderMode = mode;
    for (const b of this._bodies) { b.setRenderMode(mode); this._styleBody(b); }
    const sel = document.getElementById('opt-render-mode');
    if (sel) sel.value = mode;
  }

  /** Layer switches decide what of a body is drawn, whatever its style. */
  _styleBody(body) {
    const { skeleton = true, body: solid = true } = this._layers ?? {};
    body.setBodyVisible(solid);
    body.setSkeletonOverlay(!skeleton ? 0 : this.settings.renderMode === 'hologram' || !solid ? 0.95 : 0);
  }

  /** View, layer and zoom buttons that sit on the scene. */
  _initViewport() {
    this._layers = {};
    const views = document.querySelectorAll('[data-view]');
    const mark = view => views.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    views.forEach(btn => btn.addEventListener('click', () => {
      const v = VIEWS[btn.dataset.view];
      this._startCameraTransition(v ? v.from : this._defaultView(), v ? v.at : LOOK_AT);
      mark(btn.dataset.view);
    }));
    // Moving the camera by hand leaves the preset.
    this._controls.addEventListener('start', () => mark(null));
    document.querySelectorAll('[data-layer]').forEach(btn => btn.addEventListener('click', () => {
      const on = btn.getAttribute('aria-pressed') !== 'true';
      btn.setAttribute('aria-pressed', String(on));
      const layer = btn.dataset.layer;
      if (layer === 'field') this._fieldPoints.visible = on;
      else if (layer === 'waves') this._markers.showWaves = on;
      else if (layer === 'trails') this._markers.showTrails = on;
      else { this._layers[layer] = on; this._bodies.forEach(b => this._styleBody(b)); }
    }));
    const zoom = factor => {
      const at = this._controls.target;
      const offset = this._camera.position.clone().sub(at);
      offset.setLength(Math.max(this._controls.minDistance, Math.min(this._controls.maxDistance, offset.length() * factor)));
      this._startCameraTransition(at.clone().add(offset), at);
    };
    document.getElementById('btn-zoom-in').addEventListener('click', () => zoom(0.8));
    document.getElementById('btn-zoom-out').addEventListener('click', () => zoom(1.25));
  }

  /** What the panels and tags show for each visible person. */
  _peopleInView(data, fromServer, dt) {
    const persons = data?.persons || [];
    const people = [];
    this._personStates.forEach((st, slot) => {
      const p = persons[slot];
      if (!st.visible || !st.initialized || !p) { st.lastX = undefined; return; }
      if (st.lastX !== undefined && dt > 0 && !this._demoData.paused) {
        const step = Math.hypot(st.smoothX - st.lastX, st.smoothZ - st.lastZ) / dt;
        st.speed = (st.speed ?? 0) + (Math.min(step, 4) - (st.speed ?? 0)) * 0.06;
      }
      st.lastX = st.smoothX;
      st.lastZ = st.smoothZ;
      people.push({
        slot, name: `Person ${slot + 1}`, tint: TINTS[slot], pose: p.pose || 'unknown',
        x: st.smoothX, z: st.smoothZ, speed: st.speed, headY: this._bodies[slot].headY,
      });
    });
    return people;
  }

  _updatePanels(data, live, fromServer, dt, elapsed) {
    const people = this._peopleInView(data, fromServer, dt);
    this._inspector.update({
      data, live, elapsed, paused: this._demoData.paused, scene: this._caption || '',
      // A server sends no positions; the page places the figure itself, so
      // the panel must not present that place as a reading.
      people: fromServer ? people.map(p => ({ ...p, x: NaN, z: NaN, speed: NaN })) : people,
    });
    this._markers.update(people.map(p => {
      const { x, z } = this._bodies[p.slot].floor; // keep ring and tag on the drawn body
      return { ...p, x, z, selected: p.slot === this._inspector.selected };
    }), this._camera, elapsed);
  }

  _toggleCVPanel() {
    const panel = document.getElementById('cv-inset');
    panel.open = !panel.open;
    if (panel.open) panel.scrollIntoView({ block: 'nearest' });
  }

  _togglePause() {
    this._demoData.paused = !this._demoData.paused;
    const btn = document.getElementById('btn-hint-pause');
    if (btn) btn.setAttribute('aria-pressed', String(this._demoData.paused));
  }

  _toggleSettings() {
    const dialog = document.getElementById('settings-dialog');
    if (dialog.open) dialog.close();
    else dialog.showModal(); // native modal: focus trap, Escape, focus return
  }

  _startCameraTransition(targetPos, targetLook) {
    this._autopilot = false;
    this._controls.enabled = true;
    document.getElementById('btn-hint-orbit')?.setAttribute('aria-pressed', 'false');
    this._cameraTransition = {
      targetPos: targetPos.clone(),
      targetLook: targetLook.clone(),
    };
  }

  // ---- Our own safe settings init (replaces HudController.initSettings) ----
  _initOwnSettings() {
    const dialog = document.getElementById('settings-dialog');
    document.getElementById('settings-btn').addEventListener('click', () => this._toggleSettings());
    dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });

    const s = this.settings;
    const self = this;

    // Safe range binder (skips missing elements)
    const bindRange = (id, key, applyFn) => {
      const el = document.getElementById(id);
      const valEl = document.getElementById(`${id}-val`);
      if (!el) return;
      el.value = s[key] != null ? s[key] : el.value;
      if (valEl) valEl.textContent = s[key] != null ? s[key] : el.value;
      el.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        s[key] = v;
        if (valEl) valEl.textContent = v;
        if (applyFn) applyFn(v);
        self._hud.saveSettings();
      });
    };

    bindRange('opt-exposure', 'exposure', v => { this._renderer.toneMappingExposure = v; });
    bindRange('opt-ambient', 'ambient', v => { this._ambient.intensity = v * 4.0; });
    bindRange('opt-fov', 'fov', v => {
      this._camera.fov = v;
      this._camera.updateProjectionMatrix();
    });

    // Checkboxes
    const roomEl = document.getElementById('opt-room');
    if (roomEl) {
      roomEl.checked = s.room !== false;
      roomEl.addEventListener('change', e => {
        s.room = e.target.checked;
        this._roomWire.visible = e.target.checked;
      });
    }
    // Data source
    const dsSel = document.getElementById('opt-data-source');
    if (dsSel) {
      dsSel.value = s.dataSource || 'demo';
      dsSel.addEventListener('change', e => {
        s.dataSource = e.target.value;
        const wsRow = document.getElementById('ws-url-row');
        if (wsRow) wsRow.style.display = e.target.value === 'ws' ? 'grid' : 'none';
        if (e.target.value === 'ws') {
          const url = s.wsUrl || `ws://${location.hostname || 'localhost'}:8765/ws/sensing`;
          this._connectWS(url);
        } else {
          this._disconnectWS();
        }
      });
    }

    // WS URL input
    const wsInput = document.getElementById('opt-ws-url');
    if (wsInput) {
      wsInput.value = s.wsUrl || `ws://${location.hostname || 'localhost'}:8765/ws/sensing`;
      const doConnect = () => {
        s.wsUrl = wsInput.value.trim();
        if (s.wsUrl) this._connectWS(s.wsUrl);
      };
      wsInput.addEventListener('change', doConnect);
      wsInput.addEventListener('keydown', e => { if (e.key === 'Enter') doConnect(); });
    }

    // Buttons
    const resetCamBtn = document.getElementById('btn-reset-camera');
    if (resetCamBtn) resetCamBtn.addEventListener('click', () => {
      this._startCameraTransition(this._defaultView(), LOOK_AT);
    });
    const resetBtn = document.getElementById('btn-reset-settings');
    if (resetBtn) resetBtn.addEventListener('click', () => {
      const { scenario, dataSource, wsUrl } = s;
      Object.assign(s, DEFAULTS, PAGE_DEFAULTS, { scenario, dataSource, wsUrl });
      this._setRenderMode(s.renderMode);
      const ranges = { 'opt-ambient': 'ambient', 'opt-exposure': 'exposure', 'opt-fov': 'fov' };
      for (const [id, key] of Object.entries(ranges)) {
        const el = document.getElementById(id);
        el.value = s[key];
        el.dispatchEvent(new Event('input')); // applies, shows and saves the value
      }
      const room = document.getElementById('opt-room');
      room.checked = true;
      room.dispatchEvent(new Event('change'));
    });

    this._grid.visible = s.grid !== false;
    this._roomWire.visible = s.room !== false;
  }

  // ---- Lighting ----
  _setupLighting() {
    this._ambient = new THREE.AmbientLight(0xddeeff, this.settings.ambient * 4.0);
    this._scene.add(this._ambient);
    const hemi = new THREE.HemisphereLight(0x8899bb, 0x203040, 1.5);
    this._scene.add(hemi);
    const key = new THREE.DirectionalLight(0xfff0dd, 1.8);
    key.position.set(4, 8, 3);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 20;
    key.shadow.camera.left = -7;
    key.shadow.camera.right = 7;
    key.shadow.camera.top = 7;
    key.shadow.camera.bottom = -7;
    this._scene.add(key);
    const fill = new THREE.DirectionalLight(0x99aacc, 0.8);
    fill.position.set(-5, 5, -3);
    this._scene.add(fill);
    const rim = new THREE.DirectionalLight(0x7799bb, 0.5);
    rim.position.set(0, 7, -6);
    this._scene.add(rim);
    const overhead = new THREE.PointLight(0xaabbcc, 1.5, 20, 1);
    overhead.position.set(0, 3.8, 0);
    this._scene.add(overhead);
  }

  // ---- Room ----
  _buildRoom() {
    // Two-tier lifted grid (major 1m + minor 0.5m lines) above floor plane to avoid z-fighting
    this._grid = new THREE.Group();
    this._grid.position.y = 0.004;
    const majorGrid = new THREE.GridHelper(12, 12, 0x4dd9f2, 0x8fb4d8);
    majorGrid.material.opacity = 0.06;
    majorGrid.material.transparent = true;
    majorGrid.material.depthWrite = false;
    const minorGrid = new THREE.GridHelper(12, 24, 0x8fb4d8, 0x8fb4d8);
    minorGrid.material.opacity = 0.02;
    minorGrid.material.transparent = true;
    minorGrid.material.depthWrite = false;
    this._grid.add(minorGrid, majorGrid);
    this._scene.add(this._grid);

    const boxGeo = new THREE.BoxGeometry(12, 4, 10);
    const edges = new THREE.EdgesGeometry(boxGeo);
    this._roomWire = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x6fb7cf, opacity: 0.14, transparent: true }));
    this._roomWire.position.y = 2;
    this._scene.add(this._roomWire);

    const floorGeo = new THREE.PlaneGeometry(12, 10);
    this._floorMat = new THREE.MeshStandardMaterial({
      color: 0x0c121c,
      roughness: 1 - this.settings.reflect * 0.7,
      metalness: this.settings.reflect * 0.5,
      emissive: 0x000000,
      emissiveIntensity: 0.06,
    });
    const floor = new THREE.Mesh(floorGeo, this._floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this._scene.add(floor);

    // Table
    const tableMat = new THREE.MeshStandardMaterial({ color: 0x2a3446, roughness: 0.7 });
    const table = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.6, 0.5), tableMat);
    table.position.set(-4, 0.3, -3);
    table.castShadow = true;
    this._scene.add(table);
  }

  _buildRouter() {
    this._routerGroup = new THREE.Group();
    this._routerGroup.position.set(-4, 0.92, -3);
    const bodyMat = new THREE.MeshStandardMaterial({ color: 0x55627a, roughness: 0.5, metalness: 0.2 });
    this._routerGroup.add(new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.12, 0.35), bodyMat));
    for (let i = -1; i <= 1; i++) {
      const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.35), bodyMat);
      ant.position.set(i * 0.2, 0.24, 0);
      ant.rotation.z = i * 0.15;
      this._routerGroup.add(ant);
    }
    this._routerLed = new THREE.Mesh(new THREE.SphereGeometry(0.025), new THREE.MeshBasicMaterial({ color: 0xeceeed, transparent: true }));
    this._routerLed.position.set(0.22, 0.07, 0.18);
    this._routerGroup.add(this._routerLed);
    this._routerLight = new THREE.PointLight(0xffffff, 0.6, 4);
    this._routerLight.position.set(0, 0.3, 0);
    this._routerGroup.add(this._routerLight);
    this._scene.add(this._routerGroup);
  }

  _buildSignalField() {
    const gs = 20, count = gs * gs;
    const positions = new Float32Array(count * 3);
    this._fieldColors = new Float32Array(count * 3);
    for (let iz = 0; iz < gs; iz++) for (let ix = 0; ix < gs; ix++) {
      const idx = iz * gs + ix;
      positions[idx * 3] = (ix - gs / 2) * 0.6;
      positions[idx * 3 + 1] = 0.02;
      positions[idx * 3 + 2] = (iz - gs / 2) * 0.5;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(this._fieldColors, 3));
    this._fieldMat = new THREE.PointsMaterial({ size: 0.35, vertexColors: true, transparent: true, opacity: this.settings.field, blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true });
    this._fieldPoints = new THREE.Points(geo, this._fieldMat);
    this._scene.add(this._fieldPoints);
  }

  // ---- Apply settings ----
  _applyPostSettings() {
    const pp = this._postProcessing;
    pp._bloomPass.strength = this.settings.bloom;
    pp._bloomPass.radius = this.settings.bloomRadius;
    pp._bloomPass.threshold = this.settings.bloomThresh;
    pp._vignettePass.uniforms.uVignetteStrength.value = this.settings.vignette;
    pp._vignettePass.uniforms.uGrainStrength.value = this.settings.grain;
    pp._vignettePass.uniforms.uChromaticStrength.value = this.settings.chromatic;
    pp._vignettePass.uniforms.uWarmth.value = 0;
  }
  _applyColors() {} // No wireframe colors needed

  // ---- CV UI ----
  _initCVUI() {
    const startBtn = document.getElementById('cv-start-camera');
    const noCamera = document.getElementById('cv-no-camera');
    if (startBtn) startBtn.addEventListener('click', async () => {
      const message = document.getElementById('cv-message');
      startBtn.disabled = true;
      if (message) message.textContent = 'Waiting for the camera and the pose model\u2026';
      const ok = await this._cvManager.startCamera();
      startBtn.disabled = false;
      if (ok && noCamera) noCamera.style.display = 'none';
      else {
        startBtn.textContent = 'Try again';
        if (message) message.textContent = 'The webcam did not start. Check the camera permission in your browser.';
      }
    });
    document.querySelectorAll('.cv-mode-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.cv-mode-btn').forEach(b => {
          b.classList.remove('active');
          b.setAttribute('aria-pressed', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        this._cvManager.setMode(btn.dataset.mode);
      });
    });
  }
  _onCVFusion(vc, wc, fc) {
    const pct = v => Math.round(v * 100) + '%';
    const set = (id, w) => {
      const e = document.getElementById(id);
      if (e) e.style.width = pct(w);
      const v = document.getElementById(id.replace('bar', 'val'));
      if (v) v.textContent = pct(w);
    };
    set('fusion-video-bar', vc);
    set('fusion-wifi-bar', wc);
    set('fusion-fused-bar', fc);
  }

  // ---- Extra settings for 3D ----
  _initExtraSettings() {
    const rmSel = document.getElementById('opt-render-mode');
    rmSel.value = this.settings.renderMode;
    rmSel.addEventListener('change', e => { this._setRenderMode(e.target.value); this._saveSettings(); });
  }
  // ---- Keyboard ----
  _initKeyboard() {
    window.addEventListener('keydown', e => {
      if (document.getElementById('settings-dialog').open || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target?.closest?.('input, textarea, select')) return;
      if (e.key === ' ' && e.target?.closest?.('button, a, summary')) return;

      switch (e.key.toLowerCase()) {
        case 'a': this._toggleAutopilot(); break;
        case 'd': this._cycleScenario(); break;
        case 'f': {
          this._showFps = !this._showFps;
          const fpsEl = document.getElementById('fps-counter');
          if (fpsEl) fpsEl.style.display = this._showFps ? 'block' : 'none';
          break;
        }
        case 's': this._toggleSettings(); break;
        case 'r': this._cycleRenderMode(); break;
        case 'v': this._toggleCVPanel(); break;
        case ' ': e.preventDefault(); this._togglePause(); break;
      }
    });
  }

  // ---- WebSocket Live Data ----
  _connectWS(url) {
    this._disconnectWS();
    if (!url || url.trim() === '') return;
    const wsUrl = url.startsWith('ws') ? url : url.replace(/^http/, 'ws') + '/ws/sensing';
    console.log('[Observatory3D] Connecting WebSocket →', wsUrl);
    try {
      this._ws = new WebSocket(wsUrl);
      this._ws.onopen = () => {
        console.log('[Observatory3D] ✓ WebSocket LIVE');
        this.settings.dataSource = 'ws';
        const dsSel = document.getElementById('opt-data-source');
        if (dsSel) dsSel.value = 'ws';
        // Reset all person state so stale demo positions don't bleed in
        for (const st of this._personStates) st.initialized = false;
      };
      this._ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          const msgType = msg.msg_type || msg.type || '';
          if (msgType !== 'sensing_update') return;
          this._liveData = this._transformSensingUpdate(msg);
        } catch (e) {
          console.warn('[Observatory3D] WS parse error', e);
        }
      };
      this._ws.onclose = () => {
        console.log('[Observatory3D] WebSocket closed → demo mode');
        this._ws = null;
        this._liveData = null;
        this.settings.dataSource = 'demo';
        const dsSel = document.getElementById('opt-data-source');
        if (dsSel) dsSel.value = 'demo';
      };
      this._ws.onerror = (e) => {
        console.warn('[Observatory3D] WebSocket error', e.message || e);
      };
    } catch (e) {
      console.warn('[Observatory3D] Failed to open WebSocket', e);
    }
  }

  _disconnectWS() {
    if (this._ws) { this._ws.close(); this._ws = null; }
    this._liveData = null;
  }

  // Signal history for position inference (initialized once)
  _initSignalHistory() {
    if (this._sigHist) return;
    this._sigHist = {
      rssiHistory: [],
      varianceHistory: [],
      motionHistory: [],
      posX: 0,
      posZ: 0,
      velX: 0,
      velZ: 0,
      facing: 0,
      wanderPhase: 0,
      lastTimestamp: 0,
      frameCount: 0,
    };
  }

  _transformSensingUpdate(msg) {
    this._initSignalHistory();
    const sh = this._sigHist;

    const cls   = msg.classification || {};
    const feat  = msg.features || {};
    const nodes = msg.nodes || [];

    const isPresent   = cls.presence === true;
    const motionLevel = cls.motion_level || 'absent';
    const confidence  = cls.confidence  || 0;
    const now = msg.timestamp || Date.now() / 1000;
    const dt  = sh.lastTimestamp > 0 ? Math.min(now - sh.lastTimestamp, 2) : 0.5;
    sh.lastTimestamp = now;
    sh.frameCount++;

    // ---- Track signal history (keep last 20 samples) ----
    const rssi     = feat.mean_rssi || -50;
    const variance = feat.variance  || 0;
    const motionBP = feat.motion_band_power || 0;

    sh.rssiHistory.push(rssi);
    sh.varianceHistory.push(variance);
    sh.motionHistory.push(motionBP);
    if (sh.rssiHistory.length > 20) sh.rssiHistory.shift();
    if (sh.varianceHistory.length > 20) sh.varianceHistory.shift();
    if (sh.motionHistory.length > 20) sh.motionHistory.shift();

    // ---- Infer position from signal dynamics ----
    const rssiDelta = sh.rssiHistory.length > 1
      ? rssi - sh.rssiHistory[sh.rssiHistory.length - 2]
      : 0;
    const varMean = sh.varianceHistory.reduce((a, b) => a + b, 0) / sh.varianceHistory.length;

    const speed = Math.min(0.8, motionBP * 4);

    if (isPresent && motionLevel === 'present_moving') {
      const radialPush = rssiDelta * 0.15;
      const lateralPush = (variance - varMean) * 0.08;

      sh.velX += (radialPush + lateralPush * Math.cos(sh.wanderPhase)) * dt;
      sh.velZ += (lateralPush * Math.sin(sh.wanderPhase) - radialPush * 0.3) * dt;

      sh.wanderPhase += dt * (0.3 + motionBP * 0.5);
      sh.velX += Math.cos(sh.wanderPhase * 0.7) * speed * 0.04 * dt;
      sh.velZ += Math.sin(sh.wanderPhase * 1.1) * speed * 0.04 * dt;
    } else if (isPresent) {
      sh.wanderPhase += dt * 0.1;
      sh.velX += Math.sin(sh.wanderPhase * 2.3) * 0.001 * dt;
      sh.velZ += Math.cos(sh.wanderPhase * 1.7) * 0.001 * dt;
    }

    const damping = isPresent && motionLevel === 'present_moving' ? 0.92 : 0.97;
    sh.velX *= damping;
    sh.velZ *= damping;
    sh.posX += sh.velX;
    sh.posZ += sh.velZ;

    sh.posX = Math.max(-4, Math.min(4, sh.posX));
    sh.posZ = Math.max(-3, Math.min(3, sh.posZ));

    const speedMag = Math.sqrt(sh.velX * sh.velX + sh.velZ * sh.velZ);
    if (speedMag > 0.003) {
      sh.facing = Math.atan2(sh.velX, sh.velZ);
    }

    let pose = 'standing';
    let motionScore = 10;
    if (!isPresent) {
      pose = 'standing';
      motionScore = 0;
    } else if (motionLevel === 'present_moving') {
      motionScore = Math.min(100, motionBP * 300);
      pose = 'walking';
    } else {
      motionScore = Math.min(20, motionBP * 80);
      pose = 'standing';
    }

    // Vital signs are only what the server measured; never derive them here.
    const breathFreqHz = feat.dominant_freq_hz || 0;
    const rawVs = (msg.vital_signs && typeof msg.vital_signs === 'object') ? msg.vital_signs : null;
    const hrVal = rawVs && Number.isFinite(rawVs.heart_rate_bpm) && rawVs.heart_rate_bpm > 0 ? rawVs.heart_rate_bpm : 0;
    const brVal = rawVs && Number.isFinite(rawVs.breathing_rate_bpm) && rawVs.breathing_rate_bpm > 0 ? rawVs.breathing_rate_bpm : 0;

    // ---- Build persons ----
    const persons = [];
    if (isPresent) {
      persons.push({
        id: 'live_0',
        position: [sh.posX, 0, sh.posZ],
        pose,
        motion_score: motionScore,
        facing: sh.facing,
        confidence,
        keypoints: [],
      });
    }

    return {
      type: 'sensing_update',
      timestamp: now,
      source: msg.source || 'live',
      _hasServerVitals: Boolean(rawVs),
      classification: {
        presence: isPresent,
        motion_level: motionLevel,
        confidence,
        fall_detected: false,
      },
      features: {
        mean_rssi:            rssi,
        variance:             variance,
        motion_band_power:    motionBP,
        breathing_band_power: feat.breathing_band_power || 0,
        dominant_freq_hz:     breathFreqHz,
        spectral_power:       feat.spectral_power || 0,
      },
      vital_signs: rawVs ? { ...rawVs, heart_rate_bpm: hrVal, breathing_rate_bpm: brVal } : {},
      signal_field: msg.signal_field || null,
      nodes,
      persons,
      estimated_persons: msg.estimated_persons ?? (isPresent ? 1 : 0),
    };
  }

  _updateProvenanceUI(live, fromServer, hasServerHr) {
    const key = `${live}|${fromServer}|${hasServerHr}`;
    if (key === this._provenanceKey) return;
    this._provenanceKey = key;

    const kind = live ? 'live' : 'sim';
    const main = document.getElementById('data-source');
    main.className = `source source--${kind}`;
    document.getElementById('data-source-text').textContent = live ? 'Live from your sensing server' : 'Simulated data';
    document.getElementById('data-source-detail').textContent = live
      ? 'Readings come from the server. It sends no positions: this page places the figure.'
      : fromServer ? 'Your sensing server is connected, but it reports simulated data.'
        : 'Nothing here comes from a sensor. Bodies and positions are illustrative.';
    const signal = document.getElementById('signal-source');
    signal.className = `source source--${kind}`;
    signal.textContent = live ? 'From server' : 'Simulated';
    document.getElementById('vitals-note').hidden = hasServerHr;
    this._setFieldTint(live);
    this._trendLive = live;
    this._trend = [];
    this._inspector.reset();
    this._markers.clearTrails();
    document.getElementById('person-panel').classList.toggle('is-live', live);
  }

  // ---- Animation Loop ----
  _animate() {
    requestAnimationFrame(() => this._animate());
    const rawDelta = this._clock.getDelta();
    const dt = Math.min(rawDelta, 0.1);
    const elapsed = this._clock.getElapsedTime();

    this._frameSamples.push(rawDelta * 1000);
    if (this._frameSamples.length > 120) this._frameSamples.shift();

    // Data source: prefer live WS, fall back to demo
    const fromServer = this.settings.dataSource === 'ws' && !!this._liveData;
    if (fromServer) {
      this._currentData = this._liveData;
      this._demoData.update(0);
    } else {
      this._currentData = this._demoData.update(dt);
    }
    const data = this._currentData;
    const live = fromServer && !/simulat/i.test(this._liveData.source || '');
    this._hud.updateSource(live ? 'live' : 'demo');

    const hasServerVitals = fromServer && !!data._hasServerVitals;
    const hasServerHr = hasServerVitals && Number.isFinite(data.vital_signs?.heart_rate_bpm) && data.vital_signs.heart_rate_bpm > 0;
    this._updateProvenanceUI(live, fromServer, hasServerHr);

    // Heart rate stays "--" unless the server actually sent vital_signs
    const hudData = hasServerVitals
      ? data
      : { ...data, vital_signs: { ...(data?.vital_signs || {}), heart_rate_bpm: 0 } };

    // Updates
    this._scenarioProps.update(data, this._demoData.currentScenario);
    this._updateBodies(data, elapsed);
    this._updateSignalField(data);
    this._hud.updateHUD(hudData, this._demoData);
    this._updateCaption(live, fromServer, data);
    this._updatePanels(data, live, fromServer, dt, elapsed);
    this._hud.updateSparkline(data);
    this._updateDensePoseCanvas(elapsed);

    // Router LED pulses faster when live data arriving
    const ledFreq = fromServer ? 12 : 8;
    this._routerLed.material.opacity = 0.5 + 0.5 * Math.sin(elapsed * ledFreq);
    this._routerLight.intensity = 0.3 + 0.2 * Math.sin(elapsed * 3);

    // Smooth camera easing (autopilot or reset transition)
    if (this._cameraTransition) {
      const alpha = 1 - Math.exp(-6.5 * dt);
      this._camera.position.lerp(this._cameraTransition.targetPos, alpha);
      this._controls.target.lerp(this._cameraTransition.targetLook, alpha);
      if (
        this._camera.position.distanceToSquared(this._cameraTransition.targetPos) < 0.0004 &&
        this._controls.target.distanceToSquared(this._cameraTransition.targetLook) < 0.0004
      ) {
        this._camera.position.copy(this._cameraTransition.targetPos);
        this._controls.target.copy(this._cameraTransition.targetLook);
        this._cameraTransition = null;
      }
    } else if (this._autopilot) {
      this._autoAngle += dt * this.settings.orbitSpeed;
      const r = 9;
      this._camDesiredPos.set(
        Math.sin(this._autoAngle) * r,
        4 + Math.sin(this._autoAngle * 0.5),
        Math.cos(this._autoAngle) * r
      );
      const camAlpha = 1 - Math.exp(-3.5 * dt);
      this._camera.position.lerp(this._camDesiredPos, camAlpha);
      this._controls.target.lerp(this._camDefaultTarget, camAlpha);
    }
    this._controls.update();
    this._postProcessing.update(elapsed);
    this._renderer.info.reset();
    this._postProcessing.render();

    this._updateFPS(dt);
  }

  // ---- Body Updates (with heavy smoothing for realistic motion) ----
  _updateBodies(data, elapsed) {
    const persons = data?.persons || [];
    const vs = data?.vital_signs || {};
    const isPresent = data?.classification?.presence || false;
    const breathBpm = vs.breathing_rate_bpm || 0;
    const breathPulse = breathBpm > 0 ? Math.sin(elapsed * Math.PI * 2 * (breathBpm / 60)) * 0.012 : 0;
    this._primaryKeypoints = null;

    for (let i = 0; i < this._bodies.length; i++) {
      const st = this._personStates[i];

      if (i < persons.length && isPresent) {
        const p = persons[i];
        const rawX = p.position?.[0] || 0;
        const rawY = p.position?.[1] || 0;
        const rawZ = p.position?.[2] || 0;
        const rawFacing = p.facing || 0;
        const rawPose = p.pose || 'standing';
        const rawMotion = p.motion_score || 0;

        if (!st.initialized) {
          st.smoothX = rawX;
          st.smoothY = rawY;
          st.smoothZ = rawZ;
          st.smoothFacing = rawFacing;
          st.currentPose = rawPose;
          st.targetPose = rawPose;
          st.lastMotionScore = rawMotion;
          st.initialized = true;
          st.fadeIn = 0;
        }

        const motionFactor = Math.min(1, rawMotion / 100);
        const posLerp = 0.02 + motionFactor * 0.04;

        const dx = rawX - st.smoothX;
        const dz = rawZ - st.smoothZ;
        const jumpDist = Math.sqrt(dx * dx + dz * dz);
        if (jumpDist > 2.0) {
          st.smoothX = rawX;
          st.smoothZ = rawZ;
        } else {
          st.smoothX += (rawX - st.smoothX) * posLerp;
          st.smoothZ += (rawZ - st.smoothZ) * posLerp;
        }
        st.smoothY += (rawY - st.smoothY) * posLerp;

        let facingDiff = rawFacing - st.smoothFacing;
        while (facingDiff > Math.PI) facingDiff -= Math.PI * 2;
        while (facingDiff < -Math.PI) facingDiff += Math.PI * 2;
        st.smoothFacing += facingDiff * 0.04;

        st.lastMotionScore += (rawMotion - st.lastMotionScore) * 0.05;

        if (rawPose !== st.targetPose) {
          st.targetPose = rawPose;
          st.poseBlend = 0;
        }
        st.poseBlend = Math.min(1, st.poseBlend + 0.025);
        if (st.poseBlend >= 0.5) {
          st.currentPose = st.targetPose;
        }

        if (!st.visible) st.fadeIn = 0;
        st.fadeIn = Math.min(1, st.fadeIn + 0.03);
        st.visible = true;

        const smoothPerson = {
          ...p,
          position: [st.smoothX, st.smoothY, st.smoothZ],
          facing: st.smoothFacing,
          pose: st.currentPose,
          motion_score: st.lastMotionScore,
        };

        const kps = this._poseSystem.generateKeypoints(smoothPerson, elapsed, breathPulse);
        this._bodies[i].show(true);
        this._bodies[i].applyKeypoints(kps, 0.12);

        if (i === 0) {
          this._primaryKeypoints = kps;
          this._cvManager.setWifiKeypoints(kps, data?.classification?.confidence || 0.5);
        }
      } else {
        if (st.visible) {
          st.fadeIn = Math.max(0, st.fadeIn - 0.02);
          if (st.fadeIn <= 0) {
            st.visible = false;
            st.initialized = false;
            this._bodies[i].show(false);
          }
        } else {
          this._bodies[i].show(false);
        }
      }
    }
  }

  _updateDensePoseCanvas(elapsed) {
    const dpCanvas = document.getElementById('densepose-canvas');
    if (!dpCanvas || dpCanvas.offsetParent === null) return;
    const hasPerson = Boolean(this._primaryKeypoints);
    if (
      hasPerson === this._lastDensePoseHasPerson &&
      this._lastDensePoseTime >= 0 &&
      elapsed - this._lastDensePoseTime < 0.05
    ) {
      return;
    }
    this._lastDensePoseTime = elapsed;
    this._lastDensePoseHasPerson = hasPerson;
    this._cvManager.renderDensePoseCanvas(dpCanvas, this._primaryKeypoints);
  }

  _drawSignalTrend(rssi) {
    const canvas = document.getElementById('rssi-sparkline');
    if (!Number.isFinite(rssi) || !canvas) return;
    this._trend ??= [];
    if (!this._demoData.paused) this._trend.push(rssi);
    if (this._trend.length > 240) this._trend.shift();
    const ctx = canvas.getContext('2d');
    const { width: w, height: h } = canvas;
    ctx.clearRect(0, 0, w, h);
    ctx.beginPath();
    this._trend.forEach((v, i) => {
      const y = h - Math.max(0, Math.min(1, (v + 80) / 60)) * h;
      ctx.lineTo((i / 239) * w, y);
    });
    ctx.strokeStyle = this._trendLive ? '#5fe0a4' : '#f5b84f';
    ctx.lineWidth = 1.5;
    ctx.setLineDash(this._trendLive ? [] : [5, 3]);
    ctx.stroke();
  }

  _updateCaption(live, fromServer, data) {
    let text = SCENES[this._demoData.currentScenario] || '';
    if (fromServer) {
      const level = String(data.classification?.motion_level || 'unknown').replaceAll('_', ' ');
      text = `${live ? 'The server reports' : 'The server reports, from simulated data'}: ${level}.`;
    }
    if (text === this._caption) return;
    this._caption = text;
    document.getElementById('scenario-description').textContent = text;
  }

  /** Amber while simulated, green when a server supplies the field. */
  _setFieldTint(live) {
    this._fieldTint = live ? [0.25, 0.75, 0.45] : [0.95, 0.6, 0.18];
  }

  _updateSignalField(data) {
    const field = data?.signal_field?.values;
    if (!field) return;
    const count = Math.min(field.length, 400);
    const [r, g, b] = this._fieldTint;
    for (let i = 0; i < count; i++) {
      const v = Math.min(1, field[i] || 0);
      this._fieldColors[i * 3] = r * v;
      this._fieldColors[i * 3 + 1] = g * v;
      this._fieldColors[i * 3 + 2] = b * v;
    }
    this._fieldPoints.geometry.attributes.color.needsUpdate = true;
  }

  _updateFPS(dt) {
    this._fpsFrames++;
    this._fpsTime += dt;
    if (this._fpsTime >= 1) {
      this._fpsValue = Math.round(this._fpsFrames / this._fpsTime);
      this._fpsFrames = 0;
      this._fpsTime = 0;
      if (this._showFps) {
        const fpsEl = document.getElementById('fps-counter');
        if (fpsEl) fpsEl.textContent = `${this._fpsValue} FPS`;
      }
    }
  }

  _onResize() {
    const [w, h] = this._viewSize();
    this._camera.aspect = w / h;
    this._camera.updateProjectionMatrix();
    this._renderer.setSize(w, h);
    this._postProcessing.resize(w, h);
    this._postProcessing._bloomPass.setSize(Math.max(1, Math.floor(w * 0.5)), Math.max(1, Math.floor(h * 0.5)));
  }
}

new Observatory3D();

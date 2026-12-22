/**
 * WeView: the live scene behind the landing page title. Same simulated people
 * and markers as the 3D observatory, without its panels or post-processing.
 *
 * The page works without it: the picture in the hero stays until the first
 * frame is drawn, and remains if WebGL or the CDN is missing or the visitor
 * prefers reduced motion. Nothing is drawn while the hero is off screen.
 */
import * as THREE from 'three';
import { DemoDataGenerator } from './demo-data.js';
import { PoseSystem } from './pose-system.js';
import { RealisticBody } from './realistic-body.js';
import { SceneMarkers } from './scene-markers.js';

const TINTS = ['#4dd9f2', '#a58bff'];
const FIELD = 20;
const LOOK_AT = new THREE.Vector3(-0.2, 0.95, -0.4);

export function startHeroScene(host) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.6;
  host.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x07090e, 0.045);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  scene.add(new THREE.HemisphereLight(0x9fc4e8, 0x1a2436, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.4);
  key.position.set(4, 8, 3);
  scene.add(key);

  const grid = new THREE.GridHelper(24, 24, 0x4dd9f2, 0x8fb4d8);
  Object.assign(grid.material, { transparent: true, opacity: 0.13, depthWrite: false });
  scene.add(grid);

  const positions = new Float32Array(FIELD * FIELD * 3);
  const colors = new Float32Array(FIELD * FIELD * 3);
  for (let z = 0; z < FIELD; z++) for (let x = 0; x < FIELD; x++) {
    positions.set([(x - FIELD / 2) * 0.6, 0.02, (z - FIELD / 2) * 0.5], (z * FIELD + x) * 3);
  }
  const fieldGeo = new THREE.BufferGeometry();
  fieldGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  fieldGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  scene.add(new THREE.Points(fieldGeo, new THREE.PointsMaterial({
    size: 0.17, vertexColors: true, transparent: true, opacity: 0.75, blending: THREE.AdditiveBlending, depthWrite: false })));

  const data = new DemoDataGenerator();
  data.setScenario('two_walking');
  const poses = new PoseSystem();
  const bodies = TINTS.map(tint => {
    const body = new RealisticBody(scene, 'hologram', tint);
    body.setSkeletonOverlay(0.95);
    return body;
  });
  const markers = new SceneMarkers(scene, host, TINTS);
  markers.addSource('Router', [-4, 1.15, -3]);
  markers.addSource('Sensor', [2.3, 1.15, -2.4]);

  const resize = () => {
    const w = Math.max(1, host.clientWidth), h = Math.max(1, host.clientHeight);
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(host);
  resize();

  // The camera drifts slowly and leans a little towards the pointer.
  const pointer = { x: 0, y: 0 }, lean = { x: 0, y: 0 };
  window.addEventListener('pointermove', e => {
    pointer.x = e.clientX / window.innerWidth - 0.5;
    pointer.y = e.clientY / window.innerHeight - 0.5;
  }, { passive: true });

  let elapsed = 0, last = 0, frame = 0, drawn = false;
  const tick = now => {
    frame = requestAnimationFrame(tick);
    const dt = Math.min((now - (last || now)) / 1000, 0.1);
    last = now;
    elapsed += dt;

    const current = data.update(dt);
    const people = [];
    bodies.forEach((body, slot) => {
      const person = current.persons[slot];
      body.show(Boolean(person));
      if (!person) return;
      body.applyKeypoints(poses.generateKeypoints(person, elapsed, 0), 0.15);
      people.push({ slot, name: `Person ${slot + 1}`, x: body.floor.x, z: body.floor.z, headY: body.headY, selected: false });
    });
    const values = current.signal_field?.values || [];
    for (let i = 0; i < FIELD * FIELD; i++) {
      const v = Math.min(1, values[i] || 0);
      colors.set([0.95 * v, 0.6 * v, 0.18 * v], i * 3);
    }
    fieldGeo.attributes.color.needsUpdate = true;

    const ease = 1 - Math.exp(-3 * dt);
    lean.x += (pointer.x - lean.x) * ease;
    lean.y += (pointer.y - lean.y) * ease;
    const angle = 0.5 + Math.sin(elapsed * 0.09) * 0.28 + lean.x * 0.3;
    const distance = camera.aspect < 1.2 ? 9.5 : 7.8;
    camera.position.set(Math.sin(angle) * distance, 3 + lean.y * 0.9, Math.cos(angle) * distance);
    camera.lookAt(LOOK_AT);
    camera.updateMatrixWorld();
    markers.update(people, camera, elapsed);
    renderer.render(scene, camera);
    if (!drawn) { drawn = true; host.classList.add('is-live'); }
  };

  new IntersectionObserver(([entry]) => {
    cancelAnimationFrame(frame);
    if (entry.isIntersecting) { last = 0; frame = requestAnimationFrame(tick); }
  }).observe(host);
}

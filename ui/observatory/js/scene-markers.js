/**
 * WeView: what the 3D page draws around the simulated people. A ring and a
 * trail on the floor per person, radio waves leaving the router and the
 * sensor, and HTML name tags that follow points in the scene.
 */
import * as THREE from 'three';

const TRAIL_POINTS = 90;
const WAVES = 3;

export class SceneMarkers {
  constructor(scene, labelHost, tints) {
    this._scene = scene;
    this._host = labelHost;
    this._v = new THREE.Vector3();
    this.showWaves = true;
    this.showTrails = true;

    this._people = tints.map(tint => {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.36, 0.385, 48),
        new THREE.MeshBasicMaterial({ color: tint, transparent: true, depthWrite: false }));
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.012;
      const positions = new Float32Array(TRAIL_POINTS * 3);
      const colors = new Float32Array(TRAIL_POINTS * 3);
      const c = new THREE.Color(tint);
      for (let i = 0; i < TRAIL_POINTS; i++) c.clone().multiplyScalar(i / TRAIL_POINTS).toArray(colors, i * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const trail = new THREE.Line(geo, new THREE.LineBasicMaterial({
        vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
      trail.frustumCulled = false;
      ring.visible = trail.visible = false;
      scene.add(ring, trail);
      return { ring, trail, points: [], label: this._label('tag', tint), sampledAt: 0 };
    });
    this._sources = [];
  }

  /** A device that sends or receives: a dot, a stem, a name and waves. */
  addSource(name, position) {
    const at = new THREE.Vector3(...position);
    const color = 0x9fb0c8;
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), new THREE.MeshBasicMaterial({ color: 0xf3f6fc }));
    dot.position.copy(at);
    const stem = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([at, new THREE.Vector3(at.x, 0, at.z)]),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.35 }));
    const waves = Array.from({ length: WAVES }, () => {
      const wave = new THREE.Mesh(
        new THREE.RingGeometry(0.98, 1, 96),
        new THREE.MeshBasicMaterial({ color, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
      wave.position.copy(at);
      return wave;
    });
    this._scene.add(dot, stem, ...waves);
    const label = this._label('tag tag--device');
    label.textContent = name;
    this._sources.push({ at, waves, label });
  }

  _label(className, tint) {
    const el = document.createElement('div');
    el.className = className;
    if (tint) el.style.setProperty('--tint', tint);
    el.hidden = true;
    this._host.append(el);
    return el;
  }

  clearTrails() {
    for (const p of this._people) p.points.length = 0;
  }

  /** people: [{ slot, x, z, headY, name, selected }] of everyone visible. */
  update(people, camera, elapsed) {
    const { clientWidth: w, clientHeight: h } = this._host;
    const seen = new Map(people.map(p => [p.slot, p]));

    this._people.forEach((marker, slot) => {
      const p = seen.get(slot);
      marker.ring.visible = Boolean(p);
      marker.trail.visible = Boolean(p) && this.showTrails && marker.points.length > 1;
      if (!p) { marker.points.length = 0; marker.label.hidden = true; return; }
      marker.ring.position.x = p.x;
      marker.ring.position.z = p.z;
      marker.ring.material.opacity = p.selected ? 0.95 : 0.35;
      if (elapsed - marker.sampledAt > 0.05) {
        marker.sampledAt = elapsed;
        marker.points.push([p.x, 0.02, p.z]);
        if (marker.points.length > TRAIL_POINTS) marker.points.shift();
        const attr = marker.trail.geometry.attributes.position;
        const first = marker.points[0];
        const pad = TRAIL_POINTS - marker.points.length;
        for (let i = 0; i < TRAIL_POINTS; i++) attr.setXYZ(i, ...(i < pad ? first : marker.points[i - pad]));
        attr.needsUpdate = true;
      }
      if (marker.label.textContent !== p.name) marker.label.textContent = p.name;
      marker.label.classList.toggle('tag--selected', p.selected);
      this._place(marker.label, this._v.set(p.x, p.headY + 0.3, p.z), camera, w, h);
    });

    for (const s of this._sources) {
      s.waves.forEach((wave, i) => {
        const phase = (elapsed * 0.28 + i / WAVES) % 1;
        wave.visible = this.showWaves;
        wave.scale.setScalar(0.08 + phase * 1.5);
        wave.material.opacity = (1 - phase) ** 2 * 0.35;
        wave.quaternion.copy(camera.quaternion);
      });
      this._place(s.label, this._v.set(s.at.x, s.at.y + 0.22, s.at.z), camera, w, h);
    }
  }

  _place(el, point, camera, w, h) {
    point.project(camera);
    el.hidden = point.z > 1 || Math.abs(point.x) > 1 || Math.abs(point.y) > 1;
    if (!el.hidden) {
      el.style.transform = `translate(${((point.x + 1) / 2 * w).toFixed(1)}px, ${((1 - point.y) / 2 * h).toFixed(1)}px) translate(-50%, -100%)`;
    }
  }
}

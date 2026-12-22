/**
 * WeView: the panels beside the 3D scene. They only show values that exist in
 * the current frame; anything a server does not send stays "--".
 */
const POSES = {
  walking: 'Walking', standing: 'Standing', sitting: 'Sitting', lying: 'Lying down', gesturing: 'Gesturing',
  exercising: 'Exercising', crouching: 'Crouching', falling: 'Falling', fallen: 'On the floor', alert: 'Alert', unknown: 'Unclear',
};
const SIM = [245, 184, 79];
const LIVE = [95, 224, 164];
const HISTORY_ROWS = 72;
const RING_LENGTH = 2 * Math.PI * 20;
const $ = id => document.getElementById(id);
const text = (id, value) => { const el = $(id); if (el.textContent !== value) el.textContent = value; };
const metres = v => (Number.isFinite(v) ? `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)} m` : '--');

export const poseName = pose => POSES[pose] || String(pose || 'unknown').replaceAll('_', ' ');

export class Inspector {
  constructor() {
    this.selected = 0;
    this._cardsKey = '';
    this._events = [];
    this._rows = [];
    this._mode = 'now';
    this._buffer = document.createElement('canvas');
    document.querySelectorAll('[data-chart]').forEach(btn => btn.addEventListener('click', () => {
      this._mode = btn.dataset.chart;
      document.querySelectorAll('[data-chart]').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
    }));
    $('people-cards').addEventListener('click', e => {
      const card = e.target.closest('button');
      if (card) this.selected = Number(card.dataset.slot);
    });
  }

  /** people: [{ slot, name, tint, pose, x, z, speed, motion }] */
  update({ data, people, live, scene, paused, elapsed }) {
    if (!people.some(p => p.slot === this.selected)) this.selected = people[0]?.slot ?? 0;
    this._renderCards(people);
    this._renderPerson(people.find(p => p.slot === this.selected), data);
    this._trackEvents(people, data, scene);
    if (!paused && elapsed - (this._sampledAt ?? -1) > 0.1) {
      this._sampledAt = elapsed;
      this._drawSubcarriers(data?.nodes?.[0]?.amplitude, live);
    }
  }

  reset() {
    this._rows = [];
    this._last = null;
  }

  _renderCards(people) {
    const key = people.map(p => `${p.slot}:${p.pose}`).join() + `|${this.selected}`;
    if (key === this._cardsKey) return;
    this._cardsKey = key;
    const host = $('people-cards');
    const focused = host.contains(document.activeElement) ? document.activeElement.dataset.slot : null;
    host.replaceChildren(...people.map(p => {
      const card = document.createElement('button');
      card.type = 'button';
      card.dataset.slot = p.slot;
      card.setAttribute('aria-pressed', String(p.slot === this.selected));
      card.style.setProperty('--tint', p.tint);
      const name = document.createElement('b');
      name.textContent = p.name;
      const pose = document.createElement('span');
      pose.textContent = poseName(p.pose);
      card.append(name, pose);
      return card;
    }));
    if (focused !== null) host.querySelector(`[data-slot="${focused}"]`)?.focus();
  }

  _renderPerson(p, data) {
    $('person-panel').style.setProperty('--tint', p?.tint || 'var(--ink-2)');
    text('person-name', p ? p.name : 'Nobody here');
    text('person-pose', p ? poseName(p.pose) : 'Pick a scene with people in it.');
    text('person-x', metres(p?.x));
    text('person-z', metres(p?.z));
    text('person-speed', Number.isFinite(p?.speed) ? `${p.speed.toFixed(1)} m/s` : '--');
    const confidence = data?.classification?.confidence;
    const known = Number.isFinite(confidence);
    text('confidence', known ? `${Math.round(confidence * 100)}%` : '--');
    $('confidence-ring').style.strokeDashoffset = String(RING_LENGTH * (1 - (known ? Math.min(1, confidence) : 0)));
  }

  _trackEvents(people, data, scene) {
    const now = { scene, count: people.length, fall: Boolean(data?.classification?.fall_detected), poses: Object.fromEntries(people.map(p => [p.name, p.pose])) };
    const last = this._last;
    this._last = now;
    if (!last || last.scene !== now.scene) {
      this._event(`Scene: ${scene}`);
      return;
    }
    if (now.count !== last.count) this._event(now.count === 0 ? 'The room is empty' : now.count === 1 ? 'One person in the room' : `${now.count} people in the room`);
    if (now.fall && !last.fall) this._event('Fall flagged');
    for (const [name, pose] of Object.entries(now.poses)) {
      if (last.poses[name] && last.poses[name] !== pose) this._event(`${name}: ${poseName(pose).toLowerCase()}`);
    }
  }

  _event(message) {
    this._events.unshift([new Date().toTimeString().slice(0, 8), message]);
    this._events.length = Math.min(this._events.length, 5);
    $('events').replaceChildren(...this._events.map(([time, what]) => {
      const li = document.createElement('li');
      const t = document.createElement('time');
      t.textContent = time;
      li.append(t, what);
      return li;
    }));
  }

  _drawSubcarriers(amplitude, live) {
    const values = amplitude ? Array.from(amplitude, v => (Number.isFinite(v) ? Math.abs(v) : 0)) : [];
    const canvas = $('subcarriers');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    $('subcarriers-empty').hidden = values.length > 0;
    if (!values.length) return;
    if (this._rows[0]?.length !== values.length) this._rows = [];
    this._rows.unshift(values);
    if (this._rows.length > HISTORY_ROWS) this._rows.pop();
    text('subcarriers-count', String(values.length));

    const rgb = live ? LIVE : SIM;
    const top = Math.max(1e-6, ...this._rows.flat());
    if (this._mode === 'now') {
      const x = i => (i / (values.length - 1)) * w, y = v => h - (v / top) * h * 0.86 - 2 * dpr;
      ctx.beginPath();
      values.forEach((v, i) => ctx.lineTo(x(i), y(v)));
      ctx.strokeStyle = `rgb(${rgb})`;
      ctx.lineWidth = 1.75 * dpr;
      ctx.lineJoin = 'round';
      ctx.setLineDash(live ? [] : [6 * dpr, 3 * dpr]);
      ctx.stroke();
      ctx.lineTo(w, h);
      ctx.lineTo(0, h);
      const fill = ctx.createLinearGradient(0, 0, 0, h);
      fill.addColorStop(0, `rgba(${rgb}, 0.28)`);
      fill.addColorStop(1, `rgba(${rgb}, 0)`);
      ctx.fillStyle = fill;
      ctx.fill();
      return;
    }
    const buffer = this._buffer;
    buffer.width = values.length;
    buffer.height = HISTORY_ROWS;
    const bctx = buffer.getContext('2d');
    const image = bctx.createImageData(buffer.width, buffer.height);
    this._rows.forEach((row, r) => row.forEach((v, c) => {
      const o = (r * buffer.width + c) * 4;
      image.data.set([...rgb, Math.round(255 * Math.min(1, v / top) ** 1.6)], o);
    }));
    bctx.putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(buffer, 0, 0, w, h);
  }
}

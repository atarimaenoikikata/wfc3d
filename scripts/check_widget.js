// Headless test of the anywidget glue (`wfc3d/render.py`, `_GLUE`).
//
//   node scripts/check_widget.js
//
// There is no browser in the workspace, so this loads the *real* glue source
// out of render.py, runs it against a fake traitlets model and a fake DOM, and
// checks what the frontend does with the state the kernel actually sends.
// It reproduces the bug that broke the notebook: `recenter` defaulted to `[]`
// (truthy in JS) and `setEye([])` poisoned the camera.
'use strict';

const fs = require('fs');
const path = require('path');
const assert = require('assert');

const ROOT = path.join(__dirname, '..');
// In the widget the viewer source is prepended to the glue, so it lives in the
// module scope; here we just put it on the global object.
global.WFC = require(path.join(ROOT, 'wfc3d', 'static', 'viewer.js'));

// ------------------------------------------------------- the real JS sources
const py = fs.readFileSync(path.join(ROOT, 'wfc3d', 'render.py'), 'utf8');
const m = py.match(/_GLUE = r"""([\s\S]*?)"""/);
assert(m, 'cannot find _GLUE in render.py');
const glueSrc = m[1].replace(/export default[^\n]*/, '');
const render = eval('(function () {' + glueSrc + '\n;return render;})()');
assert.strictEqual(typeof render, 'function', 'glue did not define render()');

// ------------------------------------------------------------- DOM + WebGL
let rafQueue = [];
global.requestAnimationFrame = (cb) => { rafQueue.push(cb); return 1; };
global.cancelAnimationFrame = () => {};
global.window = { devicePixelRatio: 1 };
global.atob = (s) => Buffer.from(s, 'base64').toString('binary');

const gl = new Proxy({}, {
  get(_, k) {
    if (k === 'getShaderParameter' || k === 'getProgramParameter') return () => true;
    if (k === 'getShaderInfoLog' || k === 'getProgramInfoLog') return () => '';
    if (k === 'getUniformLocation') return (p, n) => n;
    if (k === 'createShader' || k === 'createProgram' || k === 'createBuffer' ||
        k === 'createVertexArray') return () => ({});
    if (typeof k === 'string' && /^[A-Z_]+$/.test(k)) return k;
    return () => {};
  },
});

const hudTexts = [];
global.document = {
  createElement(tag) {
    const el = { style: {}, width: 0, height: 0, clientWidth: 800,
      clientHeight: 600, addEventListener() {}, removeEventListener() {},
      focus() {}, setPointerCapture() {}, releasePointerCapture() {}, remove() {} };
    if (tag === 'canvas') el.getContext = () => gl;
    Object.defineProperty(el, 'textContent', {
      set(v) { hudTexts.push(v); }, get() { return hudTexts[hudTexts.length - 1] || ''; },
    });
    return el;
  },
};

// ------------------------------------------------------------ fake the model
function makeModel(initial) {
  const state = Object.assign({}, initial);
  const listeners = new Map();
  return {
    _state: state,
    get(k) { return state[k]; },
    set(k, v) {
      const old = state[k];
      state[k] = v;
      for (const fn of listeners.get(k) || []) fn({ name: k, old, new: v });
      return v;
    },
    on(evt, fn) {
      const k = evt.replace(/^change:/, '');
      if (!listeners.has(k)) listeners.set(k, []);
      listeners.get(k).push(fn);
    },
    save_changes() { this._saves = (this._saves || 0) + 1; },
  };
}

// Exactly what WorldView pushes: Dict[str, memoryview] -> DataView + buffers.
function chunkPayload(n = 4096) {
  const a = new Uint8Array(n);
  for (let i = 0; i < n; i++) a[i] = i % 3;
  return new DataView(a.buffer);
}

// What a fresh WorldView sends.  `recenter` used to default to `[]` here.
const initialState = () => ({
  chunks: {},
  removed: [],
  camera: [0, 0, 0],
  radius: 1,
  palette: [[0, 0, 0], [96, 128, 64], [120, 90, 70]],
  env: { sky: [0.04, 0.055, 0.075], fogNear: 70.0, fogFar: 240.0, drawDistance: 7 },
  recenter: [],
  status_text: 'generated 0  reused 0  evicted 0  lookups 0',
  height: 520,
  canvas_id: 'wfc-view',
  closing: false,
});

let failures = 0;
function check(name, fn) {
  try { fn(); console.log('  ok   ' + name); }
  catch (e) { failures++; console.log('  FAIL ' + name + ': ' + e.message); }
}

function pump(n = 2) {
  for (let i = 0; i < n; i++) { const q = rafQueue; rafQueue = []; for (const cb of q) cb(i * 16); }
}

// The glue throttles kernel notifications with setTimeout(..., 120).
const timers = [];
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = (id) => { if (id > 0) timers[id - 1] = () => {}; };
function flushTimers() { while (timers.length) timers.shift()(); }

function mount() {
  const el = { style: {}, children: [], appendChild(c) { this.children.push(c); return c; },
               set innerHTML(v) { this._html = v; }, get innerHTML() { return this._html; } };
  const model = makeModel(initialState());
  const cleanup = render({ model, el });   // must not throw
  return { el, model, cleanup, viewer: el.__wfcViewer };
}

check('render() survives the initial empty recenter', () => {
  const { viewer, cleanup } = mount();
  pump(2);
  assert(viewer, 'no viewer attached to el');
  assert(Array.isArray(viewer.eye()) && viewer.eye().every(Number.isFinite),
    'camera poisoned: ' + JSON.stringify(viewer.eye()));
  cleanup();
});

check('chunks pushed as DataView reach the renderer', () => {
  const { model, viewer, cleanup } = mount();
  model.set('chunks', { '0,0,0': chunkPayload(), '1,0,0': chunkPayload() });
  pump(2);
  const st = viewer.stats();
  assert(st.chunks === 2, 'chunks ' + st.chunks);
  assert(st.faces > 0, 'no faces meshed');
  assert.deepStrictEqual(model.get('chunks'), {}, 'chunks not acknowledged');
  cleanup();
});

check('removed keys evict chunks', () => {
  const { model, viewer, cleanup } = mount();
  model.set('chunks', { '0,0,0': chunkPayload(), '2,0,0': chunkPayload() });
  model.set('removed', ['2,0,0']);
  pump(2);
  assert(viewer.stats().chunks === 1, 'chunks ' + viewer.stats().chunks);
  assert.deepStrictEqual(model.get('removed'), [], 'removed not acknowledged');
  cleanup();
});

check('recenter works and is cleared', () => {
  const { model, viewer, cleanup } = mount();
  model.set('recenter', [8.0, 20.0, 8.0]);
  assert.strictEqual(viewer.eye().join(','), '8,20,8', viewer.eye().join(','));
  assert.strictEqual(model.get('recenter'), null, 'recenter not cleared');
  cleanup();
});

check('camera listener reports the chunk to the kernel', () => {
  const { model, viewer, cleanup } = mount();
  viewer.setEye([40, 20, 8]);
  pump(3);
  flushTimers();                       // the glue debounces for 120 ms
  assert(model.get('camera').join(',') === '2,1,0', 'camera ' + model.get('camera'));
  assert(model._saves > 0, 'camera change was never saved');
  viewer.setEye([72, 40, 8]);
  pump(3);
  flushTimers();
  assert(model.get('camera').join(',') === '4,2,0', 'camera ' + model.get('camera'));
  // No stale timer may fire after cleanup.
  cleanup();
  const saves = model._saves;
  flushTimers();
  assert(model._saves === saves, 'a timer fired after dispose');
});

check('status / env / palette updates are applied', () => {
  const { model, viewer, cleanup } = mount();
  model.set('status_text', 'generated 27  reused 0  evicted 0  lookups 27');
  model.set('env', { sky: [0.2, 0.3, 0.4], fogNear: 10, fogFar: 20, drawDistance: 3 });
  model.set('palette', [[0, 0, 0], [200, 10, 10]]);
  model.set('chunks', { '0,0,0': chunkPayload() });
  pump(2);
  // The HUD keeps the live counters *and* the kernel status line.
  const hud = hudTexts[hudTexts.length - 1];
  assert(/generated 27/.test(hud), 'status line lost: ' + hud);
  assert(/fps \d/.test(hud), 'live counters lost: ' + hud);
  cleanup();
});

check('fresh view announces view_ready and reports its eye', () => {
  const { model, viewer, cleanup } = mount();
  assert.strictEqual(model.get('view_ready'), 1, 'view_ready ' + model.get('view_ready'));
  viewer.setEye([40, 20, 8]);
  pump(3);
  flushTimers();
  assert.strictEqual(model.get('camera').join(','), '2,1,0', 'camera ' + model.get('camera'));
  assert.deepStrictEqual(model.get('eye'), [40, 20, 8]);
  cleanup();
});

check('cleanup disposes the viewer', () => {
  const { el, cleanup } = mount();
  cleanup();
  assert(typeof el.__wfcViewer.stats === 'function', 'viewer gone too early');
});

console.log(failures ? failures + ' failure(s)' : 'widget glue ok');
process.exit(failures ? 1 : 0);

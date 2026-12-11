// End-to-end check of the widget wire format.
//
//   python scripts/dump_widget_state.py > /tmp/wstate.json
//   node scripts/check_wire.js /tmp/wstate.json
//
// The Python side serialises a live `WorldView` exactly the way ipywidgets
// does (`get_state` + `_remove_buffers`) and writes the result together with
// the binary buffers.  Here we rebuild the model the way jupyter-widgets'
// `_loadFromBuffers` does in the browser (DataView slices spliced back into the
// state) and run the real anywidget glue over it.  Catches format regressions
// the fake state in check_widget.js would hide.
'use strict';

const fs = require('fs');
const path = require('path');
const assert = require('assert');

const ROOT = path.join(__dirname, '..');
global.WFC = require(path.join(ROOT, 'wfc3d', 'static', 'viewer.js'));

const file = process.argv[2] || '/tmp/wstate.json';
const wire = JSON.parse(fs.readFileSync(file, 'utf8'));

// ------------------------------------------------------------ DOM + WebGL
let rafQueue = [];
global.requestAnimationFrame = (cb) => { rafQueue.push(cb); return 1; };
global.cancelAnimationFrame = () => {};
global.window = { devicePixelRatio: 1 };
global.setTimeout = (fn) => { fn(); return 1; };
global.clearTimeout = () => {};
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
global.document = {
  createElement(tag) {
    const el = { style: {}, textContent: '', width: 0, height: 0, clientWidth: 800,
      clientHeight: 600, addEventListener() {}, removeEventListener() {},
      focus() {}, setPointerCapture() {}, releasePointerCapture() {}, remove() {} };
    if (tag === 'canvas') el.getContext = () => gl;
    return el;
  },
};

// ------------------------------------------------- glue + fake traitlets model
const py = fs.readFileSync(path.join(ROOT, 'wfc3d', 'render.py'), 'utf8');
const glueSrc = py.match(/_GLUE = r"""([\s\S]*?)"""/)[1].replace(/export default[^\n]*/, '');
const render = eval('(function () {' + glueSrc + '\n;return render;})()');

// jupyter-widgets `_loadFromBuffers`: each buffer replaces the value at its path.
const state = JSON.parse(JSON.stringify(wire.state));
for (let i = 0; i < wire.paths.length; i++) {
  const buf = Buffer.from(wire.buffers[i], 'base64');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let node = state;
  const p = wire.paths[i];
  for (let k = 0; k < p.length - 1; k++) node = node[p[k]];
  node[p[p.length - 1]] = view;
}

const listeners = new Map();
const model = {
  get(k) { return state[k]; },
  set(k, v) {
    const old = state[k]; state[k] = v;
    for (const fn of listeners.get(k) || []) fn({ name: k, old, new: v });
  },
  on(evt, fn) {
    const k = evt.replace(/^change:/, '');
    if (!listeners.has(k)) listeners.set(k, []);
    listeners.get(k).push(fn);
  },
  save_changes() {},
};

const el = { style: {}, children: [], appendChild(c) { this.children.push(c); return c; } };
render({ model, el });
const viewer = el.__wfcViewer;
for (let i = 0; i < 3; i++) { const q = rafQueue; rafQueue = []; for (const cb of q) cb(i * 16); }

const stats = viewer.stats();
// `_remove_buffers` empties the dict and moves the payloads into `paths`.
const nChunks = wire.paths.length;
console.log(`wire: ${nChunks} chunk buffers`);
console.log(`viewer: ${stats.chunks} chunks, ${stats.faces} faces, eye ${viewer.eye().join(',')}`);
assert(stats.chunks === nChunks, `chunks ${stats.chunks} != ${nChunks}`);
assert(stats.faces > 0, 'nothing was meshed');
assert(viewer.eye().every(Number.isFinite), 'camera poisoned: ' + viewer.eye());
console.log('wire format ok');

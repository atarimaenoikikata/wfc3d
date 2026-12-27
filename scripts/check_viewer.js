// Headless smoke test for static/viewer.js: no browser, no WebGL.
//
//   node scripts/check_viewer.js
//
// Stubs just enough DOM + WebGL2 to run the real viewer code: it builds a
// chunk, pumps a few frames, exercises the buggy-in-the-past paths (setEye
// with an empty list, undefined options, empty palette) and checks the HUD and
// the draw-call counters.  Exits non-zero on failure.
'use strict';

const path = require('path');
const assert = require('assert');

// ---------------------------------------------------------------- DOM stubs
let rafQueue = [];
global.requestAnimationFrame = (cb) => { rafQueue.push(cb); return rafQueue.length; };
global.cancelAnimationFrame = () => {};
global.window = {
  devicePixelRatio: 1,
  __listeners: {},
  addEventListener(t, f, capture) {
    const key = t + (capture ? ':capture' : '');
    (this.__listeners[key] = this.__listeners[key] || []).push(f);
  },
  removeEventListener(t, f, capture) {
    const key = t + (capture ? ':capture' : '');
    const a = this.__listeners[key] || [];
    const i = a.indexOf(f);
    if (i >= 0) a.splice(i, 1);
  },
};

function makeCanvas() {
  return {
    style: {}, width: 0, height: 0, clientWidth: 800, clientHeight: 600,
    listeners: {},
    addEventListener(t, f) { this.listeners[t] = f; },
    removeEventListener() {},
    focus() { global.document.activeElement = this; },
    blur() { if (global.document.activeElement === this) global.document.activeElement = null; },
    setPointerCapture() {}, releasePointerCapture() {}, remove() {},
  };
}

const hudText = [];
function makeContainer() {
  return {
    style: {}, children: [],
    appendChild(el) { this.children.push(el); return el; },
    set innerHTML(v) { this._html = v; }, get innerHTML() { return this._html; },
  };
}

// ------------------------------------------------------------- WebGL2 stubs
let drawCalls = 0;
function makeGL() {
  const gl = {};
  for (const k of ['VERTEX_SHADER', 'FRAGMENT_SHADER', 'COMPILE_STATUS', 'LINK_STATUS',
    'DEPTH_TEST', 'CULL_FACE', 'BACK', 'BLEND', 'SRC_ALPHA', 'ONE_MINUS_SRC_ALPHA',
    'ARRAY_BUFFER', 'STATIC_DRAW', 'FLOAT', 'TRIANGLES', 'UNSIGNED_BYTE',
    'COLOR_BUFFER_BIT', 'DEPTH_BUFFER_BIT'])
    gl[k] = k;
  gl.createShader = () => ({});
  gl.shaderSource = () => {};
  gl.compileShader = () => {};
  gl.getShaderParameter = () => true;
  gl.getShaderInfoLog = () => '';
  gl.createProgram = () => ({});
  gl.attachShader = () => {};
  gl.linkProgram = () => {};
  gl.getProgramParameter = () => true;
  gl.getProgramInfoLog = () => '';
  gl.useProgram = () => {};
  gl.getUniformLocation = (p, n) => n;
  gl.enable = () => {};
  gl.disable = () => {};
  gl.blendFunc = () => {};
  gl.depthMask = () => {};
  gl.cullFace = () => {};
  gl.createVertexArray = () => ({});
  gl.deleteVertexArray = () => {};
  gl.createBuffer = () => ({});
  gl.deleteBuffer = () => {};
  gl.bindVertexArray = () => {};
  gl.bindBuffer = () => {};
  gl.enableVertexAttribArray = () => {};
  gl.vertexAttribPointer = (...a) => { gl.__lastAttrib = a; };
  gl.bufferData = (t, data) => { gl.__lastBytes = data.length; gl.__lastData = data; };
  gl.viewport = () => {};
  gl.clearColor = (r, g, b) => {
    assert(Number.isFinite(r + g + b), 'clearColor got a non-finite component');
  };
  gl.clear = () => {};
  gl.uniformMatrix4fv = (loc, t, m) => { gl.__vp = m; };
  gl.uniform3f = (loc, a, b, c) => { assert(Number.isFinite(a + b + c), 'uniform3f ' + loc); };
  gl.uniform1f = (loc, v) => { assert(Number.isFinite(v), 'uniform1f ' + loc); };
  gl.drawArrays = (mode, first, count) => { drawCalls++; assert(count > 0 || count === 0); };
  global.__lastGL = gl;
  return gl;
}

global.document = {
  activeElement: null,
  createElement(tag) {
    if (tag === 'canvas') { const c = makeCanvas(); c.getContext = () => makeGL(); return c; }
    const el = { style: {}, textContent: '', remove() {} };
    Object.defineProperty(el, 'textContent', {
      set(v) { hudText.push(v); }, get() { return hudText[hudText.length - 1] || ''; },
    });
    return el;
  },
};

// ------------------------------------------------------------------- driver
const WFC = require(path.join(__dirname, '..', 'wfc3d', 'static', 'viewer.js'));

let simNow = performance.now();
function pump(n = 1, dt = 16) {
  for (let i = 0; i < n; i++) {
    simNow += dt;
    const q = rafQueue; rafQueue = [];
    for (const cb of q) cb(simNow);
  }
}

function keyEvent(type, key) {
  const ev = {
    key, ctrlKey: false, metaKey: false, altKey: false,
    preventDefault() {}, stopImmediatePropagation() {},
  };
  for (const fn of global.window.__listeners[type + ':capture'] || []) fn(ev);
}
function holdKey(v, key, frames = 6) {
  v.canvas.focus();
  keyEvent('keydown', key);
  pump(frames, 50);
  keyEvent('keyup', key);
}

function solidChunk(fill = 1) {
  const a = new Uint8Array(4096);
  for (let i = 0; i < 4096; i++) a[i] = (i * 7) % 3 < 3 * fill ? 1 : 0;
  return a;
}

let failures = 0;
function check(name, fn) {
  try { fn(); console.log('  ok   ' + name); }
  catch (e) { failures++; console.log('  FAIL ' + name + ': ' + e.message); }
}

// 1. the exact bug: an empty `recenter` payload from the kernel
check('empty setEye([]) does not poison the camera', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400, fogNear: undefined, sky: null });
  pump(2);
  v.setEye([]);
  v.setEye(null);
  v.setEye([undefined, undefined, undefined]);
  pump(2);
  assert(/pos \d/.test(hudText[hudText.length - 1]), 'hud: ' + hudText[hudText.length - 1]);
  v.dispose();
});

// 2. rendering a chunk actually emits draw calls with finite uniforms
check('chunk meshes to triangles and draws', () => {
  drawCalls = 0;
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setChunk(0, 0, 0, solidChunk());
  v.setChunk(1, 0, 0, solidChunk());
  v.setEye([8, 8, 8]);
  pump(3);
  const st = v.stats();
  assert(st.chunks === 2, 'chunks ' + st.chunks);
  assert(st.faces > 0, 'no faces');
  assert(drawCalls > 0, 'no draw calls');
  assert(/faces \d/.test(hudText[hudText.length - 1]), 'hud: ' + hudText[hudText.length - 1]);
  v.dispose();
});

// 3. a valid recenter moves the camera
check('setEye([x,y,z]) moves the camera', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setEye([32, 40, 48]);
  assert(v.eye().join(',') === '32,40,48', v.eye().join(','));
  v.setEye([1, 2]);
  assert(v.eye().join(',') === '32,40,48', 'short list must be ignored');
  v.dispose();
});

// 3b. a copied look direction restores the camera rotation
check('setForward restores view rotation and rejects invalid vectors', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  assert.strictEqual(v.setForward([0, 0, 2]), true);
  const f = v.forward();
  assert(Math.abs(f[0]) < 1e-9 && Math.abs(f[1]) < 1e-9 && Math.abs(f[2] - 1) < 1e-9,
    'forward: ' + f.join(','));
  assert.strictEqual(v.setForward([0, 0, 0]), false);
  assert.strictEqual(v.setForward([1, 2]), false);
  assert.strictEqual(v.setForward(null), false);
  assert(Math.abs(v.forward()[2] - 1) < 1e-9, 'invalid vector changed rotation');
  v.dispose();
});

// 3c. horizontal WASD lock keeps Y constant while looking straight down
check('horizontal WASD lock moves in XZ without changing Y', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setForward([0, -1, 0]);
  v.setEye([0, 40, 0]);
  holdKey(v, 'w');
  const free = v.eye();
  assert(free[1] < 40, 'camera-relative W should move down while looking down');
  v.setEye([0, 40, 0]);
  assert.strictEqual(v.setHorizontalMove(true), true);
  holdKey(v, 'w');
  const flat = v.eye();
  assert.strictEqual(flat[1], 40, 'horizontal W changed Y: ' + flat.join(','));
  assert(Math.hypot(flat[0], flat[2]) > 1, 'horizontal W did not move in XZ: ' + flat.join(','));
  v.setEye([0, 40, 0]);
  holdKey(v, 'e');
  assert(v.eye()[1] > 40, 'E must still move up while WASD is horizontal');
  v.dispose();
});

// 4. empty palette must fall back to the default instead of magenta-everything
check('empty palette is ignored', () => {
  drawCalls = 0;
  const v = WFC.createViewer(makeContainer(), { palette: [], height: 400 });
  v.setPalette([]);
  v.setChunk(0, 0, 0, solidChunk());
  pump(2);
  assert(v.stats().faces > 0 && drawCalls > 0, 'nothing drawn');
  v.dispose();
});

// 4b. the palette passed at creation must actually colour the mesh
check('initial palette colours the vertices', () => {
  drawCalls = 0;
  const v = WFC.createViewer(makeContainer(), {
    palette: [[0, 0, 0], [200, 100, 50]], height: 400,
  });
  v.setChunk(0, 0, 0, solidChunk());
  v.setEye([8, 8, 8]); pump(2);
  const bytes = global.__lastGL && global.__lastGL.__lastData;
  v.dispose();
  assert(bytes && bytes.length >= 6, 'no vertex data uploaded');
  // vertex = pos[3] + col[3]; material 1 is not black, so some colour byte > 0
  let maxCol = 0;
  for (let i = 0; i < bytes.length; i += 6)
    maxCol = Math.max(maxCol, bytes[i + 3], bytes[i + 4], bytes[i + 5]);
  assert(maxCol > 0, 'vertex colours are all zero (black blocks)');
});

// 4c. keys pressed while the canvas is focused must not reach JupyterLab
check('focused canvas swallows notebook shortcut keys', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  // focus the canvas the same way a click does
  v.canvas.listeners.pointerdown({
    preventDefault() {}, stopPropagation() {}, pointerId: 1, clientX: 0, clientY: 0,
  });
  assert(global.document.activeElement === v.canvas, 'canvas did not take focus');
  let prevented = 0, stopped = 0;
  const ev = {
    key: 'd', ctrlKey: false, metaKey: false, altKey: false,
    preventDefault() { prevented++; }, stopImmediatePropagation() { stopped++; },
  };
  for (const fn of global.window.__listeners['keydown:capture'] || []) fn(ev);
  assert(prevented === 1 && stopped === 1, `key not swallowed: ${prevented}/${stopped}`);
  // Escape releases focus so notebook shortcuts work again
  const esc = { key: 'Escape', preventDefault() {}, stopImmediatePropagation() {} };
  for (const fn of global.window.__listeners['keydown:capture'] || []) fn(esc);
  assert(global.document.activeElement !== v.canvas, 'Escape did not blur the canvas');
  v.dispose();
});

// 5. neighbour chunk updates remesh the shared border
check('remesh on neighbour load', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setChunk(0, 0, 0, solidChunk());
  const before = v.stats().faces;
  v.setChunk(1, 0, 0, solidChunk());   // hides the +x face of chunk 0
  v.setEye([8, 8, 8]); pump(2);
  assert(v.stats().faces !== before, 'border faces did not change');
  v.removeChunk(1, 0, 0);
  v.setEye([8, 8, 8]); pump(2);
  assert(v.stats().chunks === 1, 'chunks ' + v.stats().chunks);
  v.dispose();
});

check('pending chunks draw placeholder boxes and clear on load', () => {
  drawCalls = 0;
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setPendingChunks([[0, 0, 0], [1, 0, 0]], [0, 0, 0]);
  v.setEye([8, 8, 8]);
  pump(2);
  assert.strictEqual(v.stats().pending, 2, 'pending ' + v.stats().pending);
  assert(drawCalls >= 2, 'placeholder boxes not drawn: ' + drawCalls);
  v.setChunk(0, 0, 0, solidChunk());
  assert.strictEqual(v.stats().pending, 1, 'loaded chunk placeholder not removed');
  v.setPendingChunks([], null);
  assert.strictEqual(v.stats().pending, 0, 'pending not cleared');
  v.dispose();
});

check('queued placeholders cull shared faces; current chunk stays separate', () => {
  const v = WFC.createViewer(makeContainer(), { height: 400 });
  v.setEye([8, 8, 8]);
  // Three isolated queued chunks: 6 faces each.
  drawCalls = 0;
  v.setPendingChunks([[0, 0, 0], [2, 0, 0], [4, 0, 0]], null);
  pump(2);
  assert.strictEqual(drawCalls, 18, 'isolated faces: ' + drawCalls);
  // A contiguous line: the two shared boundaries remove 4 faces -> 14.
  drawCalls = 0;
  v.setPendingChunks([[0, 0, 0], [1, 0, 0], [2, 0, 0]], null);
  pump(2);
  assert.strictEqual(drawCalls, 14, 'culled faces: ' + drawCalls);
  // The generating middle chunk draws its full box in one call, while the
  // queued neighbours hide their faces touching it: 1 + 5 + 5 = 11.
  drawCalls = 0;
  v.setPendingChunks([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [1, 0, 0]);
  pump(2);
  assert.strictEqual(drawCalls, 11, 'current + culled queued: ' + drawCalls);
  v.dispose();
});

console.log(failures ? failures + ' failure(s)' : 'viewer ok');
process.exit(failures ? 1 : 0);

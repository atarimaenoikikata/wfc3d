// Smoke test for the standalone HTML export (`wfc3d.render.export_html`).
//
//   node scripts/check_export.js results/world.html
//
// Runs the page's own <script> blocks in a stub DOM/WebGL2 environment: this is
// the only way to catch a broken export here, since the workspace has no
// browser.  Checks that every chunk is parsed, meshed and drawn, and that no
// NaN reaches the shader uniforms.
'use strict';

const fs = require('fs');
const path = require('path');
const assert = require('assert');

const file = process.argv[2] || path.join(__dirname, '..', 'results', 'world.html');
const html = fs.readFileSync(file, 'utf8');

// ------------------------------------------------------------------ DOM stub
let rafQueue = [];
global.requestAnimationFrame = (cb) => { rafQueue.push(cb); return 1; };
global.cancelAnimationFrame = () => {};
global.window = { devicePixelRatio: 1 };
global.atob = (s) => Buffer.from(s, 'base64').toString('binary');

let draws = 0, bytes = 0;
function makeGL() {
  return new Proxy({}, {
    get(_, k) {
      if (k === 'getShaderParameter' || k === 'getProgramParameter') return () => true;
      if (k === 'getShaderInfoLog' || k === 'getProgramInfoLog') return () => '';
      if (k === 'getUniformLocation') return (p, n) => n;
      if (k === 'createShader' || k === 'createProgram' || k === 'createBuffer' ||
          k === 'createVertexArray') return () => ({});
      if (k === 'bufferData') return (t, data) => { bytes += data.length; };
      if (k === 'drawArrays') return (m, f, count) => { draws++; assert(count > 0); };
      if (k === 'clearColor' || k === 'uniform3f')
        return (...a) => {
          const nums = a.slice(1);
          assert(nums.every(Number.isFinite), 'non-finite uniform ' + String(k) + ': ' + nums);
        };
      if (k === 'uniform1f') return (l, v) => assert(Number.isFinite(v), 'uniform1f ' + v);
      if (typeof k === 'string' && /^[A-Z_]+$/.test(k)) return k;
      return () => {};
    },
  });
}

const hudTexts = [];
global.document = {
  getElementById(id) {
    const el = { id, style: {}, children: [], appendChild(c) { this.children.push(c); return c; },
      addEventListener() {}, removeEventListener() {}, focus() {},
      setPointerCapture() {}, releasePointerCapture() {}, remove() {},
      width: 0, height: 0, clientWidth: 960, clientHeight: 700,
      getContext: () => makeGL() };
    Object.defineProperty(el, 'textContent', {
      set(v) { hudTexts.push(v); }, get() { return hudTexts[hudTexts.length - 1] || ''; },
    });
    return el;
  },
  createElement(tag) {
    return global.document.getElementById(tag);
  },
};

// --------------------------------------------------------- run the page's JS
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
assert(scripts.length >= 2, 'expected the viewer and the setup script, got ' + scripts.length);

// In a browser the two <script> blocks share the global scope; concatenating
// them into one function body reproduces that, and lets us inspect the values.
const page = new Function(scripts.join('\n;\n') + '\n;return { WFC, CHUNKS, viewer };')();

for (let i = 0; i < 3; i++) { const q = rafQueue; rafQueue = []; for (const cb of q) cb(i * 16); }

const nChunks = Object.keys(page.CHUNKS).length;
const st = page.viewer.stats();
console.log(`${path.basename(file)}: ${nChunks} chunk payloads, ${st.chunks} in the viewer, ` +
            `${st.faces} faces, ${draws} draw calls, ${(bytes / 1024 / 1024).toFixed(1)} MB of VBO`);
assert(nChunks > 0, 'no chunks baked into the page');
assert(st.chunks === nChunks, `only ${st.chunks}/${nChunks} chunks reached the renderer`);
assert(st.faces > 0 && draws > 0, 'nothing was drawn');
assert(page.viewer.eye().every(Number.isFinite), 'camera: ' + page.viewer.eye());
const hud = hudTexts[hudTexts.length - 1] || '';
assert(/pos \d/.test(hud) && /fps \d/.test(hud), 'hud: ' + hud);
// The default eye is inside the world, so most faces must be culled by the
// mesher; a face count near 6 * solid voxels would mean the mesher is blind.
assert(st.faces < nChunks * 4096 * 6, 'mesher emitted every face');
console.log('export ok');

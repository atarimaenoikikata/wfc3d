// Headless test of world-server/static/app.js (controller + binary framing).
//   node world-server/tests/check_client.js
'use strict';

const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');
const App = require(path.join(__dirname, '..', 'static', 'app.js'));

let failures = 0;
function check(name, fn) {
  try { fn(); console.log('  ok   ' + name); }
  catch (e) { failures++; console.log('  FAIL ' + name + ': ' + e.message); }
}

function makeFrame(cx, cy, cz, fill) {
  const buf = new ArrayBuffer(16 + 4096);
  const u8 = new Uint8Array(buf);
  u8.set([0x57, 0x43, 0x48, 0x31], 0);
  const dv = new DataView(buf);
  dv.setInt32(4, cx, true); dv.setInt32(8, cy, true); dv.setInt32(12, cz, true);
  for (let i = 0; i < 4096; i++) u8[16 + i] = fill === undefined ? i % 3 : fill;
  return buf;
}

function makeTimers() {
  const list = [];
  return {
    list,
    setTimeout(fn, ms) { const t = { fn, ms, cancelled: false }; list.push(t); return t; },
    clearTimeout(t) { if (t) t.cancelled = true; },
    run() {
      while (list.length) {
        const t = list.shift();
        if (!t.cancelled) { t.fn(); return; }
      }
    },
    pending() { return list.filter((t) => !t.cancelled).length; },
  };
}

class FakeWS {
  constructor(url) {
    this.url = url; this.readyState = 0; this.sent = [];
    FakeWS.instances.push(this);
  }
  open() { this.readyState = 1; if (this.onopen) this.onopen({}); }
  send(s) { this.sent.push(JSON.parse(s)); }
  receive(data) { if (this.onmessage) this.onmessage({ data }); }
  close() { this.readyState = 3; if (this.onclose) this.onclose({ code: 1000 }); }
  serverClose(code) { this.readyState = 3; if (this.onclose) this.onclose({ code: code || 1006 }); }
}
FakeWS.instances = [];

class FakeViewer {
  constructor(palette, env) {
    this.palette = palette; this.env = env; this.chunks = new Map();
    this.eyePos = [16, 20, 16]; this.listener = null; this.clears = 0;
    this.lookListener = null; this.forwardVec = null;
    this.pending = []; this.current = null; this.pendingCalls = 0;
  }
  setPalette(p) { this.palette = p; }
  setEnvironment(e) { this.env = e; }
  setChunk(cx, cy, cz, data) {
    const k = [cx, cy, cz].join(',');
    this.chunks.set(k, data);
    this.pending = this.pending.filter((c) => c.join(',') !== k);
  }
  removeChunk(cx, cy, cz) {
    const k = [cx, cy, cz].join(',');
    this.chunks.delete(k);
    this.pending = this.pending.filter((c) => c.join(',') !== k);
  }
  setPendingChunks(list, current) {
    this.pending = list.map((c) => c.slice());
    this.current = current ? current.slice() : null;
    this.pendingCalls++;
  }
  clear() {
    this.chunks.clear(); this.pending = []; this.current = null; this.clears++;
  }
  cameraChunk() { return this.eyePos.map((v) => Math.floor(v / 16)); }
  setCameraChunkListener(fn) { this.listener = fn; }
  setCameraLookListener(fn) { this.lookListener = fn; }
  forward() { return this.forwardVec ? this.forwardVec.slice() : null; }
  fireCamera() { if (this.listener) this.listener(this.cameraChunk()); }
  fireLook() { if (this.lookListener) this.lookListener(this.forward()); }
  setEye(p) { this.eyePos = p.slice(); return true; }
  setForward(f) {
    const len = Math.hypot(f[0], f[1], f[2]);
    if (!(len > 1e-9)) return false;
    this.forwardVec = f.map((v) => v / len);
    return true;
  }
  eye() { return this.eyePos.slice(); }
}

function makeUI() {
  const calls = { login: [], hideLogin: 0, conn: [], world: [], loading: [], stats: [],
    ping: [], toast: [], admin: [], adminResult: [] };
  return {
    calls,
    showLogin(m) { calls.login.push(m || ''); },
    hideLogin() { calls.hideLogin++; },
    setConnection(s, t) { calls.conn.push([s, t]); },
    setWorld(w) { calls.world.push(w); },
    setAdmin(a, w) { calls.admin.push([a, w]); },
    showAdminResult(m) { calls.adminResult.push(m); },
    showLoading(t) { calls.loading.push(t); },
    renderStats(s) { calls.stats.push(s); },
    renderPing(ms) { calls.ping.push(ms); },
    showToast(m) { calls.toast.push(m); },
  };
}

function setup() {
  FakeWS.instances = [];
  const timers = makeTimers();
  const ui = makeUI();
  const viewers = [];
  const clock = { now: 0 };
  const controller = App.createController({
    WebSocketImpl: FakeWS, url: 'ws://test/ws', ui, setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout, reconnectDelayMs: 100, maxReconnectDelayMs: 400,
    now: () => clock.now,
    viewerFactory: (palette, env) => { const v = new FakeViewer(palette, env); viewers.push(v); return v; },
    initialEye: () => [8, 26, 8],
  });
  return { controller, timers, ui, viewers, clock,
    ws: () => FakeWS.instances[FakeWS.instances.length - 1] };
}

const WELCOME = JSON.stringify({
  type: 'welcome', protocol: 1,
  world: { preset: 'caves', field: 'caverns', seed: 7, solidity: 0.3, attempts: 4,
           view_radius: 1, view_height: 1, chunk_size: 16 },
  palette: [[0, 0, 0], [1, 2, 3]],
  env: { sky: [0.1, 0.2, 0.3], fogNear: 70, fogFar: 240, drawDistance: 7 },
});

check('decodeChunk parses header and payload', () => {
  const f = App.decodeChunk(makeFrame(-3, 2, 9, 7));
  assert.deepStrictEqual(f.coords, [-3, 2, 9]);
  assert.strictEqual(f.data.length, 4096);
  assert.strictEqual(f.data[0], 7);
  assert.strictEqual(f.data[4095], 7);
  assert.throws(() => App.decodeChunk(new ArrayBuffer(10)), /short/);
  const bad = new Uint8Array(makeFrame(0, 0, 0)); bad[0] = 0;
  assert.throws(() => App.decodeChunk(bad), /magic/);
});

check('formatBytes / formatDuration', () => {
  assert.strictEqual(App.formatBytes(512), '512 B');
  assert.strictEqual(App.formatBytes(1536), '1.50 KB');
  assert.strictEqual(App.formatDuration(65), '1m 5s');
  assert.strictEqual(App.formatDuration(3720), '1h 2m');
});

check('modeUsesWfc identifies WFC-backed generation modes', () => {
  assert.strictEqual(App.modeUsesWfc('wfc'), true);
  assert.strictEqual(App.modeUsesWfc('hybrid'), true);
  assert.strictEqual(App.modeUsesWfc('primitives'), false);
  assert.strictEqual(App.modeUsesWfc('pruned'), false);
  assert.strictEqual(App.modeUsesWfc('hierarchical'), false);
  assert.strictEqual(App.modeUsesWfc('hierarchical', 'morton'), true);
  assert.strictEqual(App.modeUsesBiomes('wfc'), true);
  assert.strictEqual(App.modeUsesBiomes('hybrid'), true);
  assert.strictEqual(App.modeUsesBiomes('primitives'), false);
  assert.strictEqual(App.modeUsesBiomes('pruned'), false);
  assert.strictEqual(App.modeUsesBiomes('hierarchical'), false);
  assert.strictEqual(App.modeUsesBiomes('hierarchical', 'morton'), true);
  assert.strictEqual(App.modeUsesCsgPreset('wfc'), false);
  assert.strictEqual(App.modeUsesCsgPreset('hybrid'), false);
  assert.strictEqual(App.modeUsesCsgPreset('primitives'), true);
  assert.strictEqual(App.modeUsesCsgPreset('pruned'), true);
  assert.strictEqual(App.modeUsesCsgPreset('hierarchical', 'morton'), false);
});

check('CSG preset options depend on mode', () => {
  assert.deepStrictEqual(App.csgPresetsForMode('primitives'),
    ['garden', 'spires', 'caverns', 'crystals']);
  assert.deepStrictEqual(App.csgPresetsForMode('pruned'),
    ['lattice', 'roots', 'coral', 'ruins']);
  assert.deepStrictEqual(App.csgPresetsForMode('wfc'), []);
  assert.deepStrictEqual(App.csgPresetsForMode('hierarchical'), []);
  assert.deepStrictEqual(App.csgPresetsForMode('hierarchical', 'morton'), []);
  assert.deepStrictEqual(App.csgPresetsForMode('hybrid'), []);
  assert.strictEqual(App.defaultCsgPreset('primitives'), 'spires');
  assert.strictEqual(App.defaultCsgPreset('pruned'), 'lattice');
  const list = App.csgPresetsForMode('pruned');
  list.push('extra');
  assert.strictEqual(App.csgPresetsForMode('pruned').length, 4);
});

check('format-aware helpers expose chunks, morton and wfc-tileset formats', () => {
  assert.deepStrictEqual(App.FORMATS, ['chunks', 'morton', 'wfc-tileset']);
  assert.deepStrictEqual(App.modesForFormat('chunks'),
    ['wfc', 'hybrid', 'primitives', 'pruned']);
  assert.deepStrictEqual(App.modesForFormat('morton'),
    ['fields', 'csg', 'graph', 'percolation', 'regions', 'hierarchical']);
  assert.deepStrictEqual(App.modesForFormat('wfc-tileset'),
    ['fine', 'macro']);
  assert.deepStrictEqual(App.modesForFormat('nope'), []);
  assert.deepStrictEqual(App.modesForFormat(),
    ['wfc', 'hybrid', 'primitives', 'pruned']);
  // chunks defaults stay exactly as before.
  assert.strictEqual(App.modeUsesWfc('wfc'), true);
  assert.strictEqual(App.modeUsesWfc('hierarchical'), false);
  assert.strictEqual(App.modeUsesWfc('hybrid'), true);
  assert.strictEqual(App.modeUsesWfc('primitives'), false);
  assert.strictEqual(App.modeUsesWfc('pruned'), false);
  assert.strictEqual(App.modeUsesCsgPreset('primitives'), true);
  assert.strictEqual(App.modeUsesCsgPreset('pruned'), true);
  assert.strictEqual(App.modeUsesCsgPreset('wfc'), false);
  assert.deepStrictEqual(App.csgPresetsForMode('primitives', 'chunks'),
    ['garden', 'spires', 'caverns', 'crystals']);
  // morton fields/csg have CSG presets; morton hierarchical uses WFC
  // settings and no CSG preset.
  for (const mode of ['fields', 'csg']) {
    assert.strictEqual(App.modeUsesWfc(mode, 'morton'), false);
    assert.strictEqual(App.modeUsesCsgPreset(mode, 'morton'), true);
  }
  assert.strictEqual(App.modeUsesWfc('hierarchical', 'morton'), true);
  assert.strictEqual(App.modeUsesBiomes('wfc', 'chunks'), true);
  assert.strictEqual(App.modeUsesBiomes('hybrid', 'chunks'), true);
  assert.strictEqual(App.modeUsesBiomes('primitives', 'chunks'), false);
  assert.strictEqual(App.modeUsesBiomes('pruned', 'chunks'), false);
  assert.strictEqual(App.modeUsesBiomes('fields', 'morton'), false);
  assert.strictEqual(App.modeUsesBiomes('csg', 'morton'), false);
  assert.strictEqual(App.modeUsesBiomes('hierarchical', 'morton'), true);
  for (const mode of ['fine', 'macro'])
    assert.strictEqual(App.modeUsesBiomes(mode, 'wfc-tileset'), false);
  assert.strictEqual(App.modeUsesCanopy('wfc'), true);
  assert.strictEqual(App.modeUsesCanopy('hybrid'), true);
  assert.strictEqual(App.modeUsesCanopy('primitives'), true);
  assert.strictEqual(App.modeUsesCanopy('pruned'), true);
  assert.strictEqual(App.modeUsesCanopy('hierarchical', 'morton'), false);
  assert.strictEqual(App.modeUsesCsgPreset('hierarchical', 'morton'), false);
  assert.deepStrictEqual(App.csgPresetsForMode('hierarchical', 'morton'), []);
  // Graph-native Morton modes have their own presets and no WFC/biomes/canopy.
  for (const [mode, presets] of [
    ['graph', ['chambers', 'bridges']],
    ['percolation', ['caverns', 'channels']],
    ['regions', ['hills', 'caverns']],
  ]) {
    assert.strictEqual(App.modeUsesWfc(mode, 'morton'), false);
    assert.strictEqual(App.modeUsesBiomes(mode, 'morton'), false);
    assert.strictEqual(App.modeUsesCanopy(mode, 'morton'), false);
    assert.strictEqual(App.modeUsesCsgPreset(mode, 'morton'), true);
    assert.deepStrictEqual(App.csgPresetsForMode(mode, 'morton'), presets);
    assert.strictEqual(App.defaultCsgPreset(mode, 'morton'), presets[0]);
  }
  assert.strictEqual(App.modeUsesWfc('fields'), false);
  assert.deepStrictEqual(App.csgPresetsForMode('fields', 'morton'),
    ['hills', 'caverns']);
  assert.deepStrictEqual(App.csgPresetsForMode('csg', 'morton'),
    ['garden', 'spires']);
  assert.deepStrictEqual(App.csgPresetsForMode('wfc', 'morton'), []);
  assert.strictEqual(App.defaultCsgPreset('fields', 'morton'), 'hills');
  assert.strictEqual(App.defaultCsgPreset('csg', 'morton'), 'garden');
  const list = App.csgPresetsForMode('fields', 'morton');
  list.push('extra');
  assert.deepStrictEqual(App.csgPresetsForMode('fields', 'morton'),
    ['hills', 'caverns']);
  // wfc-tileset is a CPU-only floating tileset gallery: no WFC/CSG settings.
  for (const mode of ['fine', 'macro']) {
    assert.strictEqual(App.modeUsesWfc(mode, 'wfc-tileset'), false);
    assert.strictEqual(App.modeUsesCsgPreset(mode, 'wfc-tileset'), false);
    assert.deepStrictEqual(App.csgPresetsForMode(mode, 'wfc-tileset'), []);
  }
  assert.strictEqual(App.defaultCsgPreset('fine', 'wfc-tileset'), 'garden');
});

check('genSettingsFor builds format-aware admin setting payloads', () => {
  const values = {
    preset: 'caves', field: 'caverns', canopy: true, biomes: true,
    csg_preset: 'garden', seed: 7, solidity: 0.3, attempts: 4,
  };
  assert.deepStrictEqual(App.genSettingsFor('chunks', 'wfc', values), {
    format: 'chunks', preset: 'caves', mode: 'wfc', seed: 7,
    solidity: 0.3, field: 'caverns', attempts: 4, canopy: true, biomes: true,
  });
  assert.deepStrictEqual(App.genSettingsFor('chunks', 'hybrid', values), {
    format: 'chunks', preset: 'caves', mode: 'hybrid', seed: 7,
    solidity: 0.3, field: 'caverns', attempts: 4, canopy: true, biomes: true,
  });
  assert.deepStrictEqual(App.genSettingsFor('chunks', 'wfc', Object.assign({}, values, {
    canopy: false, biomes: false,
  })), {
    format: 'chunks', preset: 'caves', mode: 'wfc', seed: 7,
    solidity: 0.3, field: 'caverns', attempts: 4, canopy: false, biomes: false,
  });
  // biomes defaults to false when the value is missing for applicable modes.
  assert.deepStrictEqual(
    App.genSettingsFor('chunks', 'wfc', Object.assign({}, values, {
      biomes: undefined,
    })).biomes, false);
  // field=mixed force-enables biomes for WFC modes, never for other modes.
  assert.strictEqual(
    App.genSettingsFor('chunks', 'wfc', Object.assign({}, values, {
      field: 'mixed', biomes: false,
    })).biomes, true);
  assert.strictEqual(
    App.genSettingsFor('morton', 'hierarchical', Object.assign({}, values, {
      field: 'mixed', biomes: false,
    })).biomes, true);
  assert.strictEqual(
    App.genSettingsFor('chunks', 'primitives', Object.assign({}, values, {
      field: 'mixed', biomes: false,
    })).biomes, undefined);
  assert.deepStrictEqual(App.genSettingsFor('chunks', 'primitives', values), {
    format: 'chunks', preset: 'caves', mode: 'primitives', seed: 7,
    csg_preset: 'garden', canopy: true,
  });
  assert.deepStrictEqual(App.genSettingsFor('chunks', 'pruned', values), {
    format: 'chunks', preset: 'caves', mode: 'pruned', seed: 7,
    csg_preset: 'garden', canopy: true,
  });
  assert.deepStrictEqual(
    App.genSettingsFor('morton', 'fields', Object.assign({}, values, {
      csg_preset: 'hills', solidity: 0.45,
    })),
    {
      format: 'morton', preset: 'caves', mode: 'fields', seed: 7,
      solidity: 0.45, csg_preset: 'hills',
    });
  assert.deepStrictEqual(
    App.genSettingsFor('morton', 'csg', Object.assign({}, values, {
      csg_preset: 'spires', solidity: 0.2,
    })),
    {
      format: 'morton', preset: 'caves', mode: 'csg', seed: 7,
      solidity: 0.2, csg_preset: 'spires',
    });
  assert.deepStrictEqual(
    App.genSettingsFor('morton', 'hierarchical', Object.assign({}, values, {
      csg_preset: 'spires', solidity: 0.35,
    })),
    {
      format: 'morton', preset: 'caves', mode: 'hierarchical', seed: 7,
      solidity: 0.35, field: 'caverns', attempts: 4, biomes: true,
    });
  assert.deepStrictEqual(
    App.genSettingsFor('morton', 'hierarchical', Object.assign({}, values, {
      csg_preset: 'spires', solidity: 0.35, biomes: false,
    })).biomes, false);
  for (const [mode, preset] of [
    ['graph', 'chambers'],
    ['percolation', 'channels'],
    ['regions', 'hills'],
  ]) {
    assert.deepStrictEqual(
      App.genSettingsFor('morton', mode, Object.assign({}, values, {
        csg_preset: preset, solidity: 0.25,
      })),
      {
        format: 'morton', preset: 'caves', mode, seed: 7,
        solidity: 0.25, csg_preset: preset,
      });
  }
  // wfc-tileset sends only format/preset; mode and the other generation
  // settings are hidden/irrelevant and omitted.
  assert.deepStrictEqual(
    App.genSettingsFor('wfc-tileset', 'fine', values),
    { format: 'wfc-tileset', preset: 'caves' });
  assert.deepStrictEqual(
    App.genSettingsFor('wfc-tileset', 'macro',
      Object.assign({}, values, { preset: 'grove' })),
    { format: 'wfc-tileset', preset: 'grove' });
});

check('location format includes position and rotation and parses back', () => {
  const text = App.formatLocation({
    eye: [8.123, 26, 8], forward: [0, 0, 2],
  });
  assert.deepStrictEqual(JSON.parse(text), {
    eye: [8.12, 26, 8], forward: [0, 0, 1],
  });
  const parsed = App.parseLocation(text);
  assert.deepStrictEqual(parsed.eye, [8.12, 26, 8]);
  assert.deepStrictEqual(parsed.forward, [0, 0, 1]);
  // Bare position and compact "eye; forward" text are accepted too.
  assert.deepStrictEqual(App.parseLocation('1, 2, 3').eye, [1, 2, 3]);
  assert.deepStrictEqual(App.parseLocation('1,2,3; 0,1,0').forward, [0, 1, 0]);
  assert.throws(() => App.parseLocation(''), /Paste/);
  assert.throws(() => App.parseLocation('{"eye":[1,2]}'), /position/);
  assert.throws(() => App.parseLocation('{"eye":[1,2,3],"forward":[0,0,0]}'), /zero/);
});

check('normal users can copy and go to a location with rotation', () => {
  const { controller, viewers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const viewer = viewers[0];
  viewer.eyePos = [40.25, 26, -8.5];
  viewer.forwardVec = [0, 0, 1];
  assert.strictEqual(controller.getState().admin, false);
  const text = controller.copyLocation();
  assert(text, 'no location copied');
  const parsed = JSON.parse(text);
  assert.deepStrictEqual(parsed.eye, [40.25, 26, -8.5]);
  assert.deepStrictEqual(parsed.forward, [0, 0, 1]);
  // Jump within the same chunk and change rotation: the camera message must
  // still be sent immediately so the server updates look priority.
  const sentBefore = ws().sent.length;
  const res = controller.gotoLocation(JSON.stringify({
    eye: [1, 2, 3], forward: [0, 0, 1],
  }));
  assert.strictEqual(res.ok, true, res.error);
  assert.deepStrictEqual(viewer.eye(), [1, 2, 3]);
  assert.deepStrictEqual(viewer.forward(), [0, 0, 1]);
  const cam = ws().sent[ws().sent.length - 1];
  assert.strictEqual(ws().sent.length, sentBefore + 1);
  assert.deepStrictEqual(cam, {
    type: 'camera', chunk: [0, 0, 0], eye: [1, 2, 3], forward: [0, 0, 1],
  });
  const bad = controller.gotoLocation('not a location');
  assert.strictEqual(bad.ok, false);
  assert.deepStrictEqual(viewer.eye(), [1, 2, 3], 'bad location moved the camera');
});

check('auth is the first WebSocket message; welcome creates the viewer', () => {
  const { controller, ui, viewers, ws } = setup();
  controller.start('secret');
  assert.strictEqual(ws().sent.length, 0, 'sent before open');
  ws().open();
  assert.deepStrictEqual(ws().sent[0], { type: 'auth', password: 'secret' });
  assert.strictEqual(viewers.length, 0, 'viewer created before auth');
  ws().receive(WELCOME);
  assert.strictEqual(viewers.length, 1);
  assert.strictEqual(ui.calls.hideLogin, 1);
  assert.strictEqual(ui.calls.world[0].seed, 7);
  assert.strictEqual(viewers[0].eye().join(','), '8,26,8');
  const cam = ws().sent[ws().sent.length - 1];
  assert.deepStrictEqual(cam, { type: 'camera', chunk: [0, 1, 0], eye: [8, 26, 8] });
  assert.strictEqual(controller.getState().authenticated, true);
});

check('status drives loading indicator with current GPC chunk', () => {
  const { controller, ui, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const now = Date.now() / 1000;
  ws().receive(JSON.stringify({ type: 'status', busy: true, current: [2, -1, 0],
    started: now - 2, pending: 5, queue: 7, generated: 3, failed: 0 }));
  const text = ui.calls.loading[ui.calls.loading.length - 1];
  assert(/GPC generating chunk \(2, -1, 0\)/.test(text), text);
  assert(/5 chunks left/.test(text), text);
  assert(/\(\d+s\)/.test(text), 'no elapsed seconds: ' + text);
  ws().receive(JSON.stringify({ type: 'status', busy: false, current: null,
    started: null, pending: 0, queue: 0, generated: 4, failed: 0 }));
  assert.strictEqual(ui.calls.loading[ui.calls.loading.length - 1], '');
  assert.strictEqual(controller.loadingText(), '');
});

check('status drives pending placeholder highlights for generating and queued chunks', () => {
  const { controller, viewers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const viewer = viewers[0];
  ws().receive(JSON.stringify({ type: 'status', busy: true, current: [0, 1, 0],
    started: 1, pending: 2, pending_chunks: [[0, 1, 0], [2, 0, 0]], queue: 2,
    generated: 0, failed: 0 }));
  assert.deepStrictEqual(viewer.pending, [[0, 1, 0], [2, 0, 0]]);
  assert.deepStrictEqual(viewer.current, [0, 1, 0]);
  // A chunk that arrives is dropped from the highlight list.
  ws().receive(makeFrame(0, 1, 0));
  assert.deepStrictEqual(viewer.pending, [[2, 0, 0]]);
  // With the GPC idle, all pending chunks are queued (no generating shade).
  ws().receive(JSON.stringify({ type: 'status', busy: false, current: null,
    started: null, pending: 1, pending_chunks: [[2, 0, 0]], queue: 1,
    generated: 1, failed: 0 }));
  assert.deepStrictEqual(viewer.pending, [[2, 0, 0]]);
  assert.strictEqual(viewer.current, null);
  // Fully loaded: no highlights remain.
  ws().receive(JSON.stringify({ type: 'status', busy: false, current: null,
    started: null, pending: 0, pending_chunks: [], queue: 0,
    generated: 1, failed: 0 }));
  assert.deepStrictEqual(viewer.pending, []);
  assert.strictEqual(viewer.current, null);
});

check('wfc-tileset hides GPC loading overlay and pending placeholders', () => {
  const galleryWorld = {
    format: 'wfc-tileset', mode: 'fine', preset: 'caves',
    view_radius: 7, view_height: 7, chunk_size: 16,
  };
  const galleryWelcome = JSON.stringify({
    type: 'welcome', protocol: 1, world: galleryWorld,
    palette: [[0, 0, 0], [1, 2, 3]],
    env: { sky: [0.1, 0.2, 0.3], fogNear: 70, fogFar: 240, drawDistance: 7 },
  });
  const { controller, ui, viewers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(galleryWelcome);
  const viewer = viewers[0];
  assert.strictEqual(controller.loadingText(), '');
  assert.strictEqual(ui.calls.loading[ui.calls.loading.length - 1], '');
  ws().receive(JSON.stringify({ type: 'status', busy: true, current: [0, 1, 0],
    started: 1, pending: 2, pending_chunks: [[0, 1, 0], [2, 0, 0]], queue: 2,
    generated: 0, failed: 0 }));
  assert.strictEqual(controller.loadingText(), '');
  assert.strictEqual(ui.calls.loading[ui.calls.loading.length - 1], '');
  assert.deepStrictEqual(viewer.pending, []);
  assert.strictEqual(viewer.current, null);

  // Switching an existing world to the gallery also clears stale placeholders.
  const switched = setup();
  switched.controller.start('pw'); switched.ws().open();
  switched.ws().receive(WELCOME);
  switched.ws().receive(JSON.stringify({ type: 'status', busy: true,
    current: [0, 1, 0], started: 1, pending: 2,
    pending_chunks: [[0, 1, 0], [2, 0, 0]], queue: 2, generated: 0, failed: 0 }));
  assert.deepStrictEqual(switched.viewers[0].pending, [[0, 1, 0], [2, 0, 0]]);
  switched.ws().receive(JSON.stringify({ type: 'world_update',
    world: galleryWorld }));
  assert.deepStrictEqual(switched.viewers[0].pending, []);
  assert.strictEqual(switched.viewers[0].current, null);
  assert.strictEqual(switched.controller.loadingText(), '');
  assert.strictEqual(switched.ui.calls.loading[
    switched.ui.calls.loading.length - 1], '');
});

check('welcomeCamera receives the reset flag on world resets', () => {
  const seen = [];
  const timers = makeTimers();
  const ui = makeUI();
  const viewers = [];
  const controller = App.createController({
    WebSocketImpl: FakeWS, url: 'ws://test/ws', ui, setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout, reconnectDelayMs: 100, maxReconnectDelayMs: 400,
    now: () => 0,
    viewerFactory: (palette, env) => { const v = new FakeViewer(palette, env); viewers.push(v); return v; },
    initialEye: () => [8, 26, 8],
    welcomeCamera: (world, prev, hadViewer, msg) => {
      seen.push({ world, prev, hadViewer, reset: !!(msg && msg.reset) });
      return null;
    },
  });
  controller.start('pw');
  const ws = () => FakeWS.instances[FakeWS.instances.length - 1];
  ws().open(); ws().receive(WELCOME);
  const resetWorld = Object.assign({}, JSON.parse(WELCOME).world,
    { format: 'wfc-tileset', preset: 'grove', mode: 'fine' });
  const resetWelcome = JSON.stringify(Object.assign(JSON.parse(WELCOME),
    { reset: true, world: resetWorld }));
  ws().receive(resetWelcome);
  assert.strictEqual(seen.length, 2);
  assert.strictEqual(seen[0].reset, false);
  assert.strictEqual(seen[1].reset, true);
  assert.strictEqual(seen[1].hadViewer, true);
  assert.strictEqual(seen[1].prev.preset, 'caves');
  assert.strictEqual(seen[1].world.preset, 'grove');
});

check('binary chunks, stats, removal, camera changes and errors', () => {
  const { controller, ui, viewers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const viewer = viewers[0];
  ws().receive(makeFrame(0, 1, 0));
  assert(viewer.chunks.has('0,1,0'), 'chunk not applied');
  assert.strictEqual(controller.getState().loaded, 1);
  ws().receive(JSON.stringify({ type: 'stats', server: { sessions: 2 } }));
  assert.strictEqual(ui.calls.stats[ui.calls.stats.length - 1].server.sessions, 2);
  ws().receive(JSON.stringify({ type: 'remove', chunks: [[0, 1, 0]] }));
  assert(!viewer.chunks.has('0,1,0'), 'chunk not removed');
  assert.strictEqual(controller.getState().loaded, 0);
  viewer.setEye([40, 26, 8]);
  viewer.fireCamera();
  const cam = ws().sent[ws().sent.length - 1];
  assert.deepStrictEqual(cam.chunk, [2, 1, 0]);
  ws().receive(JSON.stringify({ type: 'chunk_error', chunk: [2, 1, 0], message: 'boom' }));
  assert(ui.calls.toast[ui.calls.toast.length - 1].includes('boom'));
  assert.strictEqual(controller.getState().errors, 1);
});

check('camera look updates resend direction without moving chunks', () => {
  const { controller, viewers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const viewer = viewers[0];
  const sent = () => ws().sent.filter((m) => m.type === 'camera');
  const before = sent().length;
  viewer.forwardVec = [1, 0, 0];
  viewer.fireLook();
  assert.strictEqual(sent().length, before + 1);
  assert.deepStrictEqual(sent()[sent().length - 1].forward, [1, 0, 0]);
  // Same direction is deduplicated.
  viewer.fireLook();
  assert.strictEqual(sent().length, before + 1);
  // A noticeable turn within the same chunk is sent.
  viewer.forwardVec = [-1, 0, 0];
  viewer.fireLook();
  assert.strictEqual(sent().length, before + 2);
  assert.deepStrictEqual(sent()[sent().length - 1].forward, [-1, 0, 0]);
  assert.deepStrictEqual(sent()[sent().length - 1].chunk, [0, 1, 0]);
});

check('ping runs every 2s and reports average RTT of last 3 pongs', () => {
  const { controller, ui, timers, ws, clock } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  const pings = () => ws().sent.filter((m) => m.type === 'ping').length;
  assert.strictEqual(pings(), 0, 'ping sent before interval');
  assert.strictEqual(timers.list.find((t) => !t.cancelled).ms, 2000);
  timers.run();
  assert.strictEqual(pings(), 1);
  clock.now += 100; ws().receive(JSON.stringify({ type: 'pong' }));
  assert.strictEqual(controller.getState().pingMs, 100);
  timers.run();
  assert.strictEqual(pings(), 2);
  clock.now += 50; ws().receive(JSON.stringify({ type: 'pong' }));
  assert.strictEqual(controller.getState().pingMs, 75);
  timers.run();
  clock.now += 150; ws().receive(JSON.stringify({ type: 'pong' }));
  assert.strictEqual(controller.getState().pingMs, 100);
  timers.run();
  clock.now += 300; ws().receive(JSON.stringify({ type: 'pong' }));
  assert.deepStrictEqual(controller.getState().pingSamples, [50, 150, 300]);
  assert(Math.abs(controller.getState().pingMs - 500 / 3) < 1e-9);
  assert(Math.abs(ui.calls.ping[ui.calls.ping.length - 1] - 500 / 3) < 1e-9);
});

check('auth failure stops and returns to login without reconnecting', () => {
  const { controller, ui, timers, ws } = setup();
  controller.start('wrong'); ws().open();
  ws().receive(JSON.stringify({ type: 'auth_error', message: 'Incorrect password.' }));
  ws().serverClose(4401);
  assert.strictEqual(ui.calls.login[ui.calls.login.length - 1], 'Incorrect password.');
  assert.strictEqual(timers.pending(), 0);
  assert.strictEqual(controller.getState().stopped, true);
});

check('auth_error shows the login error immediately without waiting for close', () => {
  const { controller, ui, timers, ws } = setup();
  controller.start('wrong'); ws().open();
  ws().receive(JSON.stringify({ type: 'auth_error', message: 'Incorrect password.' }));
  assert.strictEqual(ui.calls.login[ui.calls.login.length - 1], 'Incorrect password.');
  assert.strictEqual(ui.calls.conn[ui.calls.conn.length - 1][0], 'offline');
  assert.strictEqual(timers.pending(), 0);
  assert.strictEqual(controller.getState().stopped, true);
  assert.strictEqual(controller.getState().authenticated, false);
});

check('rate-limit and timeout auth failures keep their visible messages', () => {
  {
    const { controller, ui, timers, ws } = setup();
    controller.start('wrong'); ws().open();
    ws().receive(JSON.stringify({ type: 'auth_error',
      message: 'Too many failed attempts. Try again in 5s.' }));
    assert.strictEqual(ui.calls.login[ui.calls.login.length - 1],
      'Too many failed attempts. Try again in 5s.');
    assert.strictEqual(timers.pending(), 0);
    assert.strictEqual(controller.getState().stopped, true);
  }
  {
    const { controller, ui, timers, ws } = setup();
    controller.start('wrong'); ws().open();
    ws().serverClose(4429);
    assert.strictEqual(ui.calls.login[ui.calls.login.length - 1],
      'Too many failed attempts. Try again later.');
    assert.strictEqual(timers.pending(), 0);
    assert.strictEqual(controller.getState().stopped, true);
  }
  {
    const { controller, ui, timers, ws } = setup();
    controller.start('wrong'); ws().open();
    ws().serverClose(4408);
    assert.strictEqual(ui.calls.login[ui.calls.login.length - 1],
      'Authentication timed out.');
    assert.strictEqual(timers.pending(), 0);
    assert.strictEqual(controller.getState().stopped, true);
  }
});

check('auth_error followed by an abnormal close still shows the error', () => {
  const { controller, ui, timers, ws } = setup();
  controller.start('wrong'); ws().open();
  ws().receive(JSON.stringify({ type: 'auth_error', message: 'Incorrect password.' }));
  ws().serverClose(1006);
  assert.strictEqual(ui.calls.login[ui.calls.login.length - 1], 'Incorrect password.');
  assert.strictEqual(timers.pending(), 0);
  assert.strictEqual(controller.getState().stopped, true);
});

check('unexpected disconnect reconnects, re-authenticates and resyncs the view', () => {
  const { controller, ui, viewers, timers, ws } = setup();
  controller.start('pw'); const first = ws(); first.open(); first.receive(WELCOME);
  first.receive(makeFrame(0, 1, 0));
  first.serverClose(1006);
  assert.strictEqual(ui.calls.conn[ui.calls.conn.length - 1][0], 'reconnecting');
  assert.strictEqual(timers.pending(), 1);
  timers.run();
  const second = ws();
  assert.notStrictEqual(second, first);
  second.open();
  assert.deepStrictEqual(second.sent[0], { type: 'auth', password: 'pw' });
  second.receive(WELCOME);
  assert.strictEqual(viewers.length, 1, 'viewer must be reused');
  assert.strictEqual(viewers[0].clears, 1, 'old chunks must be cleared');
  assert.strictEqual(viewers[0].chunks.size, 0);
  assert.deepStrictEqual(second.sent[second.sent.length - 1].chunk, [0, 1, 0]);
  assert.strictEqual(controller.getState().loaded, 0);
});

check('admin role enables admin actions; reset welcome resyncs; shutdown stops', () => {
  const { controller, ui, viewers, timers, ws } = setup();
  const adminWelcome = JSON.stringify(Object.assign(JSON.parse(WELCOME),
    { admin: true, role: 'admin' }));
  controller.start('adminpw'); ws().open(); ws().receive(adminWelcome);
  assert.strictEqual(controller.getState().admin, true);
  const setAdmin = ui.calls.admin[ui.calls.admin.length - 1];
  assert.strictEqual(setAdmin[0], true);
  assert.strictEqual(setAdmin[1].preset, 'caves');
  ws().receive(makeFrame(0, 1, 0));
  assert.strictEqual(controller.admin('set_settings', { seed: 5 }), true);
  assert.deepStrictEqual(ws().sent[ws().sent.length - 1],
    { type: 'admin', action: 'set_settings', settings: { seed: 5 } });
  ws().receive(JSON.stringify({ type: 'admin_result', action: 'set_settings',
    ok: true, message: 'Settings applied; world reset.' }));
  assert.strictEqual(ui.calls.adminResult[ui.calls.adminResult.length - 1].ok, true);
  ws().receive(JSON.stringify(Object.assign(JSON.parse(WELCOME),
    { admin: true, world: Object.assign(JSON.parse(WELCOME).world, { seed: 5 }) })));
  assert.strictEqual(viewers[0].chunks.size, 0, 'reset must clear old chunks');
  assert.deepStrictEqual(ws().sent[ws().sent.length - 1].chunk, [0, 1, 0]);
  assert.strictEqual(controller.admin('reset_world'), true);
  ws().receive(JSON.stringify({ type: 'admin_result', action: 'shutdown',
    ok: true, message: 'Shutting down.' }));
  ws().receive(JSON.stringify({ type: 'server_shutdown', message: 'The server is shutting down.' }));
  assert.strictEqual(ui.calls.login[ui.calls.login.length - 1], 'The server is shutting down.');
  assert.strictEqual(controller.getState().stopped, true);
  assert.strictEqual(controller.getState().admin, false);
  assert.strictEqual(controller.admin('reset_world'), false);
  assert.strictEqual(timers.pending(), 0, 'shutdown must not reconnect');
  assert.strictEqual(viewers[0].chunks.size, 0);
});

check('admin supports optional forced-reset flag while old calls stay compatible', () => {
  const { controller, ws } = setup();
  const adminWelcome = JSON.stringify(Object.assign(JSON.parse(WELCOME),
    { admin: true, role: 'admin' }));
  controller.start('adminpw'); ws().open(); ws().receive(adminWelcome);
  assert.strictEqual(controller.admin('set_settings', { seed: 5 }), true);
  assert.deepStrictEqual(ws().sent[ws().sent.length - 1],
    { type: 'admin', action: 'set_settings', settings: { seed: 5 } });
  assert.strictEqual(
    controller.admin('set_settings', { seed: 5 }, { reset: true }), true);
  assert.deepStrictEqual(ws().sent[ws().sent.length - 1],
    { type: 'admin', action: 'set_settings', settings: { seed: 5 }, reset: true });
});

check('world_update applies live settings without clearing the view', () => {
  const { controller, ui, viewers, ws } = setup();
  const adminWelcome = JSON.stringify(Object.assign(JSON.parse(WELCOME),
    { admin: true, role: 'admin' }));
  controller.start('adminpw'); ws().open(); ws().receive(adminWelcome);
  ws().receive(makeFrame(0, 1, 0));
  assert.strictEqual(viewers[0].chunks.size, 1);
  const world = Object.assign(JSON.parse(WELCOME).world, { view_radius: 1.5, view_height: 2 });
  const env = Object.assign({}, JSON.parse(WELCOME).env, { drawDistance: 4 });
  ws().receive(JSON.stringify({ type: 'admin_result', action: 'set_settings',
    ok: true, message: 'Settings applied without resetting the world.' }));
  ws().receive(JSON.stringify({ type: 'world_update', world, env }));
  assert.strictEqual(viewers[0].chunks.size, 1, 'live update must keep chunks');
  assert.strictEqual(viewers[0].clears, 0, 'live update must not clear viewer');
  assert.strictEqual(ui.calls.world[ui.calls.world.length - 1].view_radius, 1.5);
  assert.deepStrictEqual(viewers[0].env, env);
  const setAdmin = ui.calls.admin[ui.calls.admin.length - 1];
  assert.strictEqual(setAdmin[1].view_radius, 1.5);
  assert.strictEqual(controller.getState().world.view_radius, 1.5);
});

check('normal users cannot call admin actions', () => {
  const { controller, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  assert.strictEqual(controller.getState().admin, false);
  const sent = ws().sent.length;
  assert.strictEqual(controller.admin('shutdown'), false);
  assert.strictEqual(ws().sent.length, sent);
});

check('stop disconnects, clears the view and shows login', () => {
  const { controller, ui, viewers, timers, ws } = setup();
  controller.start('pw'); ws().open(); ws().receive(WELCOME);
  ws().receive(makeFrame(0, 1, 0));
  controller.stop();
  assert.strictEqual(viewers[0].chunks.size, 0);
  assert.strictEqual(ui.calls.loading[ui.calls.loading.length - 1], '');
  assert(ui.calls.login.length > 0);
  assert.strictEqual(timers.pending(), 0);
  assert.strictEqual(controller.getState().authenticated, false);
});

function makeBootstrapDOM() {
  class ClassList {
    constructor() { this.items = new Set(); }
    add(...names) { for (const n of names) this.items.add(n); }
    remove(...names) { for (const n of names) this.items.delete(n); }
    contains(name) { return this.items.has(name); }
    toggle(name, force) {
      if (force === undefined) force = !this.items.has(name);
      if (force) this.items.add(name); else this.items.delete(name);
      return force;
    }
    toString() { return Array.from(this.items).join(' '); }
  }
  class Element {
    constructor(id, tag) {
      this.id = id || ''; this.tagName = String(tag || 'div').toUpperCase();
      this.classList = new ClassList();
      this.textContent = ''; this.value = ''; this.disabled = false;
      this.checked = false; this.dataset = {}; this.style = {}; this.attrs = {};
      this.listeners = {}; this.children = []; this.focused = 0; this.innerHTML = '';
    }
    addEventListener(type, fn) {
      (this.listeners[type] = this.listeners[type] || []).push(fn);
    }
    dispatch(type, ev) {
      for (const fn of (this.listeners[type] || [])) fn(ev || {});
    }
    setAttribute(name, value) { this.attrs[name] = String(value); }
    getAttribute(name) { return this.attrs[name]; }
    appendChild(child) { this.children.push(child); return child; }
    querySelectorAll() { return []; }
    focus() { this.focused++; }
    remove() {}
    select() {}
  }
  const elements = new Map();
  const byId = (id) => {
    if (!elements.has(id)) {
      const el = new Element(id);
      if (id === 'login') el.classList.add('overlay');
      if (id === 'login-error') el.classList.add('error');
      elements.set(id, el);
    }
    return elements.get(id);
  };
  const document = {
    getElementById: byId,
    createElement: (tag) => new Element('', tag),
    addEventListener() {},
    body: new Element('body', 'body'),
    execCommand() { return false; },
  };
  const window = {
    innerHeight: 800,
    addEventListener() {},
    confirm() { return false; },
    WebSocket: FakeWS,
  };
  const ctx = {
    window, document, self: null,
    location: { href: 'http://test/', protocol: 'http:' },
    navigator: {}, localStorage: { getItem() { return null; }, setItem() {} },
    console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval() {},
    URL, WebSocket: FakeWS, performance,
    WFC: { createViewer() { return {}; } },
  };
  ctx.self = ctx;
  ctx.globalThis = ctx;
  return { elements, byId, ctx };
}

function loadBootstrap() {
  FakeWS.instances = [];
  const dom = makeBootstrapDOM();
  const context = vm.createContext(dom.ctx);
  const staticDir = path.join(__dirname, '..', 'static');
  vm.runInContext(fs.readFileSync(path.join(staticDir, 'app.js'), 'utf8'),
    context, { filename: 'app.js' });
  vm.runInContext(fs.readFileSync(path.join(staticDir, 'main.js'), 'utf8'),
    context, { filename: 'main.js' });
  return Object.assign(dom, { controller: dom.ctx.window.__wfcController });
}

check('browser bootstrap makes wrong-password errors visible on the login form', () => {
  const { byId, controller } = loadBootstrap();
  const form = byId('login-form');
  const login = byId('login');
  const error = byId('login-error');
  const password = byId('password');
  const submit = byId('login-submit');
  const submitPassword = (pw) => {
    password.value = pw;
    form.dispatch('submit', { preventDefault() {} });
    const ws = FakeWS.instances[FakeWS.instances.length - 1];
    ws.open();
    assert.deepStrictEqual(ws.sent[0], { type: 'auth', password: pw });
    return ws;
  };

  const ws = submitPassword('wrong');
  ws.receive(JSON.stringify({ type: 'auth_error', message: 'Incorrect password.' }));
  assert.strictEqual(error.textContent, 'Incorrect password.');
  assert.strictEqual(login.classList.contains('hidden'), false);
  assert.strictEqual(error.classList.contains('hidden'), false);
  assert.strictEqual(submit.disabled, false);
  assert.strictEqual(password.value, '');
  assert(password.focused > 0, 'password field was not refocused');
  assert.strictEqual(controller.getState().stopped, true);

  // Rate-limit and timeout failures also show a message and re-enable the form.
  const ws2 = submitPassword('wrong2');
  ws2.receive(JSON.stringify({ type: 'auth_error',
    message: 'Too many failed attempts. Try again in 5s.' }));
  assert.strictEqual(error.textContent, 'Too many failed attempts. Try again in 5s.');
  assert.strictEqual(submit.disabled, false);

  const ws3 = submitPassword('wrong3');
  ws3.serverClose(4408);
  assert.strictEqual(error.textContent, 'Authentication timed out.');
  assert.strictEqual(submit.disabled, false);
  assert(password.focused >= 3, 'password field was not refocused after timeout');
});

if (failures) {
  console.error(failures + ' client check(s) failed');
  process.exit(1);
}
console.log('all client checks passed');

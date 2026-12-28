// Browser-side controller for the standalone world server.
//
// The controller has no DOM/WebGL dependencies: main.js supplies a WebSocket
// implementation, a viewer factory and a small UI object.  That keeps the
// protocol logic testable headlessly under Node (tests/check_client.js).
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.WFCApp = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const CHUNK_HEADER = 16;
  const CHUNK_BYTES = 16 * 16 * 16;
  const MAGIC = [0x57, 0x43, 0x48, 0x31]; // "WCH1"
  const PING_INTERVAL_MS = 2000;
  const PING_SAMPLES = 3;

  function keyOf(c) { return c[0] + ',' + c[1] + ',' + c[2]; }

  function validChunk(c) {
    return Array.isArray(c) && c.length === 3 && c.every(Number.isInteger);
  }

  const FORMATS = ['chunks', 'morton', 'wfc-tileset'];
  const MODES_BY_FORMAT = {
    chunks: ['wfc', 'hybrid', 'primitives', 'pruned'],
    morton: ['fields', 'csg', 'graph', 'percolation', 'regions', 'hierarchical'],
    'wfc-tileset': ['fine', 'macro'],
  };

  function modesForFormat(format) {
    const list = MODES_BY_FORMAT[format || 'chunks'];
    return list ? list.slice() : [];
  }

  // WFC-only world settings apply to chunks wfc/hybrid and to Morton
  // hierarchical; primitives/pruned emit integer geometry and the other Morton
  // modes (fields/csg and the graph-native graph/percolation/regions modes)
  // use their global Morton-key LNH world, so those do not use field/attempts
  // (all Morton modes still use solidity).  The seed is always sent.  The
  // canopy overlay is an optional generation flag for all chunks modes (WFC
  // and the LNH-only CSG layer modes).  Biomes are an optional WFC-only
  // generation flag (chunks wfc/hybrid and Morton hierarchical).
  function modeUsesWfc(mode, format) {
    if ((format || 'chunks') === 'morton') return mode === 'hierarchical';
    if ((format || 'chunks') === 'wfc-tileset') return false;
    return mode === 'wfc' || mode === 'hybrid';
  }

  function modeUsesCanopy(mode, format) {
    if ((format || 'chunks') === 'morton') return false;
    if ((format || 'chunks') === 'wfc-tileset') return false;
    return mode === 'wfc' || mode === 'hybrid' ||
      mode === 'primitives' || mode === 'pruned';
  }

  function modeUsesBiomes(mode, format) {
    if ((format || 'chunks') === 'morton') return mode === 'hierarchical';
    if ((format || 'chunks') === 'wfc-tileset') return false;
    return mode === 'wfc' || mode === 'hybrid';
  }

  // CSG geometry presets apply to chunks primitives/pruned and to all Morton
  // modes except hierarchical; wfc/hybrid and Morton hierarchical use WFC
  // layers for their geometry (all chunks modes can also enable the optional
  // canopy overlay).  Each mode has its own preset set.
  const CSG_PRESETS_BY_MODE = {
    primitives: ['garden', 'spires', 'caverns', 'crystals'],
    pruned: ['lattice', 'roots', 'coral', 'ruins'],
  };
  const MORTON_PRESETS_BY_MODE = {
    fields: ['hills', 'caverns'],
    csg: ['garden', 'spires'],
    graph: ['chambers', 'bridges'],
    percolation: ['caverns', 'channels'],
    regions: ['hills', 'caverns'],
  };

  function modeUsesCsgPreset(mode, format) {
    if ((format || 'chunks') === 'wfc-tileset') return false;
    if ((format || 'chunks') === 'morton') {
      return Object.prototype.hasOwnProperty.call(MORTON_PRESETS_BY_MODE, mode);
    }
    return mode === 'primitives' || mode === 'pruned';
  }

  function csgPresetsForMode(mode, format) {
    if ((format || 'chunks') === 'wfc-tileset') return [];
    const table = (format || 'chunks') === 'morton'
      ? MORTON_PRESETS_BY_MODE : CSG_PRESETS_BY_MODE;
    const list = table[mode];
    return list ? list.slice() : [];
  }

  function defaultCsgPreset(mode, format) {
    if ((format || 'chunks') === 'chunks' && mode === 'primitives') return 'spires';
    const list = csgPresetsForMode(mode, format);
    return list.length ? list[0] : 'garden';
  }

  // Build the admin "World gen settings" patch for a format/mode.  Kept in
  // app.js so it can be tested headlessly without a DOM.
  function genSettingsFor(format, mode, values) {
    const fmt = format || 'chunks';
    const v = values || {};
    if (fmt === 'wfc-tileset') {
      // Both fine and macro boards are always shown; mode is hidden/omitted.
      return { format: 'wfc-tileset', preset: v.preset };
    }
    const settings = {
      format: fmt,
      preset: v.preset,
      mode,
      seed: v.seed,
    };
    const usesWfc = modeUsesWfc(mode, fmt);
    if (fmt === 'morton' || usesWfc) {
      settings.solidity = v.solidity;
    }
    if (usesWfc) {
      settings.field = v.field;
      settings.attempts = v.attempts;
    }
    if (modeUsesCanopy(mode, fmt)) {
      settings.canopy = Boolean(v.canopy);
    }
    if (modeUsesBiomes(mode, fmt)) {
      // The mixed field switches terrain families, so it always needs biomes.
      settings.biomes = Boolean(v.biomes) || v.field === 'mixed';
    }
    if (modeUsesCsgPreset(mode, fmt)) {
      settings.csg_preset = v.csg_preset;
    }
    return settings;
  }

  function validVector(v) {
    return Array.isArray(v) && v.length === 3 &&
      v.every((n) => typeof n === 'number' && Number.isFinite(n));
  }

  function roundTo(v, digits) {
    const f = Math.pow(10, digits);
    return Math.round(v * f) / f;
  }

  function formatLocation(location) {
    if (!location || !validVector(location.eye))
      throw new Error('No current location.');
    const out = { eye: location.eye.map((v) => roundTo(v, 2)) };
    if (validVector(location.forward)) {
      const len = Math.hypot(location.forward[0], location.forward[1], location.forward[2]);
      if (len > 1e-9) {
        out.forward = location.forward.map((v) => roundTo(v / len, 4));
      }
    }
    return JSON.stringify(out);
  }

  function parseVector(v) {
    if (!validVector(v)) return null;
    return v.slice();
  }

  function parseLocation(text) {
    if (typeof text !== 'string' || text.trim() === '')
      throw new Error('Paste a location first.');
    const trimmed = text.trim();
    let data;
    try {
      data = JSON.parse(trimmed);
    } catch (_) {
      // Also accept a bare "x,y,z" (position only) or "x,y,z; fx,fy,fz".
      const nums = trimmed.match(/-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g);
      if (!nums || (nums.length !== 3 && nums.length !== 6))
        throw new Error('Invalid location format.');
      const vals = nums.map(Number);
      data = vals.length === 6
        ? { eye: vals.slice(0, 3), forward: vals.slice(3) }
        : { eye: vals };
    }
    if (Array.isArray(data)) data = { eye: data };
    if (!data || typeof data !== 'object')
      throw new Error('Invalid location format.');
    const eye = parseVector(data.eye);
    if (!eye) throw new Error('Location has no valid position.');
    let forward = null;
    if (data.forward !== undefined && data.forward !== null) {
      forward = parseVector(data.forward);
      if (!forward) throw new Error('Location has an invalid view direction.');
      const len = Math.hypot(forward[0], forward[1], forward[2]);
      if (!(len > 1e-9)) throw new Error('Location view direction is zero.');
      forward = forward.map((v) => v / len);
    }
    return { eye, forward };
  }

  // Binary chunk frame: "WCH1" + int32 LE cx,cy,cz + 4096 material bytes.
  function decodeChunk(buffer) {
    let u8;
    if (buffer instanceof Uint8Array) u8 = buffer;
    else if (ArrayBuffer.isView(buffer))
      u8 = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    else u8 = new Uint8Array(buffer);
    if (u8.byteLength < CHUNK_HEADER + CHUNK_BYTES)
      throw new Error('short chunk frame: ' + u8.byteLength);
    for (let i = 0; i < 4; i++)
      if (u8[i] !== MAGIC[i]) throw new Error('bad chunk frame magic');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const coords = [dv.getInt32(4, true), dv.getInt32(8, true), dv.getInt32(12, true)];
    const data = u8.slice(CHUNK_HEADER, CHUNK_HEADER + CHUNK_BYTES);
    return { coords, data };
  }

  function formatBytes(n) {
    if (!Number.isFinite(n)) return '—';
    if (n < 1024) return Math.max(0, Math.round(n)) + ' B';
    const units = ['KB', 'MB', 'GB', 'TB'];
    let v = n / 1024, i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + ' ' + units[i];
  }

  function formatDuration(seconds) {
    if (!Number.isFinite(seconds)) return '—';
    const s = Math.max(0, Math.floor(seconds));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    if (h) return h + 'h ' + m + 'm';
    if (m) return m + 'm ' + r + 's';
    return r + 's';
  }

  function createController(opts) {
    const WebSocketImpl = opts.WebSocketImpl;
    const url = opts.url;
    const ui = opts.ui || {};
    const viewerFactory = opts.viewerFactory;
    const initialEye = opts.initialEye || (() => [8, 26, 8]);
    const onEye = opts.onEye || (() => {});
    const setTimer = opts.setTimeout || setTimeout;
    const clearTimer = opts.clearTimeout || clearTimeout;
    const now = opts.now || (() => (typeof performance !== 'undefined' && performance.now
      ? performance.now() : Date.now()));
    const baseDelay = opts.reconnectDelayMs !== undefined ? opts.reconnectDelayMs : 1000;
    const maxDelay = opts.maxReconnectDelayMs !== undefined ? opts.maxReconnectDelayMs : 15000;

    let socket = null;
    let password = null;
    let stopped = true;
    let authenticated = false;
    let authError = null;
    let reconnectTimer = null;
    let reconnectAttempt = 0;
    let pingTimer = null;
    const pendingPings = [];
    const pingTimes = [];
    let lastPingMs = null;

    let viewer = null;
    let world = null;
    let isAdmin = false;
    const loaded = new Set();
    const errors = new Map();
    let lastStatus = null;
    let lastStats = null;
    let lastSentCamera = null;
    let lastSentForward = null;
    let lastLoading = null;

    function call(name, ...args) {
      if (typeof ui[name] === 'function') ui[name](...args);
    }

    function clearReconnect() {
      if (reconnectTimer !== null) { clearTimer(reconnectTimer); reconnectTimer = null; }
    }

    function clearPingTimer() {
      if (pingTimer !== null) { clearTimer(pingTimer); pingTimer = null; }
    }

    function resetPing(notify) {
      clearPingTimer();
      pendingPings.length = 0;
      pingTimes.length = 0;
      lastPingMs = null;
      if (notify) call('renderPing', null);
    }

    function startPing() {
      clearPingTimer();
      pingTimer = setTimer(pingTick, PING_INTERVAL_MS);
    }

    function pingTick() {
      pingTimer = null;
      if (socket && socket.readyState === 1 && authenticated) {
        const sent = now();
        pendingPings.push(sent);
        if (pendingPings.length > 8) pendingPings.shift();
        try { socket.send(JSON.stringify({ type: 'ping' })); }
        catch (_) { pendingPings.pop(); }
      }
      if (!stopped && authenticated) {
        pingTimer = setTimer(pingTick, PING_INTERVAL_MS);
      }
    }

    function onPong() {
      if (pendingPings.length === 0) return;
      const sent = pendingPings.shift();
      const rtt = Math.max(0, now() - sent);
      pingTimes.push(rtt);
      if (pingTimes.length > PING_SAMPLES) pingTimes.shift();
      lastPingMs = pingTimes.reduce((a, b) => a + b, 0) / pingTimes.length;
      call('renderPing', lastPingMs);
    }

    function scheduleReconnect() {
      if (stopped) return;
      const delay = Math.min(maxDelay, baseDelay * Math.pow(2, Math.min(reconnectAttempt, 6)));
      reconnectAttempt++;
      clearReconnect();
      reconnectTimer = setTimer(() => {
        reconnectTimer = null;
        if (!stopped) connect();
      }, delay);
    }

    function connect() {
      if (stopped) return;
      let ws;
      try { ws = new WebSocketImpl(url); }
      catch (_) { scheduleReconnect(); return; }
      socket = ws;
      authenticated = false;
      authError = null;
      lastSentCamera = null;
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        if (socket !== ws) return;
        try { ws.send(JSON.stringify({ type: 'auth', password })); }
        catch (_) { /* onclose follows */ }
      };
      ws.onmessage = (ev) => {
        if (socket !== ws) return;
        if (typeof ev.data === 'string') {
          let msg;
          try { msg = JSON.parse(ev.data); } catch (_) { return; }
          handleText(msg);
        } else {
          handleBinary(ev.data);
        }
      };
      ws.onerror = () => {};
      ws.onclose = (ev) => {
        if (socket !== ws) return;
        socket = null;
        authenticated = false;
        resetPing(true);
        handleClose(ev || {});
      };
    }

    function failAuth(message) {
      stopped = true;
      password = null;
      lastLoading = null;
      clearReconnect();
      closeSocket();
      call('showLoading', '');
      call('setConnection', 'offline', 'Disconnected');
      call('showLogin', message);
    }

    function handleClose(ev) {
      if (stopped) return;
      const code = Number(ev.code) || 0;
      // Any close after an auth_error is an authentication failure even if the
      // browser/proxy reports a generic abnormal-close code such as 1006.
      if (authError || code === 4401 || code === 4403 || code === 4400 ||
          code === 4408) {
        failAuth(authError || (code === 4408
          ? 'Authentication timed out.' : 'Incorrect password.'));
        return;
      }
      if (code === 4429) {
        failAuth(authError || 'Too many failed attempts. Try again later.');
        return;
      }
      lastLoading = null;
      lastStatus = null;
      applyPending();
      call('showLoading', '');
      call('setConnection', 'reconnecting', 'Connection lost — reconnecting…');
      scheduleReconnect();
    }

    function handleText(msg) {
      if (!msg || typeof msg !== 'object') return;
      switch (msg.type) {
        case 'welcome': onWelcome(msg); break;
        case 'world_update': {
          if (msg.world && typeof msg.world === 'object') {
            world = msg.world;
            if (msg.env && typeof msg.env === 'object' && viewer) {
              try { viewer.setEnvironment(msg.env); } catch (_) {}
            }
            call('setWorld', world);
            call('setAdmin', isAdmin, world);
            updateLoading();
            applyPending();
          }
          break;
        }
        case 'status': lastStatus = msg; updateLoading(); applyPending(); break;
        case 'stats': lastStats = msg; call('renderStats', msg); break;
        case 'pong': onPong(); break;
        case 'remove': {
          if (!viewer) break;
          for (const c of (msg.chunks || [])) {
            if (!validChunk(c)) continue;
            viewer.removeChunk(c[0], c[1], c[2]);
            loaded.delete(keyOf(c));
          }
          break;
        }
        case 'chunk_error': {
          if (validChunk(msg.chunk)) {
            const k = keyOf(msg.chunk);
            errors.set(k, String(msg.message || 'generation failed'));
          }
          call('showToast', 'Chunk (' + (msg.chunk || []).join(', ') + '): ' +
               (msg.message || 'generation failed'));
          updateLoading();
          break;
        }
        case 'auth_error':
          authError = String(msg.message || 'Authentication failed.');
          // Show the rejection immediately instead of waiting for the close
          // event (whose code/order can vary across browsers and proxies).
          if (!authenticated) failAuth(authError);
          break;
        case 'admin_result':
          call('showAdminResult', msg);
          break;
        case 'server_shutdown': {
          const message = String(msg.message || 'The server has shut down.');
          stopped = true;
          password = null;
          isAdmin = false;
          closeSocket();
          if (viewer) { try { viewer.clear(); } catch (_) {} }
          loaded.clear(); errors.clear();
          lastStatus = null; lastStats = null; lastLoading = null;
          call('showLoading', '');
          call('renderStats', null);
          call('renderPing', null);
          call('setAdmin', false, null);
          call('setConnection', 'offline', 'Server stopped');
          call('showLogin', message);
          break;
        }
        case 'error':
          call('showToast', String(msg.message || 'Server error'));
          break;
        default: break;
      }
    }

    function onWelcome(msg) {
      authenticated = true;
      reconnectAttempt = 0;
      authError = null;
      lastStatus = null;
      lastStats = null;
      loaded.clear();
      errors.clear();
      lastSentCamera = null;
      lastSentForward = null;
      const prevWorld = world;
      const hadViewer = !!viewer;
      world = msg.world || {};
      isAdmin = msg.admin === true;
      const env = msg.env || {};
      let eye;
      if (viewer) {
        eye = viewer.eye();
        viewer.clear();
        if (msg.palette) viewer.setPalette(msg.palette);
        viewer.setEnvironment(env);
      } else {
        viewer = viewerFactory(msg.palette, env);
        eye = initialEye(world);
        viewer.setCameraChunkListener(() => { sendCamera(false); });
      }
      if (typeof viewer.setCameraLookListener === 'function')
        viewer.setCameraLookListener(() => { sendCamera(false); });
      const welcomeCamera = typeof opts.welcomeCamera === 'function'
        ? opts.welcomeCamera(world, prevWorld, hadViewer, msg) : null;
      if (welcomeCamera && Array.isArray(welcomeCamera.eye)) {
        viewer.setEye(welcomeCamera.eye);
        if (Array.isArray(welcomeCamera.forward) &&
            typeof viewer.setForward === 'function')
          viewer.setForward(welcomeCamera.forward);
      } else {
        viewer.setEye(eye);
      }
      call('setWorld', world);
      call('setAdmin', isAdmin, world);
      call('hideLogin');
      call('setConnection', 'online', 'Connected');
      resetPing(true);
      startPing();
      updateLoading();
      applyPending();
      sendCamera(true);
    }

    function handleBinary(buffer) {
      let frame;
      try { frame = decodeChunk(buffer); }
      catch (e) { call('showToast', 'Bad chunk frame: ' + e.message); return; }
      if (!viewer) return;
      const c = frame.coords;
      viewer.setChunk(c[0], c[1], c[2], frame.data);
      const k = keyOf(c);
      loaded.add(k);
      errors.delete(k);
      applyPending();
    }

    function sendCamera(force) {
      if (!socket || socket.readyState !== 1 || !authenticated || !viewer) return;
      const c = viewer.cameraChunk();
      if (!validChunk(c)) return;
      const k = keyOf(c);
      let forward = null;
      if (typeof viewer.forward === 'function') {
        const f = viewer.forward();
        if (Array.isArray(f) && f.length === 3 && f.every(Number.isFinite))
          forward = f;
      }
      const sameChunk = k === lastSentCamera;
      let sameForward = true;
      if (forward && lastSentForward) {
        const dot = forward[0] * lastSentForward[0] +
          forward[1] * lastSentForward[1] + forward[2] * lastSentForward[2];
        sameForward = dot >= 0.99;
      } else {
        sameForward = !forward && !lastSentForward;
      }
      if (!force && sameChunk && sameForward) return;
      lastSentCamera = k;
      lastSentForward = forward ? forward.slice() : null;
      const eye = viewer.eye();
      const msg = { type: 'camera', chunk: c, eye };
      if (forward) msg.forward = forward;
      try {
        socket.send(JSON.stringify(msg));
      } catch (_) { return; }
      onEye(eye, world);
    }

    function loadingText() {
      if (!authenticated) return '';
      // The tileset gallery is precomputed on the server (no GPC); keep the
      // loading overlay hidden instead of showing GPC progress text.
      if (world && world.format === 'wfc-tileset') return '';
      const st = lastStatus;
      if (!st) return 'Waiting for chunks…';
      const pending = Number(st.pending) || 0;
      if (pending <= 0) return '';
      const noun = pending === 1 ? 'chunk' : 'chunks';
      if (st.busy && Array.isArray(st.current)) {
        let elapsed = '';
        if (Number.isFinite(st.started)) {
          elapsed = ' (' + Math.max(0, Math.floor(Date.now() / 1000 - st.started)) + 's)';
        }
        return 'GPC generating chunk (' + st.current.join(', ') + ')' + elapsed +
               ' · ' + pending + ' ' + noun + ' left';
      }
      return 'Waiting for GPC · ' + pending + ' ' + noun + ' left';
    }

    function updateLoading() {
      const text = loadingText();
      if (text === lastLoading) return;
      lastLoading = text;
      call('showLoading', text);
    }

    // Gray placeholder boxes for chunks in this view that the server has not
    // sent yet: the chunk on the GPC gets a stronger shade than queued ones.
    function applyPending() {
      if (!viewer || typeof viewer.setPendingChunks !== 'function') return;
      if (!authenticated || !lastStatus ||
          (world && world.format === 'wfc-tileset')) {
        viewer.setPendingChunks([], null);
        return;
      }
      const list = Array.isArray(lastStatus.pending_chunks)
        ? lastStatus.pending_chunks.filter(
          (c) => validChunk(c) && !loaded.has(keyOf(c)))
        : [];
      const current = lastStatus.busy && validChunk(lastStatus.current)
        ? lastStatus.current : null;
      viewer.setPendingChunks(list, current);
    }

    function start(pw) {
      if (typeof pw !== 'string' || pw.length === 0) {
        call('showLogin', 'Enter the password.');
        return;
      }
      clearReconnect();
      closeSocket();
      stopped = false;
      password = pw;
      reconnectAttempt = 0;
      authError = null;
      call('showLogin', '');
      call('setConnection', 'connecting', 'Connecting…');
      connect();
    }

    function closeSocket() {
      clearReconnect();
      resetPing(false);
      if (socket) {
        const ws = socket;
        socket = null;
        ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
        try { ws.close(1000, 'bye'); } catch (_) {}
      }
      authenticated = false;
    }

    function stop() {
      stopped = true;
      password = null;
      closeSocket();
      if (viewer) { try { viewer.clear(); } catch (_) {} }
      loaded.clear(); errors.clear();
      lastStatus = null; lastStats = null; lastSentCamera = null;
      lastSentForward = null; lastLoading = null;
      isAdmin = false;
      call('showLoading', '');
      call('setAdmin', false, null);
      call('renderStats', null);
      call('renderPing', null);
      call('setConnection', 'offline', 'Disconnected');
      call('showLogin', '');
    }

    function dispose() {
      stopped = true;
      password = null;
      closeSocket();
    }

    function admin(action, settings, options) {
      if (!socket || socket.readyState !== 1 || !authenticated || !isAdmin) return false;
      const msg = { type: 'admin', action };
      if (settings !== undefined) msg.settings = settings;
      if (options && typeof options.reset === 'boolean') msg.reset = options.reset;
      try { socket.send(JSON.stringify(msg)); }
      catch (_) { return false; }
      return true;
    }

    function currentLocation() {
      if (!viewer || typeof viewer.eye !== 'function') return null;
      const eye = parseVector(viewer.eye());
      if (!eye) return null;
      let forward = null;
      if (typeof viewer.forward === 'function') {
        const f = parseVector(viewer.forward());
        if (f) {
          const len = Math.hypot(f[0], f[1], f[2]);
          if (len > 1e-9) forward = f.map((v) => v / len);
        }
      }
      return { eye, forward };
    }

    function copyLocation() {
      const location = currentLocation();
      if (!location) return null;
      try { return formatLocation(location); }
      catch (_) { return null; }
    }

    function gotoLocation(input) {
      if (!viewer) return { ok: false, error: 'Not connected to the world.' };
      let location;
      try {
        location = typeof input === 'string'
          ? parseLocation(input)
          : parseLocation(JSON.stringify(input));
      } catch (e) {
        return { ok: false, error: e.message || 'Invalid location.' };
      }
      if (typeof viewer.setEye !== 'function')
        return { ok: false, error: 'Viewer cannot move the camera.' };
      let setForward = null;
      if (location.forward) {
        if (typeof viewer.setForward === 'function') setForward = viewer.setForward.bind(viewer);
        else if (typeof viewer.setLook === 'function') setForward = viewer.setLook.bind(viewer);
        if (!setForward)
          return { ok: false, error: 'Viewer cannot restore view rotation.' };
      }
      viewer.setEye(location.eye);
      if (setForward) setForward(location.forward);
      sendCamera(true);
      return { ok: true, location };
    }

    return {
      start, stop, dispose, loadingText, admin,
      copyLocation, gotoLocation, currentLocation,
      refreshLoading: updateLoading,
      getState: () => ({
        authenticated, stopped, loaded: loaded.size, errors: errors.size,
        world, lastStatus, lastStats, hasViewer: !!viewer, admin: isAdmin,
        pingMs: lastPingMs, pingSamples: pingTimes.slice(),
      }),
    };
  }

  return { createController, decodeChunk, formatBytes, formatDuration, keyOf,
           FORMATS, modesForFormat, modeUsesWfc, modeUsesCanopy, modeUsesBiomes,
           modeUsesCsgPreset, csgPresetsForMode, defaultCsgPreset,
           genSettingsFor, formatLocation, parseLocation };
});

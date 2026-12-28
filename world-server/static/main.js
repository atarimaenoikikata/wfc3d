// Browser bootstrap: wires the DOM UI to the headless controller in app.js and
// the WebGL renderer from wfc3d/static/viewer.js.
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const viewEl = $('view');
  const loginEl = $('login');
  const loginForm = $('login-form');
  const loginError = $('login-error');
  const passwordEl = $('password');
  const submitBtn = $('login-submit');
  const disconnectBtn = $('disconnect');
  const adminPanel = $('admin-panel');
  const adminForm = $('admin-form');
  const adminStatus = $('admin-status');
  const genModal = $('gen-modal');
  const genForm = $('gen-form');
  const genStatus = $('gen-status');
  const genOpenBtn = $('admin-gen-open');
  const genCancelBtn = $('gen-cancel');
  const connBadge = $('conn-badge');
  const worldTitle = $('world-title');
  const worldSub = $('world-sub');
  const tlsWarning = $('tls-warning');
  const loadingEl = $('loading');
  const loadingText = $('loading-text');
  const toastEl = $('toast');
  const copyLocationBtn = $('copy-location');
  const gotoLocationBtn = $('goto-location');
  const horizontalMoveBtn = $('horizontal-move');
  const gotoModal = $('goto-modal');
  const gotoForm = $('goto-form');
  const gotoInput = $('goto-input');
  const gotoCancelBtn = $('goto-cancel');
  const gotoStatus = $('goto-status');

  const CSG_PRESET_LABELS = {
    primitives: {
      garden: 'garden — rooted blobs + floating rocks',
      spires: 'spires — tall towers, stone ring + debris',
      caverns: 'caverns — deep strata, tunnels, pillars + debris',
      crystals: 'crystals — chalk crystal clusters + debris',
    },
    pruned: {
      lattice: 'lattice — carved space-frame + severed nodes',
      roots: 'roots — rooted tendrils + severed bulbs',
      coral: 'coral — branching chalk coral + cut heads',
      ruins: 'ruins — eroded wall panels, columns + beams',
    },
    fields: {
      hills: 'hills — rolling Morton hills',
      caverns: 'caverns — Morton cave network',
    },
    csg: {
      garden: 'garden — Morton CSG garden',
      spires: 'spires — Morton CSG spires',
    },
    graph: {
      chambers: 'chambers — graph chambers and halls',
      bridges: 'bridges — graph bridges and spans',
    },
    percolation: {
      caverns: 'caverns — percolation cave network',
      channels: 'channels — connected percolation channels',
    },
    regions: {
      hills: 'hills — region-graph rolling hills',
      caverns: 'caverns — region-graph cave systems',
    },
  };

  const MODE_LABELS = {
    wfc: 'wfc — standard WFC',
    hierarchical: 'hierarchical — 4³ macro + 2³ fine WFC',
    hybrid: 'hybrid — WFC via LNH CSG',
    primitives: 'primitives — LNH only (no WFC)',
    pruned: 'pruned — carved candidate scaffold + LNH BFS pruning',
    fields: 'fields — Morton fields world',
    csg: 'csg — Morton CSG world',
    graph: 'graph — persistent feature-graph terrain',
    percolation: 'percolation — connected-component caves',
    regions: 'regions — region-graph macro terrain',
    fine: 'fine — 2³ tile board',
    macro: 'macro — 4³ macro tile board',
  };

  let viewer = null;
  let toastTimer = 0;
  let currentWorld = null;
  let pendingAdminSource = null;
  let horizontalMove = true;

  function renderHorizontalMove() {
    if (!horizontalMoveBtn) return;
    horizontalMoveBtn.setAttribute('aria-pressed', horizontalMove ? 'true' : 'false');
    horizontalMoveBtn.textContent = horizontalMove ? 'WASD: horizontal' : 'WASD: camera-relative';
    horizontalMoveBtn.title = horizontalMove
      ? 'WASD moves horizontally with constant Y (Q/E still move up/down). Click to return to camera-relative movement.'
      : 'WASD moves relative to the camera. Click to lock WASD to the horizontal XZ plane (constant Y).';
  }
  renderHorizontalMove();

  function fitView() {
    const h = window.innerHeight + 'px';
    viewEl.style.height = h;
    viewEl.style.minHeight = h;
  }
  fitView();
  window.addEventListener('resize', fitView);

  if (location.protocol !== 'https:') tlsWarning.classList.remove('hidden');

  function eyeKey(world) {
    const format = world.format || 'chunks';
    const mode = world.mode || (format === 'morton' ? 'fields'
      : format === 'wfc-tileset' ? 'fine' : 'primitives');
    // Version the gallery key so stale far-away saved cameras from older
    // defaults do not override the closer gallery spawn.
    const galleryTag = format === 'wfc-tileset' ? 'gallery-cam-v2' : '';
    return 'wfc-eye:' + [format, world.preset, world.field,
      world.canopy ? 'canopy' : '', world.biomes ? 'biomes' : '', mode,
      world.csg_preset || '', world.seed, world.solidity,
      world.attempts, galleryTag].join('|');
  }
  function tilesetCamera(world) {
    if (!world || world.format !== 'wfc-tileset') return null;
    // Closer view centered on both side-by-side 8x8 boards (fine x~1..30,
    // macro x~52..90, center around (45, 8, 18)).
    return { eye: [45, 44, 46], forward: [0, -36, -28] };
  }
  function savedEye(world) {
    try {
      const v = JSON.parse(localStorage.getItem(eyeKey(world)) || 'null');
      if (Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)) return v;
    } catch (_) {}
    return null;
  }
  function loadEye(world) {
    const saved = savedEye(world);
    if (saved) return saved;
    const cam = tilesetCamera(world);
    if (cam) return cam.eye;
    return [8, 26, 8];
  }
  function tilesetWelcomeCamera(world, prevWorld, hadViewer, msg) {
    const cam = tilesetCamera(world);
    if (!cam) return null;
    // Any admin world reset (including switching to another preset) respawns
    // at the close gallery camera.
    if (msg && msg.reset) return cam;
    const same = prevWorld && prevWorld.format === 'wfc-tileset' &&
      prevWorld.mode === world.mode && prevWorld.preset === world.preset;
    if (hadViewer && same) return null;
    if (!hadViewer && savedEye(world)) return null;
    return cam;
  }
  function saveEye(eye, world) {
    if (!world || !world.preset) return;
    try {
      localStorage.setItem(eyeKey(world),
        JSON.stringify(eye.map((v) => Math.round(Number(v) * 100) / 100)));
    } catch (_) {}
  }

  const ui = {
    showLogin(message) {
      loginEl.classList.remove('hidden');
      loginError.textContent = message || '';
      submitBtn.disabled = false;
      if (message) {
        passwordEl.value = '';
        passwordEl.focus();
      }
    },
    hideLogin() {
      loginEl.classList.add('hidden');
      loginError.textContent = '';
      passwordEl.value = '';
    },
    setConnection(state, text) {
      connBadge.dataset.state = state;
      connBadge.textContent = text;
      submitBtn.disabled = state === 'connecting';
      const online = state === 'online';
      copyLocationBtn.disabled = !online;
      gotoLocationBtn.disabled = !online;
      if (horizontalMoveBtn) horizontalMoveBtn.disabled = !online;
      if (online && viewer && typeof viewer.setHorizontalMove === 'function')
        viewer.setHorizontalMove(horizontalMove);
      if (!online) closeGotoModal();
      if (state === 'online') disconnectBtn.classList.remove('hidden');
      else if (state === 'offline') disconnectBtn.classList.add('hidden');
    },
    setWorld(world) {
      currentWorld = world;
      const format = world.format || 'chunks';
      const mode = world.mode || (format === 'morton' ? 'fields'
      : format === 'wfc-tileset' ? 'fine' : 'primitives');
      const usesWfc = WFCApp.modeUsesWfc(mode, format);
      const radius = Number(world.view_radius);
      const height = Number(world.view_height);
      if (format === 'wfc-tileset') {
        worldTitle.textContent = 'wfc-tileset · ' + world.preset + ' · ' + mode;
        worldSub.textContent = 'floating 8×8 fine 2³ + macro 4³ boards' +
          ' · view radius ' +
          (Number.isFinite(radius) ? radius : world.view_radius) +
          ' · view height ' +
          (Number.isFinite(height) ? height : world.view_height) +
          ' · chunk ' + world.chunk_size + '³ voxels' +
          (world.ephemeral ? ' · ephemeral (RAM only)' : '');
        return;
      }
      worldTitle.textContent = format + ' · ' + world.preset + ' / ' +
        world.field + (world.canopy ? ' + canopy' : '') +
        (world.biomes ? ' + biomes' : '') + ' · ' + mode;
      worldSub.textContent = (usesWfc
        ? 'seed ' + world.seed
        : 'csg ' + (world.csg_preset || WFCApp.defaultCsgPreset(mode, format)) +
          ' · seed ' + world.seed) +
        ' · view radius ' +
        (Number.isFinite(radius) ? radius : world.view_radius) +
        ' · view height ' +
        (Number.isFinite(height) ? height : world.view_height) +
        ' · chunk ' + world.chunk_size + '³ voxels' +
        (mode !== 'wfc' ? ' · LNH ' + mode : '') +
        (world.ephemeral ? ' · ephemeral (RAM only)' : '');
    },
    showLoading(text) {
      if (text) {
        loadingText.textContent = text;
        loadingEl.classList.remove('hidden');
      } else {
        loadingEl.classList.add('hidden');
      }
    },
    showToast(message) {
      toastEl.textContent = message;
      toastEl.classList.remove('hidden');
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => toastEl.classList.add('hidden'), 5000);
    },
    setAdmin(isAdmin, world) {
      adminPanel.classList.toggle('hidden', !isAdmin);
      pendingAdminSource = null;
      if (!isAdmin) {
        adminStatus.textContent = '';
        closeGenModal();
        return;
      }
      if (!world) return;
      currentWorld = world;
      setVal('admin-view-radius', world.view_radius);
      setVal('admin-view-height', world.view_height);
      setVal('admin-memory', world.memory_chunks);
      setVal('admin-lnh', world.lnh_chunks);
      // Keep the generation modal synced with welcome/world_update unless the
      // admin is currently editing it.
      if (!genModalOpen()) populateGenForm(world);
    },
    showAdminResult(msg) {
      if (!msg) return;
      const source = pendingAdminSource;
      pendingAdminSource = null;
      if (msg.action === 'set_settings' && source === 'gen') {
        if (msg.ok) {
          genStatus.textContent = '';
          closeGenModal();
          adminStatus.textContent = msg.message || 'Settings applied; world reset.';
        } else if (genModalOpen()) {
          genStatus.textContent = 'Error: ' + (msg.error || 'request failed');
        } else {
          adminStatus.textContent = 'Error: ' + (msg.error || 'request failed');
        }
        return;
      }
      adminStatus.textContent = msg.ok
        ? (msg.message || 'Done.')
        : ('Error: ' + (msg.error || 'request failed'));
    },
    renderStats(st) {
      const set = (id, v) => { $(id).textContent = v; };
      if (!st) {
        for (const id of ['stat-sessions', 'stat-ping', 'stat-gpc', 'stat-queue',
          'stat-generated', 'stat-gen-avg', 'stat-mem', 'stat-cache', 'stat-storage',
          'stat-lnh', 'stat-uptime']) set(id, '—');
        return;
      }
      const mem = st.memory || {};
      const storage = st.storage || {};
      const lnh = st.lnh || {};
      const gen = st.generation || {};
      set('stat-sessions', String((st.server || {}).sessions ?? '—'));
      set('stat-gpc', gen.busy && Array.isArray(gen.current)
        ? '(' + gen.current.join(', ') + ')' : 'idle');
      set('stat-queue', String(gen.queue ?? '—'));
      set('stat-generated', (gen.generated ?? 0) + ' ok · ' + (gen.failed ?? 0) + ' failed' +
        (Number.isFinite(gen.last_ms) ? ' · last ' + Math.round(gen.last_ms) + ' ms' : ''));
      const avg = gen.avg_ms || {};
      const avgMs = (n) => Number.isFinite(avg[n]) ? Math.round(avg[n]) + ' ms' : '—';
      set('stat-gen-avg', '10: ' + avgMs(10) + ' · 25: ' + avgMs(25) + ' · 100: ' + avgMs(100));
      set('stat-mem', (mem.chunks ?? '—') + ' / ' + (mem.limit ?? '—') +
        ' · ' + WFCApp.formatBytes(mem.bytes));
      set('stat-cache', (mem.hits ?? 0) + ' hit · ' + (mem.misses ?? 0) + ' miss · ' +
        (mem.evictions ?? 0) + ' evict');
      set('stat-storage', (storage.mode || 'disk') + ' · ' + (storage.chunks ?? '—') +
        ' chunks · ' + WFCApp.formatBytes(storage.bytes));
      if (lnh.mode === 'wfc-tileset') {
        set('stat-lnh', 'gallery ' + (lnh.gallery_mode || 'fine') +
          ' · ' + Number(lnh.tiles || 0).toLocaleString() + ' tiles');
      } else if (lnh.mode && lnh.mode !== 'wfc') {
        const parts = [lnh.mode];
        if (lnh.mode === 'hybrid') {
          parts.push((lnh.chunks ?? '—') + ' / ' + (lnh.limit ?? '—') + ' wfc');
        }
        if (lnh.mode === 'hierarchical') {
          parts.push((lnh.chunks ?? '—') + ' / ' + (lnh.limit ?? '—') + ' chunks');
          parts.push(Number(lnh.cells || 0).toLocaleString() + ' cells');
        } else {
          parts.push(Number(lnh.layer_records || 0).toLocaleString() + ' rec');
        }
        if (lnh.csg_cycles) {
          parts.push('CSG ' + Number(lnh.csg_cycles).toLocaleString() + ' cyc');
        }
        if (lnh.prune_cycles !== undefined) {
          parts.push('BFS ' + Number(lnh.prune_cycles || 0).toLocaleString() + ' cyc');
          parts.push(Number(lnh.pruned || 0).toLocaleString() + ' pruned');
        }
        set('stat-lnh', parts.join(' · '));
      } else {
        set('stat-lnh', (lnh.chunks ?? '—') + ' / ' + (lnh.limit ?? '—') +
          ' · ' + Number(lnh.cells || 0).toLocaleString() + ' cells');
      }
      set('stat-uptime', WFCApp.formatDuration((st.server || {}).uptime));
    },
    renderPing(ms) {
      $('stat-ping').textContent = Number.isFinite(ms) ? Math.round(ms) + ' ms' : '—';
    },
  };

  const wsUrl = new URL('ws', location.href);
  wsUrl.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const controller = WFCApp.createController({
    WebSocketImpl: window.WebSocket,
    url: wsUrl.href,
    ui,
    viewerFactory(palette, env) {
      viewer = WFC.createViewer(viewEl,
        Object.assign({ palette, height: window.innerHeight, pointerLock: true,
          horizontalMove }, env || {}));
      return viewer;
    },
    initialEye: loadEye,
    welcomeCamera: tilesetWelcomeCamera,
    onEye: saveEye,
  });
  window.__wfcController = controller;

  loginForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    controller.start(passwordEl.value);
  });
  disconnectBtn.addEventListener('click', () => {
    controller.stop();
    passwordEl.focus();
  });

  function setVal(id, v) {
    if (v !== undefined && v !== null) $(id).value = String(v);
  }
  function fillModeOptions(format, selected) {
    const sel = $('admin-mode');
    if (!sel) return;
    const names = WFCApp.modesForFormat(format);
    sel.innerHTML = '';
    for (const name of names) {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = MODE_LABELS[name] || name;
      sel.appendChild(opt);
    }
    if (names.length) {
      const want = names.includes(selected) ? selected : names[0];
      sel.value = want;
    }
  }
  function fillCsgPresets(mode, selected, format) {
    const sel = $('admin-csg-preset');
    if (!sel) return;
    const fmt = format || $('admin-format').value || 'chunks';
    const names = WFCApp.csgPresetsForMode(mode, fmt);
    const labels = CSG_PRESET_LABELS[mode] || {};
    sel.innerHTML = '';
    for (const name of names) {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = labels[name] || name;
      sel.appendChild(opt);
    }
    if (names.length) {
      const want = names.includes(selected) ? selected
        : WFCApp.defaultCsgPreset(mode, fmt);
      sel.value = want;
    }
  }
  function populateGenForm(world) {
    if (!world) return;
    const format = world.format || 'chunks';
    setVal('admin-format', format);
    setVal('admin-preset', world.preset);
    setVal('admin-field', world.field);
    const canopyEl = $('admin-canopy');
    if (canopyEl) canopyEl.checked = !!world.canopy;
    const biomesEl = $('admin-biomes');
    if (biomesEl) biomesEl.checked = !!world.biomes;
    const mode = world.mode || (format === 'morton' ? 'fields'
      : format === 'wfc-tileset' ? 'fine' : 'primitives');
    fillModeOptions(format, mode);
    fillCsgPresets($('admin-mode').value, world.csg_preset, format);
    setVal('admin-seed', world.seed);
    setVal('admin-solidity', world.solidity);
    setVal('admin-attempts', world.attempts);
    syncGenModeFields();
  }
  function syncGenModeFields() {
    const format = $('admin-format').value || 'chunks';
    const mode = $('admin-mode').value;
    const showWfc = WFCApp.modeUsesWfc(mode, format);
    const showCsg = WFCApp.modeUsesCsgPreset(mode, format);
    const showCanopy = WFCApp.modeUsesCanopy(mode, format);
    const showBiomes = WFCApp.modeUsesBiomes(mode, format);
    const forcedBiomes = showBiomes && $('admin-field').value === 'mixed';
    const showSolidity = showWfc || format === 'morton';
    const isTileset = format === 'wfc-tileset';
    if (showCsg) fillCsgPresets(mode, $('admin-csg-preset').value, format);
    for (const el of genForm.querySelectorAll('[data-wfc-only]')) {
      const isSolidity = el.id === 'admin-solidity' ||
        el.getAttribute('for') === 'admin-solidity';
      const show = isSolidity ? showSolidity : showWfc;
      el.classList.toggle('hidden', !show);
      if ('disabled' in el) el.disabled = !show;
    }
    for (const el of genForm.querySelectorAll('[data-canopy-only]')) {
      el.classList.toggle('hidden', !showCanopy);
      if ('disabled' in el) el.disabled = !showCanopy;
    }
    const biomesEl = $('admin-biomes');
    if (biomesEl && forcedBiomes) biomesEl.checked = true;
    for (const el of genForm.querySelectorAll('[data-biomes-only]')) {
      el.classList.toggle('hidden', !showBiomes);
      if ('disabled' in el) el.disabled = !showBiomes || forcedBiomes;
    }
    for (const el of genForm.querySelectorAll('[data-csg-only]')) {
      el.classList.toggle('hidden', !showCsg);
      if ('disabled' in el) el.disabled = !showCsg;
    }
    for (const el of genForm.querySelectorAll('[data-tileset-hide]')) {
      el.classList.toggle('hidden', isTileset);
      if ('disabled' in el) el.disabled = isTileset;
    }
    const note = $('gen-mode-note');
    if (note) {
      if (format === 'wfc-tileset') {
        note.textContent = 'wfc-tileset shows the selected preset\'s fine (2³) and macro (4³ hierarchical) WFC tilesets together as two floating 8×8 boards side-by-side, separated by one empty chunk, in an empty world with no GPC/kernel. Only preset applies; mode, seed, field, canopy, biomes, solidity, attempts and CSG preset are hidden and not sent.';
      } else if (format === 'morton') {
        if (mode === 'hierarchical') {
          note.textContent = 'morton hierarchical runs two-level WFC on the GPC: 4³ macro tiles first, then macro-constrained 2³ fine tiles, with fine and macro domains in Morton-keyed LNH structure 1. field, biomes, solidity and attempts apply; field mixed forces biomes on; canopy and CSG presets do not apply. Preset selects the fine tileset, palette and macro tileset.';
        } else if (mode === 'graph') {
          note.textContent = 'morton graph runs the A-minimal persistent feature-graph generator on the GPC with its own preset list (chambers/bridges). seed and solidity apply; field, canopy, biomes and attempts are hidden and not sent. Other morton modes are fields (hills/caverns), csg (garden/spires), percolation (caverns/channels), regions (hills/caverns) and hierarchical. Preset still selects the palette and atmosphere.';
        } else if (mode === 'percolation') {
          note.textContent = 'morton percolation runs the connected-component cave generator on the GPC with its own preset list (caverns/channels). seed and solidity apply; field, canopy, biomes and attempts are hidden and not sent. Other morton modes are fields (hills/caverns), csg (garden/spires), graph (chambers/bridges), regions (hills/caverns) and hierarchical. Preset still selects the palette and atmosphere.';
        } else if (mode === 'regions') {
          note.textContent = 'morton regions runs the region-graph macro-structure generator on the GPC with its own preset list (hills/caverns). seed and solidity apply; field, canopy, biomes and attempts are hidden and not sent. Other morton modes are fields (hills/caverns), csg (garden/spires), graph (chambers/bridges), percolation (caverns/channels) and hierarchical. Preset still selects the palette and atmosphere.';
        } else {
          note.textContent = 'morton builds a global Morton-key LNH world from the seed and solidity. fields uses hills/caverns and csg uses garden/spires; graph (chambers/bridges), percolation (caverns/channels) and regions (hills/caverns) are the graph-native modes (each has its own CSG preset list), and hierarchical uses two-level WFC. For non-hierarchical modes field, canopy, biomes and attempts are hidden and not sent. Preset still selects the palette and atmosphere.';
        }
      } else if (showWfc) {
        note.textContent = 'chunks WFC modes generate geometry from WFC, with optional sweeping canopy overlay and biomes; field, canopy, biomes, solidity and attempts apply; field mixed switches terrain families across biomes and forces biomes on. CSG preset applies only to primitives/pruned. Preset still selects the palette and atmosphere.';
      } else if (mode === 'pruned') {
        note.textContent = 'pruned uses its own CSG presets (lattice/roots/coral/ruins), seed, erosion and LNH BFS pruning, plus the optional canopy overlay; field, biomes, solidity and attempts are WFC-only and are not sent. Preset still selects the palette and atmosphere.';
      } else {
        note.textContent = 'primitives uses its own CSG presets (garden/spires/caverns/crystals), seed and the optional canopy overlay; field, biomes, solidity and attempts are WFC-only and are not sent. Preset still selects the palette and atmosphere.';
      }
    }
  }
  function onFormatChange() {
    const format = $('admin-format').value || 'chunks';
    fillModeOptions(format, $('admin-mode').value);
    fillCsgPresets($('admin-mode').value, null, format);
    syncGenModeFields();
  }
  function gotoModalOpen() {
    return !gotoModal.classList.contains('hidden');
  }
  function closeGotoModal() {
    gotoModal.classList.add('hidden');
    gotoStatus.textContent = '';
  }
  function openGotoModal() {
    if (!controller.getState().authenticated) return;
    gotoStatus.textContent = '';
    gotoInput.value = '';
    gotoModal.classList.remove('hidden');
    gotoInput.focus();
  }
  async function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try { await navigator.clipboard.writeText(text); return true; } catch (_) {}
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = typeof document.execCommand === 'function' && document.execCommand('copy');
      ta.remove();
      return !!ok;
    } catch (_) {
      return false;
    }
  }
  function genModalOpen() {
    return !genModal.classList.contains('hidden');
  }
  function closeGenModal() {
    genModal.classList.add('hidden');
    genStatus.textContent = '';
  }
  function openGenModal() {
    populateGenForm(currentWorld);
    genStatus.textContent = '';
    genModal.classList.remove('hidden');
    const first = $('admin-preset');
    if (first) first.focus();
  }
  function cancelGenModal() {
    if (!genModalOpen()) return;
    // Discard unsaved edits and restore the current server values.
    populateGenForm(currentWorld);
    closeGenModal();
    if (!adminPanel.classList.contains('hidden')) genOpenBtn.focus();
  }
  function readGenSettings() {
    const num = (id) => Number($(id).value);
    const format = $('admin-format').value || 'chunks';
    const mode = $('admin-mode').value;
    return WFCApp.genSettingsFor(format, mode, {
      preset: $('admin-preset').value,
      field: $('admin-field').value,
      canopy: $('admin-canopy').checked,
      biomes: $('admin-biomes').checked,
      csg_preset: $('admin-csg-preset').value,
      seed: num('admin-seed'),
      solidity: num('admin-solidity'),
      attempts: num('admin-attempts'),
    });
  }
  function readLiveSettings() {
    const num = (id) => Number($(id).value);
    return {
      view_radius: num('admin-view-radius'),
      view_height: num('admin-view-height'),
      memory_chunks: num('admin-memory'),
      lnh_chunks: num('admin-lnh'),
    };
  }
  function adminFailed(target) {
    (target || adminStatus).textContent = 'Not connected as admin.';
  }
  function adminBusy(target) {
    if (!pendingAdminSource) return false;
    (target || adminStatus).textContent =
      'An admin operation is still in progress…';
    return true;
  }
  adminForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    if (adminBusy(adminStatus)) return;
    pendingAdminSource = 'main';
    if (!controller.admin('set_settings', readLiveSettings())) {
      pendingAdminSource = null;
      adminFailed();
      return;
    }
    adminStatus.textContent = 'Applying settings…';
  });
  copyLocationBtn.addEventListener('click', async () => {
    const text = controller.copyLocation();
    if (!text) {
      ui.showToast('Not connected to the world.');
      return;
    }
    if (await copyText(text)) {
      ui.showToast('Location copied.');
    } else if (typeof window.prompt === 'function') {
      window.prompt('Copy this location:', text);
    } else {
      ui.showToast('Could not copy the location.');
    }
  });
  gotoLocationBtn.addEventListener('click', openGotoModal);
  if (horizontalMoveBtn) {
    horizontalMoveBtn.addEventListener('click', () => {
      horizontalMove = !horizontalMove;
      renderHorizontalMove();
      if (viewer && typeof viewer.setHorizontalMove === 'function')
        viewer.setHorizontalMove(horizontalMove);
    });
  }
  gotoCancelBtn.addEventListener('click', closeGotoModal);
  gotoModal.addEventListener('click', (ev) => {
    if (ev.target === gotoModal) closeGotoModal();
  });
  gotoForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const result = controller.gotoLocation(gotoInput.value);
    if (!result.ok) {
      gotoStatus.textContent = result.error || 'Invalid location.';
      gotoInput.focus();
      return;
    }
    closeGotoModal();
    ui.showToast('Moved to location.');
  });
  genOpenBtn.addEventListener('click', openGenModal);
  genCancelBtn.addEventListener('click', cancelGenModal);
  $('admin-format').addEventListener('change', onFormatChange);
  $('admin-mode').addEventListener('change', syncGenModeFields);
  $('admin-field').addEventListener('change', syncGenModeFields);
  genForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    if (adminBusy(genStatus)) return;
    pendingAdminSource = 'gen';
    if (!controller.admin('set_settings', readGenSettings(), { reset: true })) {
      pendingAdminSource = null;
      adminFailed(genStatus);
      return;
    }
    genStatus.textContent = 'Applying settings and resetting the world…';
  });
  genModal.addEventListener('click', (ev) => {
    if (ev.target === genModal) cancelGenModal();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape') return;
    if (genModalOpen()) {
      ev.preventDefault();
      cancelGenModal();
    } else if (gotoModalOpen()) {
      ev.preventDefault();
      closeGotoModal();
    }
  });
  $('admin-reset').addEventListener('click', () => {
    if (adminBusy(adminStatus)) return;
    if (!window.confirm('Reset the world for all users? Every generated chunk will be deleted.')) return;
    pendingAdminSource = 'main';
    if (!controller.admin('reset_world')) { pendingAdminSource = null; adminFailed(); return; }
    adminStatus.textContent = 'Resetting the world…';
  });
  $('admin-shutdown').addEventListener('click', () => {
    if (adminBusy(adminStatus)) return;
    if (!window.confirm('Shut down the server process? All users will be disconnected.')) return;
    pendingAdminSource = 'main';
    if (!controller.admin('shutdown')) { pendingAdminSource = null; adminFailed(); return; }
    adminStatus.textContent = 'Shutting down…';
  });
  // Refresh the elapsed seconds in the loading indicator without waiting for
  // the next server status message.
  setInterval(() => controller.refreshLoading(), 500);
  window.addEventListener('beforeunload', () => controller.dispose());
})();

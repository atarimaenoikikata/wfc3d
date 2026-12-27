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
  };

  let viewer = null;
  let toastTimer = 0;
  let currentWorld = null;
  let pendingAdminSource = null;

  function fitView() {
    const h = window.innerHeight + 'px';
    viewEl.style.height = h;
    viewEl.style.minHeight = h;
  }
  fitView();
  window.addEventListener('resize', fitView);

  if (location.protocol !== 'https:') tlsWarning.classList.remove('hidden');

  function eyeKey(world) {
    return 'wfc-eye:' + [world.preset, world.field, world.mode || 'wfc',
      world.seed, world.solidity, world.attempts].join('|');
  }
  function loadEye(world) {
    try {
      const v = JSON.parse(localStorage.getItem(eyeKey(world)) || 'null');
      if (Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)) return v;
    } catch (_) {}
    return [8, 26, 8];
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
      if (!online) closeGotoModal();
      if (state === 'online') disconnectBtn.classList.remove('hidden');
      else if (state === 'offline') disconnectBtn.classList.add('hidden');
    },
    setWorld(world) {
      currentWorld = world;
      const mode = world.mode || 'wfc';
      const usesWfc = WFCApp.modeUsesWfc(mode);
      worldTitle.textContent = world.preset + ' / ' + world.field + ' · ' + mode;
      const radius = Number(world.view_radius);
      worldSub.textContent = (usesWfc
        ? 'seed ' + world.seed
        : 'csg ' + (world.csg_preset || WFCApp.defaultCsgPreset(mode)) +
          ' · seed ' + world.seed) +
        ' · view radius ' +
        (Number.isFinite(radius) ? radius : world.view_radius) +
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
      if (!isAdmin) {
        adminStatus.textContent = '';
        pendingAdminSource = null;
        closeGenModal();
        return;
      }
      if (!world) return;
      currentWorld = world;
      setVal('admin-view-radius', world.view_radius);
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
      if (lnh.mode && lnh.mode !== 'wfc') {
        const parts = [lnh.mode];
        if (lnh.mode === 'hybrid') {
          parts.push((lnh.chunks ?? '—') + ' / ' + (lnh.limit ?? '—') + ' wfc');
        }
        parts.push(Number(lnh.layer_records || 0).toLocaleString() + ' rec');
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
        Object.assign({ palette, height: window.innerHeight, pointerLock: true }, env || {}));
      return viewer;
    },
    initialEye: loadEye,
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
  function fillCsgPresets(mode, selected) {
    const sel = $('admin-csg-preset');
    if (!sel) return;
    const names = WFCApp.csgPresetsForMode(mode);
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
        : WFCApp.defaultCsgPreset(mode);
      sel.value = want;
    }
  }
  function populateGenForm(world) {
    if (!world) return;
    setVal('admin-preset', world.preset);
    setVal('admin-field', world.field);
    const mode = world.mode || 'wfc';
    setVal('admin-mode', mode);
    fillCsgPresets(mode, world.csg_preset);
    setVal('admin-seed', world.seed);
    setVal('admin-solidity', world.solidity);
    setVal('admin-attempts', world.attempts);
    syncGenModeFields();
  }
  function syncGenModeFields() {
    const mode = $('admin-mode').value;
    const showWfc = WFCApp.modeUsesWfc(mode);
    const showCsg = WFCApp.modeUsesCsgPreset(mode);
    if (showCsg) fillCsgPresets(mode, $('admin-csg-preset').value);
    for (const el of genForm.querySelectorAll('[data-wfc-only]')) {
      el.classList.toggle('hidden', !showWfc);
      if ('disabled' in el) el.disabled = !showWfc;
    }
    for (const el of genForm.querySelectorAll('[data-csg-only]')) {
      el.classList.toggle('hidden', !showCsg);
      if ('disabled' in el) el.disabled = !showCsg;
    }
    const note = $('gen-mode-note');
    if (note) {
      note.textContent = showWfc
        ? 'CSG preset applies only to primitives/pruned. WFC modes generate geometry from WFC + canopy.'
        : (mode === 'pruned'
          ? 'pruned uses its own CSG presets (lattice/roots/coral/ruins), seed, erosion and LNH BFS pruning; field, solidity and attempts are WFC-only and are not sent. Preset still selects the palette and atmosphere.'
          : 'primitives uses its own CSG presets (garden/spires/caverns/crystals) and the seed; field, solidity and attempts are WFC-only and are not sent. Preset still selects the palette and atmosphere.');
    }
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
    const mode = $('admin-mode').value;
    const settings = { preset: $('admin-preset').value, mode,
                       seed: num('admin-seed') };
    if (WFCApp.modeUsesWfc(mode)) {
      settings.field = $('admin-field').value;
      settings.solidity = num('admin-solidity');
      settings.attempts = num('admin-attempts');
    }
    if (WFCApp.modeUsesCsgPreset(mode)) {
      settings.csg_preset = $('admin-csg-preset').value;
    }
    return settings;
  }
  function readLiveSettings() {
    const num = (id) => Number($(id).value);
    return {
      view_radius: num('admin-view-radius'),
      memory_chunks: num('admin-memory'),
      lnh_chunks: num('admin-lnh'),
    };
  }
  function adminFailed(target) {
    (target || adminStatus).textContent = 'Not connected as admin.';
  }
  adminForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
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
  $('admin-mode').addEventListener('change', syncGenModeFields);
  genForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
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
    if (!window.confirm('Reset the world for all users? Every generated chunk will be deleted.')) return;
    pendingAdminSource = 'main';
    if (!controller.admin('reset_world')) { pendingAdminSource = null; adminFailed(); return; }
    adminStatus.textContent = 'Resetting the world…';
  });
  $('admin-shutdown').addEventListener('click', () => {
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

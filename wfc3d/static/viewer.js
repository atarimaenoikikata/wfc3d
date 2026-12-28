// Client-side voxel renderer for the WFC world.
//
// Plain ES script (no imports, no CDN): it is injected either by the anywidget
// glue or by the standalone HTML export.  Usage:
//
//     const viewer = WFC.createViewer(container, options);
//     viewer.setChunk(cx, cy, cz, new Uint8Array(16*16*16));
//
// The mesher runs in the browser: for every solid voxel it emits a quad for
// each of the six faces whose neighbour is empty, so a chunk becomes a single
// vertex buffer that is drawn with a per-chunk uniform offset.

const WFC = (() => {
  const CP = 16;              // voxels per chunk side
  const CP2 = CP * CP;
  const CP3 = CP * CP * CP;
  const SOLID_UNKNOWN = -1;   // neighbour chunk not loaded: hide the face

  const FACES = [
    // dir, normal, corner offsets (two triangles, counter clockwise from outside)
    { d: [1, 0, 0], n: [1, 0, 0], q: [[1,0,0],[1,1,0],[1,1,1],[1,0,0],[1,1,1],[1,0,1]] },
    { d: [-1, 0, 0], n: [-1, 0, 0], q: [[0,0,1],[0,1,1],[0,1,0],[0,0,1],[0,1,0],[0,0,0]] },
    { d: [0, 1, 0], n: [0, 1, 0], q: [[0,1,0],[0,1,1],[1,1,1],[0,1,0],[1,1,1],[1,1,0]] },
    { d: [0, -1, 0], n: [0, -1, 0], q: [[0,0,0],[1,0,0],[1,0,1],[0,0,0],[1,0,1],[0,0,1]] },
    { d: [0, 0, 1], n: [0, 0, 1], q: [[1,0,1],[1,1,1],[0,1,1],[1,0,1],[0,1,1],[0,0,1]] },
    { d: [0, 0, -1], n: [0, 0, -1], q: [[0,0,0],[0,1,0],[1,1,0],[0,0,0],[1,1,0],[1,0,0]] },
  ];
  // Baked face shading: keeps the shader tiny and the look readable.
  const SHADE = [0.86, 0.66, 1.0, 0.42, 0.78, 0.58];

  // Flat copies of the face tables for the mesher hot loop (no object/array
  // property lookups or per-face allocations).
  const FACE_DX = new Int8Array(6);
  const FACE_DY = new Int8Array(6);
  const FACE_DZ = new Int8Array(6);
  const FACE_QUAD = new Int8Array(6 * 6 * 3);
  for (let f = 0; f < 6; f++) {
    FACE_DX[f] = FACES[f].d[0];
    FACE_DY[f] = FACES[f].d[1];
    FACE_DZ[f] = FACES[f].d[2];
    for (let v = 0; v < 6; v++) {
      const q = FACES[f].q[v];
      const o = (f * 6 + v) * 3;
      FACE_QUAD[o] = q[0];
      FACE_QUAD[o + 1] = q[1];
      FACE_QUAD[o + 2] = q[2];
    }
  }

  // ---------------------------------------------------------------- matrices
  const M4 = {
    identity: () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    perspective(fovy, aspect, near, far) {
      const f = 1 / Math.tan(fovy / 2);
      const nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    },
    lookAt(eye, target, up) {
      const z = norm(sub(eye, target));
      const x = norm(cross(up, z));
      const y = cross(z, x);
      return new Float32Array([
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
      ]);
    },
    mul(a, b) {  // a * b, column major
      const o = new Float32Array(16);
      for (let c = 0; c < 4; c++)
        for (let r = 0; r < 4; r++) {
          let s = 0;
          for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
          o[c * 4 + r] = s;
        }
      return o;
    },
  };
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; };

  // --------------------------------------------------------------- shaders
  const VS = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 a_pos;
  layout(location=1) in vec3 a_col;
  uniform vec3 u_origin;
  uniform float u_voxelScale;
  uniform mat4 u_viewProj;
  uniform vec3 u_eye;
  out vec3 v_col;
  out vec3 v_pos;
  out vec3 v_vpos;
  out float v_dist;
  void main() {
    vec3 vp = u_origin + a_pos;
    vec3 p = vp * u_voxelScale;
    v_col = a_col;
    v_pos = p;
    v_vpos = vp;
    v_dist = length(p - u_eye);
    gl_Position = u_viewProj * vec4(p, 1.0);
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec3 v_col;
  in vec3 v_pos;
  in vec3 v_vpos;
  in float v_dist;
  uniform vec3 u_fogColor;
  uniform float u_fogNear;
  uniform float u_fogFar;
  uniform float u_mistLevel;
  uniform float u_mistHeight;
  uniform float u_mistStrength;
  out vec4 fragColor;
  float vhash(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
  }
  void main() {
    // Crisp 4x4 sub-voxel pixel grain so block faces feel textured at small scale.
    vec3 cell = floor(v_vpos * 4.0 + 1e-4);
    float grain = vhash(cell);
    vec3 baseCol = v_col * (0.86 + 0.24 * grain);
    float distF = clamp((v_dist - u_fogNear) / max(u_fogFar - u_fogNear, 1e-3), 0.0, 1.0);
    distF = distF * distF * (3.0 - 2.0 * distF);
    // Low-lying mist: fades out with height above mistLevel.
    float mistF = exp(-max(v_pos.y - u_mistLevel, 0.0) / max(u_mistHeight, 1e-3)) * u_mistStrength;
    float f = clamp(max(distF, mistF), 0.0, 1.0);
    fragColor = vec4(mix(baseCol, u_fogColor, f), 1.0);
  }`;

  // Semitransparent boxes drawn in place of chunks still waiting for the
  // server/GPC (green-tinted for the chunk currently generating).  The vertex
  // shader expands a unit cube to a whole chunk.
  const PENDING_VS = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 a_pos;
  layout(location=1) in float a_shade;
  uniform vec3 u_origin;
  uniform float u_voxelScale;
  uniform mat4 u_viewProj;
  out float v_shade;
  void main() {
    vec3 vp = u_origin + a_pos * 16.0;
    v_shade = a_shade;
    gl_Position = u_viewProj * vec4(vp * u_voxelScale, 1.0);
  }`;

  const PENDING_FS = `#version 300 es
  precision highp float;
  in float v_shade;
  uniform vec3 u_color;
  uniform float u_alpha;
  out vec4 fragColor;
  void main() {
    fragColor = vec4(u_color * v_shade, u_alpha);
  }`;

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS))
      throw new Error('shader: ' + gl.getShaderInfoLog(sh));
    return sh;
  }

  // ------------------------------------------------------------------ viewer
  function createViewer(container, options = {}) {
    // NOTE: Object.assign copies `undefined` too, so pass only defined keys.
    const opts = {
      palette: [[0, 0, 0], [110, 110, 120]],
      sky: [0.16, 0.21, 0.29],
      fogNear: 90,
      fogFar: 260,
      mistLevel: 0,
      mistHeight: 18,
      mistStrength: 0,
      voxelScale: 1,
      moveSpeed: 26,
      fov: 1.15,
    };
    for (const [k, v] of Object.entries(options || {})) {
      if (v !== undefined && v !== null) opts[k] = v;
    }
    // A palette that does not cover the material ids would paint everything
    // magenta; an empty/absent one must fall back to the default.
    if (!Array.isArray(opts.palette) || opts.palette.length === 0)
      opts.palette = [[0, 0, 0], [110, 110, 120]];
    if (!Array.isArray(opts.sky) || opts.sky.length !== 3) opts.sky = [0.16, 0.21, 0.29];
    if (!Array.isArray(opts.fogColor) || opts.fogColor.length !== 3) opts.fogColor = opts.sky;
    const num = (v, d) => (Number.isFinite(v) ? v : d);
    opts.fogNear = num(opts.fogNear, 90);
    opts.fogFar = num(opts.fogFar, 260);
    opts.mistLevel = num(opts.mistLevel, 0);
    opts.mistHeight = num(opts.mistHeight, 18);
    opts.mistStrength = num(opts.mistStrength, 0);
    opts.voxelScale = Math.max(0.05, num(opts.voxelScale, 1));
    opts.moveSpeed = num(opts.moveSpeed, 26);
    opts.fov = num(opts.fov, 1.15);
    opts.drawDistance = num(opts.drawDistance, 8);
    opts.height = num(opts.height, 520);
    const pointerLockEnabled = opts.pointerLock === true;
    let horizontalMove = opts.horizontalMove === true;

    const canvas = document.createElement('canvas');
    canvas.tabIndex = 0;
    canvas.style.cssText = 'width:100%;height:100%;display:block;outline:none;cursor:grab;border-radius:6px';
    // NOTE: `height:100%` only resolves against a *definite* height, so the
    // container gets an explicit one (min-height alone leaves the canvas at its
    // 150px intrinsic height in JupyterLab).
    container.style.position = 'relative';
    container.style.overflow = 'hidden';
    container.style.height = opts.height + 'px';
    container.style.minHeight = opts.height + 'px';
    container.appendChild(canvas);

    const hud = document.createElement('div');
    hud.style.cssText = 'position:absolute;left:8px;bottom:6px;font:11px/1.45 ui-monospace,monospace;' +
      'color:#cfe3ff;background:rgba(8,12,20,.55);padding:6px 8px;border-radius:6px;' +
      'pointer-events:none;white-space:pre';
    hud.textContent = pointerLockEnabled
      ? 'click: capture mouse   WASD: move   Q/E: up/down   wheel: speed   shift: faster   Esc: release'
      : 'click: capture keys   drag: look   WASD: move   Q/E: up/down   wheel: speed   shift: faster   Esc: release';
    container.appendChild(hud);

    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) {
      container.innerHTML = '<p style="color:#f88">WebGL2 is not available in this browser.</p>';
      throw new Error('no webgl2');
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
      throw new Error('link: ' + gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    const uOrigin = gl.getUniformLocation(prog, 'u_origin');
    const uViewProj = gl.getUniformLocation(prog, 'u_viewProj');
    const uEye = gl.getUniformLocation(prog, 'u_eye');
    const uFogColor = gl.getUniformLocation(prog, 'u_fogColor');
    const uFogNear = gl.getUniformLocation(prog, 'u_fogNear');
    const uFogFar = gl.getUniformLocation(prog, 'u_fogFar');
    const uMistLevel = gl.getUniformLocation(prog, 'u_mistLevel');
    const uMistHeight = gl.getUniformLocation(prog, 'u_mistHeight');
    const uMistStrength = gl.getUniformLocation(prog, 'u_mistStrength');
    const uVoxelScale = gl.getUniformLocation(prog, 'u_voxelScale');

    const pendingProg = gl.createProgram();
    gl.attachShader(pendingProg, compile(gl, gl.VERTEX_SHADER, PENDING_VS));
    gl.attachShader(pendingProg, compile(gl, gl.FRAGMENT_SHADER, PENDING_FS));
    gl.linkProgram(pendingProg);
    if (!gl.getProgramParameter(pendingProg, gl.LINK_STATUS))
      throw new Error('link: ' + gl.getProgramInfoLog(pendingProg));
    const puOrigin = gl.getUniformLocation(pendingProg, 'u_origin');
    const puViewProj = gl.getUniformLocation(pendingProg, 'u_viewProj');
    const puVoxelScale = gl.getUniformLocation(pendingProg, 'u_voxelScale');
    const puColor = gl.getUniformLocation(pendingProg, 'u_color');
    const puAlpha = gl.getUniformLocation(pendingProg, 'u_alpha');
    const pendingVao = gl.createVertexArray();
    const pendingBuffer = gl.createBuffer();
    {
      const verts = [];
      for (let f = 0; f < 6; f++) {
        const F = FACES[f], s = SHADE[f];
        for (const q of F.q) verts.push(q[0], q[1], q[2], s);
      }
      gl.bindVertexArray(pendingVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, pendingBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
      gl.bindVertexArray(null);
    }

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    let palette = opts.palette;
    // Pre-shaded palette: shaded[(material * 6 + face) * 3 + channel].
    const shadedPalette = new Uint8Array(256 * 6 * 3);
    function fillPalette(pal) {
      for (let i = 0; i < 256; i++) {
        const c = pal[Math.min(i, pal.length - 1)] || [255, 0, 255];
        for (let f = 0; f < 6; f++) {
          const o = (i * 6 + f) * 3;
          const s = SHADE[f];
          shadedPalette[o] = c[0] * s | 0;
          shadedPalette[o + 1] = c[1] * s | 0;
          shadedPalette[o + 2] = c[2] * s | 0;
        }
      }
    }
    // The initial palette must be baked into shadedPalette too: otherwise the
    // mesher reads all-zero colours and every block renders black.
    fillPalette(opts.palette);
    function setPalette(pal) {
      if (!Array.isArray(pal) || pal.length === 0) return;
      palette = pal;
      fillPalette(pal);
      chunks.forEach((_, key) => markDirty(key));
      dirtyView = true;
    }

    // ---- chunk store -----------------------------------------------------
    const chunks = new Map();   // 'cx,cy,cz' -> Uint8Array(4096)
    const meshes = new Map();   // 'cx,cy,cz' -> {vao, buffer, count, cx, cy, cz}
    const pendingChunks = new Map(); // 'cx,cy,cz' -> {kind, cx, cy, cz}
    const dirtyMeshes = new Set();   // keys whose GPU mesh needs rebuilding
    const keyOf = (c) => keyOfXYZ(c[0], c[1], c[2]);
    const keyOfXYZ = (cx, cy, cz) => cx + ',' + cy + ',' + cz;
    const parseKey = (k) => k.split(',').map(Number);
    // One reusable vertex scratch buffer: WebGL's bufferData copies it before
    // the next chunk is meshed, so no per-mesh allocation/GC pressure.
    const meshScratch = new Uint8Array(CP3 * 6 * 36);

    function meshChunk(cx, cy, cz) {
      const data = chunks.get(keyOfXYZ(cx, cy, cz));
      if (!data) return null;
      // Fetch the six neighbour arrays once; the inner loop never touches the
      // Map or builds key strings.
      const neighbours = [
        chunks.get(keyOfXYZ(cx + 1, cy, cz)),
        chunks.get(keyOfXYZ(cx - 1, cy, cz)),
        chunks.get(keyOfXYZ(cx, cy + 1, cz)),
        chunks.get(keyOfXYZ(cx, cy - 1, cz)),
        chunks.get(keyOfXYZ(cx, cy, cz + 1)),
        chunks.get(keyOfXYZ(cx, cy, cz - 1)),
      ];
      const out = meshScratch;
      let o = 0;
      for (let x = 0; x < CP; x++) {
        for (let y = 0; y < CP; y++) {
          for (let z = 0; z < CP; z++) {
            const m = data[x * CP2 + y * CP + z];
            if (!m) continue;
            for (let f = 0; f < 6; f++) {
              const nx = x + FACE_DX[f];
              const ny = y + FACE_DY[f];
              const nz = z + FACE_DZ[f];
              let nb;
              if (nx >= 0 && nx < CP && ny >= 0 && ny < CP && nz >= 0 && nz < CP) {
                nb = data[nx * CP2 + ny * CP + nz];
              } else {
                const other = neighbours[f];
                if (!other) nb = SOLID_UNKNOWN;
                else {
                  let lx = nx, ly = ny, lz = nz;
                  if (lx < 0) lx += CP; else if (lx >= CP) lx -= CP;
                  if (ly < 0) ly += CP; else if (ly >= CP) ly -= CP;
                  if (lz < 0) lz += CP; else if (lz >= CP) lz -= CP;
                  nb = other[lx * CP2 + ly * CP + lz];
                }
              }
              if (nb !== 0 && nb !== SOLID_UNKNOWN) continue;   // hidden face
              // A frontier face (neighbour chunk missing) *is* drawn, so the
              // border of the loaded world looks like a solid wall instead of
              // letting the camera see through the terrain.
              const co = (m * 6 + f) * 3;
              const cr = shadedPalette[co];
              const cg = shadedPalette[co + 1];
              const cb = shadedPalette[co + 2];
              const qo = f * 18;
              for (let v = 0; v < 6; v++) {
                const q = qo + v * 3;
                out[o++] = (x + FACE_QUAD[q]) & 255;
                out[o++] = (y + FACE_QUAD[q + 1]) & 255;
                out[o++] = (z + FACE_QUAD[q + 2]) & 255;
                out[o++] = cr; out[o++] = cg; out[o++] = cb;
              }
            }
          }
        }
      }
      return out.subarray(0, o);
    }

    function upload(key) {
      const coords = parseKey(key);
      const verts = meshChunk(coords[0], coords[1], coords[2]);
      let mesh = meshes.get(key);
      if (!verts || verts.length === 0) {
        if (mesh) { gl.deleteBuffer(mesh.buffer); gl.deleteVertexArray(mesh.vao); meshes.delete(key); }
        return;
      }
      if (!mesh) {
        mesh = { vao: gl.createVertexArray(), buffer: gl.createBuffer(), count: 0,
          cx: coords[0], cy: coords[1], cz: coords[2] };
        meshes.set(key, mesh);
        gl.bindVertexArray(mesh.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.UNSIGNED_BYTE, false, 6, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 6, 3);
      }
      gl.bindVertexArray(mesh.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      mesh.count = verts.length / 6;
      gl.bindVertexArray(null);
    }

    function markDirty(key) {
      dirtyMeshes.add(key);
      dirtyView = true;
    }

    function markNeighboursDirty(cx, cy, cz) {
      const dirs = [
        [cx + 1, cy, cz], [cx - 1, cy, cz],
        [cx, cy + 1, cz], [cx, cy - 1, cz],
        [cx, cy, cz + 1], [cx, cy, cz - 1],
      ];
      for (const c of dirs) {
        const k = keyOfXYZ(c[0], c[1], c[2]);
        if (chunks.has(k)) markDirty(k);
      }
    }

    // Rebuild at most a few milliseconds of dirty meshes per frame so a burst
    // of incoming chunks cannot block the render loop for a whole frame.
    function processDirtyMeshes(budgetMs = 4) {
      if (dirtyMeshes.size === 0) return;
      const deadline = performance.now() + budgetMs;
      for (const key of dirtyMeshes) {
        dirtyMeshes.delete(key);
        if (chunks.has(key)) upload(key);
        if (performance.now() >= deadline) break;
      }
      dirtyView = true;
    }

    function setChunk(cx, cy, cz, data) {
      const key = keyOfXYZ(cx, cy, cz);
      chunks.set(key, data);
      pendingChunks.delete(key);
      markDirty(key);
      markNeighboursDirty(cx, cy, cz);
      dirtyView = true;
    }

    function removeChunk(cx, cy, cz) {
      const key = keyOfXYZ(cx, cy, cz);
      chunks.delete(key);
      pendingChunks.delete(key);
      dirtyMeshes.delete(key);
      const mesh = meshes.get(key);
      if (mesh) {
        gl.deleteBuffer(mesh.buffer);
        gl.deleteVertexArray(mesh.vao);
        meshes.delete(key);
      }
      markNeighboursDirty(cx, cy, cz);
      dirtyView = true;
    }

    function clear() {
      for (const mesh of meshes.values()) {
        gl.deleteBuffer(mesh.buffer);
        gl.deleteVertexArray(mesh.vao);
      }
      meshes.clear();
      chunks.clear();
      pendingChunks.clear();
      dirtyMeshes.clear();
      dirtyView = true;
    }

    function setPendingChunks(list, current) {
      pendingChunks.clear();
      const validCoord = (c) =>
        Array.isArray(c) && c.length === 3 && c.every(Number.isFinite);
      const currentKey = validCoord(current) ? keyOf(current) : null;
      if (Array.isArray(list)) {
        for (const c of list) {
          if (!validCoord(c)) continue;
          const key = keyOf(c);
          if (chunks.has(key)) continue;
          pendingChunks.set(key, {
            kind: key === currentKey ? 'current' : 'queued',
            cx: c[0], cy: c[1], cz: c[2],
          });
        }
      }
      dirtyView = true;
    }

    // ---- camera ----------------------------------------------------------
    const eye = [16, 20, 16];
    let yaw = -2.2, pitch = -0.25;
    const cam = { speed: opts.moveSpeed };
    let dirtyView = true;
    const keys = new Set();
    let lastCamChunk = null;
    let onCameraChunk = null;
    let onCameraLook = null;
    let lastLookForward = null;
    let lastLookAt = 0;

    function forwardVec() {
      return [Math.cos(pitch) * Math.cos(yaw), Math.sin(pitch),
        Math.cos(pitch) * Math.sin(yaw)];
    }

    const doc = typeof document !== 'undefined' ? document : null;
    const isLocked = () => !!doc && doc.pointerLockElement === canvas;
    let locked = false;
    function requestLock() {
      if (!pointerLockEnabled || isLocked()) return;
      if (typeof canvas.requestPointerLock !== 'function') return;
      try {
        const p = canvas.requestPointerLock();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } catch (_) {}
    }
    function onPointerLockChange() {
      const nowLocked = isLocked();
      if (nowLocked === locked) return;
      locked = nowLocked;
      last = null;
      keys.clear();
      canvas.style.cursor = locked ? 'none' : 'grab';
    }
    if (pointerLockEnabled && doc && doc.addEventListener) {
      doc.addEventListener('pointerlockchange', onPointerLockChange);
    }

    canvas.addEventListener('pointerdown', (e) => {
      if (e.preventDefault) e.preventDefault();
      if (e.stopPropagation) e.stopPropagation();
      canvas.focus();
      if (pointerLockEnabled) requestLock();
      if (isLocked()) return;
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
      canvas.style.cursor = 'grabbing';
      last = [e.clientX, e.clientY];
    });
    let last = null;
    canvas.addEventListener('pointermove', (e) => {
      if (isLocked()) return;
      if (!last) return;
      if (e.stopPropagation) e.stopPropagation();
      yaw += (e.clientX - last[0]) * 0.005;
      pitch -= (e.clientY - last[1]) * 0.005;
      pitch = Math.max(-1.5, Math.min(1.5, pitch));
      last = [e.clientX, e.clientY];
      dirtyView = true;
    });
    // Pointer lock reports raw mouse deltas through mousemove, not pointermove.
    canvas.addEventListener('mousemove', (e) => {
      if (!isLocked()) return;
      yaw += (e.movementX || 0) * 0.005;
      pitch -= (e.movementY || 0) * 0.005;
      pitch = Math.max(-1.5, Math.min(1.5, pitch));
      dirtyView = true;
    });
    const endDrag = (e) => {
      last = null;
      if (!isLocked()) canvas.style.cursor = 'grab';
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.stopPropagation) e.stopPropagation();
      cam.speed = Math.max(4, Math.min(180, cam.speed * (e.deltaY > 0 ? 0.9 : 1.1)));
      dirtyView = true;
    }, { passive: false });

    // Keyboard capture: while the canvas has focus, swallow plain keys in the
    // capture phase before JupyterLab's global shortcuts see them (otherwise
    // WASD -- especially 'd' -- deletes the notebook cell).  Modifier combos
    // (Ctrl/Meta/Alt) are left alone so browser/OS shortcuts still work, and
    // Escape releases focus back to the notebook.
    const hasFocus = () =>
      typeof document !== 'undefined' && document.activeElement === canvas;
    const stopKey = (e) => {
      if (e.preventDefault) e.preventDefault();
      if (e.stopImmediatePropagation) e.stopImmediatePropagation();
      else if (e.stopPropagation) e.stopPropagation();
    };
    const onKeyDown = (e) => {
      if (!hasFocus()) return;
      const k = String(e.key || '').toLowerCase();
      if (k === 'escape') {
        if (isLocked() && doc && typeof doc.exitPointerLock === 'function') {
          try { doc.exitPointerLock(); } catch (_) {}
        }
        canvas.blur();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      stopKey(e);
      keys.add(k);
      dirtyView = true;
    };
    const onKeyUp = (e) => {
      const k = String(e.key || '').toLowerCase();
      if (!hasFocus() && !keys.has(k)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (hasFocus() || keys.has(k)) stopKey(e);
      keys.delete(k);
    };
    const onWindowBlur = () => keys.clear();
    const keyTarget = (typeof window !== 'undefined' && window.addEventListener)
      ? window : canvas;
    const captureKeys = keyTarget === window;
    keyTarget.addEventListener('keydown', onKeyDown, captureKeys);
    keyTarget.addEventListener('keyup', onKeyUp, captureKeys);
    if (typeof window !== 'undefined' && window.addEventListener)
      window.addEventListener('blur', onWindowBlur);
    canvas.addEventListener('blur', () => keys.clear());

    function stepCamera(dt) {
      let speed = cam.speed * (keys.has('shift') ? 3 : 1) * dt;
      // Horizontal lock: W/S follow the camera's yaw in the XZ plane and A/D
      // strafe across it, keeping eye.y unchanged (Q/E still move vertically).
      const forward = horizontalMove
        ? [Math.cos(yaw), 0, Math.sin(yaw)]
        : forwardVec();
      const right = norm(cross(forward, [0, 1, 0]));
      let moved = false;
      const move = (v, k) => { if (!k) return; eye[0] += v[0] * k; eye[1] += v[1] * k; eye[2] += v[2] * k; moved = true; };
      if (keys.has('w')) move(forward, speed);
      if (keys.has('s')) move(forward, -speed);
      if (keys.has('d')) move(right, speed);
      if (keys.has('a')) move(right, -speed);
      if (keys.has('e')) { eye[1] += speed; moved = true; }
      if (keys.has('q')) { eye[1] -= speed; moved = true; }
      if (moved) dirtyView = true;
    }

    function cameraChunk() {
      const s = CP * opts.voxelScale;
      return [Math.floor(eye[0] / s), Math.floor(eye[1] / s), Math.floor(eye[2] / s)];
    }

    // ---- render loop -----------------------------------------------------
    let raf = 0, prev = performance.now(), fpsAvg = 60;
    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h;
        dirtyView = true;
      }
    }

    function frame(now) {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, (now - prev) / 1000);
      prev = now;
      fpsAvg = fpsAvg * 0.9 + (1 / Math.max(dt, 1e-3)) * 0.1;
      stepCamera(dt);
      const cc = cameraChunk();
      if (String(cc) !== String(lastCamChunk)) {
        lastCamChunk = cc;
        if (onCameraChunk) onCameraChunk(cc);
      }
      if (onCameraLook) {
        const f = forwardVec();
        if (!lastLookForward) {
          lastLookForward = f;
        } else {
          const dot = f[0] * lastLookForward[0] + f[1] * lastLookForward[1] +
            f[2] * lastLookForward[2];
          if (dot < 0.98 && now - lastLookAt >= 150) {
            lastLookForward = f;
            lastLookAt = now;
            onCameraLook(f);
          }
        }
      }
      resize();
      processDirtyMeshes();
      if (!dirtyView) return;
      dirtyView = false;

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(opts.sky[0], opts.sky[1], opts.sky[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const aspect = canvas.width / canvas.height;
      const proj = M4.perspective(opts.fov, aspect, 0.1, 2000);
      const forward = forwardVec();
      const view = M4.lookAt(eye, [eye[0] + forward[0], eye[1] + forward[1], eye[2] + forward[2]], [0, 1, 0]);
      const vp = M4.mul(proj, view);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(uViewProj, false, vp);
      gl.uniform3f(uEye, eye[0], eye[1], eye[2]);
      gl.uniform3f(uFogColor, opts.fogColor[0], opts.fogColor[1], opts.fogColor[2]);
      gl.uniform1f(uFogNear, opts.fogNear);
      gl.uniform1f(uFogFar, opts.fogFar);
      gl.uniform1f(uMistLevel, opts.mistLevel);
      gl.uniform1f(uMistHeight, opts.mistHeight);
      gl.uniform1f(uMistStrength, opts.mistStrength);
      gl.uniform1f(uVoxelScale, opts.voxelScale);

      let faces = 0;
      const sc = CP * opts.voxelScale;
      const lim = (opts.drawDistance || 8) ** 2;
      const lim2 = lim * sc * sc;
      const inRange = (cx, cy, cz) => {
        const dx = (cx + 0.5) * sc - eye[0];
        const dy = (cy + 0.5) * sc - eye[1];
        const dz = (cz + 0.5) * sc - eye[2];
        return dx * dx + dy * dy + dz * dz <= lim2;
      };
      for (const mesh of meshes.values()) {
        if (!inRange(mesh.cx, mesh.cy, mesh.cz)) continue;
        gl.uniform3f(uOrigin, mesh.cx * CP, mesh.cy * CP, mesh.cz * CP);
        gl.bindVertexArray(mesh.vao);
        gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
        faces += mesh.count / 6;
      }

      if (pendingChunks.size > 0) {
        gl.useProgram(pendingProg);
        gl.uniformMatrix4fv(puViewProj, false, vp);
        gl.uniform1f(puVoxelScale, opts.voxelScale);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.disable(gl.CULL_FACE);
        gl.bindVertexArray(pendingVao);
        for (const p of pendingChunks.values()) {
          if (!inRange(p.cx, p.cy, p.cz)) continue;
          const generating = p.kind === 'current';
          gl.uniform3f(puOrigin, p.cx * CP, p.cy * CP, p.cz * CP);
          if (generating) gl.uniform3f(puColor, 0.72, 0.88, 0.76);
          else gl.uniform3f(puColor, 0.62, 0.62, 0.66);
          gl.uniform1f(puAlpha, generating ? 0.32 : 0.10);
          if (generating) {
            // Keep the currently generating chunk as its own full box.
            gl.drawArrays(gl.TRIANGLES, 0, 36);
            continue;
          }
          // Queued placeholders form a shell: hide faces shared with any
          // other pending chunk so adjacent boxes don't stack alpha layers.
          for (let f = 0; f < 6; f++) {
            if (pendingChunks.has(keyOfXYZ(
              p.cx + FACE_DX[f], p.cy + FACE_DY[f], p.cz + FACE_DZ[f])))
              continue;
            gl.drawArrays(gl.TRIANGLES, f * 6, 6);
          }
        }
        gl.bindVertexArray(null);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        gl.enable(gl.CULL_FACE);
      }
      gl.bindVertexArray(null);
      lastFaces = faces;
      updateHud();
    }

    let lastFaces = 0;
    let statusLine = '';
    let lastHud = '';
    const fmt = (v, digits) => (Number.isFinite(v) ? v : 0).toFixed(digits);
    function updateHud() {
      const c = cameraChunk();
      const pos = eye.map((v) => fmt(v, 0)).join(',');
      const text =
        `chunk ${c.join(',')}   pos ${pos}\n` +
        `chunks ${chunks.size}  faces ${fmt(lastFaces / 1000, 1)}k  ` +
        `fps ${fmt(fpsAvg, 0)}  speed ${fmt(cam.speed, 0)}` +
        (statusLine ? '\n' + statusLine : '');
      if (text !== lastHud) { hud.textContent = text; lastHud = text; }
    }

    raf = requestAnimationFrame(frame);

    return {
      canvas,
      setPalette,
      setChunk,
      removeChunk,
      setPendingChunks,
      clear,
      cameraChunk,
      setCameraChunkListener(fn) { onCameraChunk = fn; },
      setCameraLookListener(fn) { onCameraLook = fn; },
      forward: () => forwardVec(),
      setEye(p) {
        // Defensive: a malformed payload (empty list, null, ...) must not put
        // NaN/undefined into the camera, the HUD would then throw every frame.
        if (!p || typeof p.length !== 'number' || p.length !== 3) return false;
        const q = [Number(p[0]), Number(p[1]), Number(p[2])];
        if (!q.every(Number.isFinite)) return false;
        eye[0] = q[0]; eye[1] = q[1]; eye[2] = q[2];
        dirtyView = true;
        return true;
      },
      setForward(f) {
        // Restore a look direction (e.g. from a copied location).  The vector
        // is normalised before deriving yaw/pitch, matching forwardVec().
        if (!f || typeof f.length !== 'number' || f.length !== 3) return false;
        const q = [Number(f[0]), Number(f[1]), Number(f[2])];
        if (!q.every(Number.isFinite)) return false;
        const len = Math.hypot(q[0], q[1], q[2]);
        if (!(len > 1e-9)) return false;
        const x = q[0] / len, y = q[1] / len, z = q[2] / len;
        pitch = Math.max(-1.5, Math.min(1.5, Math.asin(Math.max(-1, Math.min(1, y)))));
        if (Math.hypot(x, z) > 1e-9) yaw = Math.atan2(z, x);
        lastLookForward = null;
        dirtyView = true;
        return true;
      },
      eye: () => eye.slice(),
      setHorizontalMove(enabled) {
        horizontalMove = enabled === true;
        dirtyView = true;
        return horizontalMove;
      },
      setEnvironment(env) {
        if (!env) return;
        if (Array.isArray(env.sky) && env.sky.length === 3) opts.sky = env.sky;
        if (Array.isArray(env.fogColor) && env.fogColor.length === 3) opts.fogColor = env.fogColor;
        if (Number.isFinite(env.fogNear)) opts.fogNear = env.fogNear;
        if (Number.isFinite(env.fogFar)) opts.fogFar = env.fogFar;
        if (Number.isFinite(env.mistLevel)) opts.mistLevel = env.mistLevel;
        if (Number.isFinite(env.mistHeight)) opts.mistHeight = env.mistHeight;
        if (Number.isFinite(env.mistStrength)) opts.mistStrength = env.mistStrength;
        if (Number.isFinite(env.voxelScale)) opts.voxelScale = Math.max(0.05, env.voxelScale);
        if (Number.isFinite(env.drawDistance)) opts.drawDistance = env.drawDistance;
        dirtyView = true;
      },
      setStatus(text) {
        // Kernel-side status (generated/reused/...) must survive the HUD
        // refresh, so it is kept separately and appended to the live line.
        statusLine = text || '';
        lastHud = '';
        updateHud();
      },
      stats: () => ({ chunks: chunks.size, faces: lastFaces, fps: fpsAvg,
        pending: pendingChunks.size }),
      dispose() {
        cancelAnimationFrame(raf);
        keyTarget.removeEventListener('keydown', onKeyDown, captureKeys);
        keyTarget.removeEventListener('keyup', onKeyUp, captureKeys);
        if (typeof window !== 'undefined' && window.removeEventListener)
          window.removeEventListener('blur', onWindowBlur);
        if (pointerLockEnabled && doc && doc.removeEventListener)
          doc.removeEventListener('pointerlockchange', onPointerLockChange);
        if (isLocked() && doc && typeof doc.exitPointerLock === 'function') {
          try { doc.exitPointerLock(); } catch (_) {}
        }
        clear();
        canvas.remove();
        hud.remove();
      },
    };
  }

  return { createViewer, CP };
})();

if (typeof module !== 'undefined') module.exports = WFC;

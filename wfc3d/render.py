"""Client-side rendering of the generated world.

Two outputs, both using the same WebGL2 voxel renderer (``static/viewer.js``):

* :class:`WorldView` - an ``anywidget`` widget for the notebook.  The kernel
  pushes chunk payloads (4096 material bytes each) to the browser, the browser
  meshes them and streams new chunks whenever the camera enters a new chunk.
* :func:`export_html` - a standalone HTML file with the world baked in, for
  demonstration outside Jupyter.

Nothing is loaded from a CDN: the JavaScript is inlined, so the notebook works
in an offline workspace.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

STATIC = Path(__file__).resolve().parent / "static"
VIEWER_JS = STATIC / "viewer.js"

try:  # anywidget is optional at import time (the HTML export does not need it)
    import anywidget
    import traitlets
    _HAS_ANYWIDGET = True
except Exception:  # pragma: no cover - only when anywidget is missing
    _HAS_ANYWIDGET = False


def _viewer_source() -> str:
    return VIEWER_JS.read_text()


def _palette_list(palette: dict[int, tuple[int, int, int]]) -> list[list[int]]:
    out = [[0, 0, 0] for _ in range(256)]
    for idx, rgb in palette.items():
        out[int(idx)] = list(rgb)
    return out


# ---------------------------------------------------------------------------
# Streaming figure for the notebook
# ---------------------------------------------------------------------------

if _HAS_ANYWIDGET:

    _GLUE = r"""
    function makeBytes(value) {
      if (value instanceof Uint8Array) return value;
      if (value instanceof ArrayBuffer) return new Uint8Array(value);
      if (Array.isArray(value)) return new Uint8Array(value);
      // anywidget hands binary traits over as DataView; honour the window.
      if (value && value.buffer)
        return new Uint8Array(value.buffer, value.byteOffset || 0,
                              value.byteLength !== undefined ? value.byteLength
                                                             : value.buffer.byteLength);
      if (typeof value === 'string') {
        const bin = atob(value);
        const out = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
        return out;
      }
      return new Uint8Array(0);
    }

    function render({ model, el }) {
      const env = model.get('env') || {};
      const viewer = WFC.createViewer(el, {
        palette: model.get('palette'),
        height: model.get('height'),
        fogNear: env.fogNear,
        fogFar: env.fogFar,
        sky: env.sky,
        fogColor: env.fogColor,
        mistLevel: env.mistLevel,
        mistHeight: env.mistHeight,
        mistStrength: env.mistStrength,
        drawDistance: env.drawDistance,
      });
      model.set('canvas_id', model.get('canvas_id'));
      el.__wfcViewer = viewer;

      const apply = () => {
        const batch = model.get('chunks') || {};
        for (const key of Object.keys(batch)) {
          const c = key.split(',').map(Number);
          viewer.setChunk(c[0], c[1], c[2], makeBytes(batch[key]));
        }
        const gone = model.get('removed') || [];
        for (const key of gone) {
          const c = String(key).split(',').map(Number);
          viewer.removeChunk(c[0], c[1], c[2]);
        }
        if (gone.length) model.set('removed', []);
        if (batch && Object.keys(batch).length) model.set('chunks', {});
        // `[]` is truthy in JS: check the shape, not the truthiness.
        const pos = model.get('recenter');
        if (Array.isArray(pos) && pos.length === 3) viewer.setEye(pos);
        if (pos !== null && pos !== undefined) model.set('recenter', null);
        const st = model.get('status_text');
        if (st) viewer.setStatus(st);
      };
      apply();
      model.on('change:chunks', apply);
      model.on('change:removed', apply);
      model.on('change:recenter', apply);
      model.on('change:palette', () => viewer.setPalette(model.get('palette')));
      model.on('change:env', () => viewer.setEnvironment(model.get('env')));
      model.on('change:status_text', apply);

      // The camera tells the kernel which chunks to generate next.  Coalesce
      // the reports (they can arrive every frame) but never *drop* the last
      // one: the viewer only reports a chunk once, when the camera enters it.
      let pending = null;
      let timer = 0;
      const flush = () => {
        timer = 0;
        if (!pending) return;
        const cc = pending;
        pending = null;
        model.set('camera', cc);
        model.set('eye', viewer.eye());
        model.save_changes();
      };
      viewer.setCameraChunkListener((cc) => {
        pending = cc;
        if (!timer) timer = setTimeout(flush, 120);
      });
      // Flush acknowledgements from the initial apply() first, then announce
      // the fresh frontend view in a separate update so the kernel's chunk
      // resend cannot be overwritten by a stale `chunks: {}` in the same batch.
      if (model.save_changes) model.save_changes();
      model.set('view_ready', (Number(model.get('view_ready')) || 0) + 1);
      if (model.save_changes) model.save_changes();
      return () => { if (timer) clearTimeout(timer); viewer.dispose(); };
    }
    export default { render };
    """

    class WorldView(anywidget.AnyWidget):
        """Interactive streamed view of a :class:`wfc3d.world.World`.

        Chunk generation is driven by the camera: the browser reports the chunk
        it is in, the kernel generates the missing chunks around it on the GPC
        and pushes their voxel payloads back.
        """

        _esm = _viewer_source() + "\n" + _GLUE

        chunks = traitlets.Dict({}).tag(sync=True)
        removed = traitlets.List([]).tag(sync=True)
        camera = traitlets.List([0, 0, 0]).tag(sync=True)
        eye = traitlets.List([]).tag(sync=True)
        view_ready = traitlets.Int(0).tag(sync=True)
        radius = traitlets.Int(2).tag(sync=True)
        palette = traitlets.List([]).tag(sync=True)
        env = traitlets.Dict({}).tag(sync=True)
        # NB: `traitlets.List(None, allow_none=True)` defaults to `[]`, not to
        # `None`, and `[]` is truthy in JavaScript -- the frontend then called
        # setEye([]) and the HUD threw on the first frame.  Use Any + None.
        recenter = traitlets.Any(None, allow_none=True).tag(sync=True)
        status_text = traitlets.Unicode("").tag(sync=True)
        height = traitlets.Int(420).tag(sync=True)
        canvas_id = traitlets.Unicode("wfc-view").tag(sync=True)
        closing = traitlets.Bool(False).tag(sync=True)

        def __init__(self, world, *, radius: int = 2, height: int = 420, **kw):
            super().__init__(**kw)
            self.world = world
            self.radius = radius
            self.height = height
            self.palette = _palette_list(world.tileset.palette)
            env = getattr(world.tileset, "env", None) or {
                "sky": [0.16, 0.21, 0.29], "fogNear": 70.0, "fogFar": 240.0,
                "drawDistance": 7}
            self.env = {k: (list(v) if isinstance(v, (list, tuple)) else v)
                        for k, v in env.items()}
            self._sent: set[tuple[int, int, int]] = set()
            self._pending: dict[str, memoryview] = {}
            self.camera = [0, 0, 0]
            self.eye = [16.0, 20.0, 16.0]
            self._batch = 0
            self.observe(self._on_camera, names="camera")
            self.observe(self._on_view_ready, names="view_ready")
            self.observe(self._on_closing, names="closing")
            self.prefetch((0, 0, 0), radius)

        # -- helpers ---------------------------------------------------
        def _push(self, chunk) -> None:
            # Payloads are accumulated and sent as one Dict update: 27 separate
            # 4 KB sync messages per prefetch were pure overhead, and a single
            # message also gives the frontend one consistent snapshot.
            key = ",".join(str(c) for c in chunk.coords)
            self._pending[key] = memoryview(self.world.payload(chunk.coords))
            self._sent.add(chunk.coords)
            self._batch += 1

        def _flush(self) -> None:
            if self._pending:
                self.chunks = self._pending       # new dict -> traitlets notifies
                self._pending = {}

        def prefetch(self, center, radius: int | None = None) -> int:
            """Generate chunks around ``center`` (synchronously, on the GPC)."""
            radius = self.radius if radius is None else radius
            center = tuple(int(c) for c in center)
            todo = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        c = (center[0] + dx, center[1] + dy, center[2] + dz)
                        if c not in self._sent:
                            todo.append(c)
            todo.sort(key=lambda c: sum((c[i] - center[i]) ** 2 for i in range(3)))
            n = 0
            for c in todo:
                chunk = self.world.generate(c)
                self._push(chunk)
                n += 1
            self._flush()
            return n

        def _update_status(self) -> None:
            stats = self.world.stats
            self.status_text = (f"generated {stats['generated']}  reused {stats['reused']}  "
                                f"evicted {stats['evicted']}  lookups {stats['lookups']}")

        def _on_view_ready(self, change) -> None:
            """A fresh browser view mounted (page reload / re-displayed output).

            Drop what the old view was known to hold, resend the chunks around
            the last camera chunk and restore the camera position.  Chunks are
            served from the world's cache, so the GPC kernel is not reloaded.
            """
            self._sent = set()
            self._pending = {}
            # Clear first so the subsequent prefetch always produces a trait
            # change, even if the kernel still holds an identical chunk dict.
            self.chunks = {}
            self.removed = []
            center = tuple(int(v) for v in self.camera)
            eye = self.eye
            if (isinstance(eye, (list, tuple)) and len(eye) == 3
                    and all(isinstance(v, (int, float)) and np.isfinite(v) for v in eye)):
                target = [float(v) for v in eye]
            else:
                target = [(center[i] + 0.5) * 16.0 for i in range(3)]
            # Force a trait change even if the kernel still holds the same
            # recenter list from the previous view.
            self.recenter = None
            self.recenter = target
            self._update_status()
            try:
                self.prefetch(center)
            except Exception as exc:  # keep the widget usable on kernel errors
                self.status_text = f"generation error: {exc}"

        def reload(self) -> None:
            """Make the browser drop and re-request its chunks (no kernel restart)."""
            self.view_ready = int(self.view_ready) + 1

        def _on_camera(self, change) -> None:
            center = tuple(int(v) for v in change["new"])
            keep = set()
            for dx in range(-(self.radius + 2), self.radius + 3):
                for dy in range(-(self.radius + 2), self.radius + 3):
                    for dz in range(-(self.radius + 2), self.radius + 3):
                        keep.add((center[0] + dx, center[1] + dy, center[2] + dz))
            gone = [",".join(str(c) for c in k) for k in self._sent - keep]
            if gone:
                self.removed = gone
                self._sent -= {tuple(int(v) for v in k.split(",")) for k in gone}
            self._update_status()
            try:
                self.prefetch(center)
            except Exception as exc:  # keep the widget usable on kernel errors
                self.status_text = f"generation error: {exc}"

        def _on_closing(self, change) -> None:
            if change["new"]:
                try:
                    self.world.kernel.close()
                except Exception:
                    pass

        # -- api ------------------------------------------------------
        def center(self) -> None:
            self.recenter = [0.5 * 16, 20.0, 0.5 * 16]

        def stats(self) -> dict:
            return dict(self.world.stats)


# ---------------------------------------------------------------------------
# Standalone HTML export
# ---------------------------------------------------------------------------

_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
  html,body {{ margin:0; height:100%; background:#0a0d12; color:#dbe6f5;
               font:13px/1.5 system-ui, sans-serif }}
  #hdr {{ padding:10px 14px; border-bottom:1px solid #1b2330 }}
  #hdr b {{ color:#8fd3ff }}
  #view {{ position:absolute; top:52px; bottom:0; left:0; right:0 }}
</style></head>
<body>
<div id="hdr"><b>WFC voxels on the GPC</b> &mdash; {subtitle}</div>
<div id="view"></div>
<script>{viewer}</script>
<script>
const CHUNKS = {chunks};
const PALETTE = {palette};
const ENV = {env};
const viewer = WFC.createViewer(document.getElementById('view'),
  Object.assign({{ palette: PALETTE, height: 700 }}, ENV));
for (const key of Object.keys(CHUNKS)) {{
  const c = key.split(',').map(Number);
  const bin = atob(CHUNKS[key]);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  viewer.setChunk(c[0], c[1], c[2], arr);
}}
viewer.setEye([{eye}]);
</script>
</body></html>
"""


def chunk_payloads(world, coords) -> dict[str, str]:
    out = {}
    for c in coords:
        c = tuple(int(v) for v in c)
        out[",".join(map(str, c))] = base64.b64encode(world.payload(c)).decode("ascii")
    return out


def export_html(world, coords, path: str | Path, *, title: str = "WFC voxels",
                subtitle: str | None = None, eye=(8, 26, 8)) -> Path:
    """Write a self-contained HTML page with the given chunks baked in."""
    payloads = chunk_payloads(world, coords)
    subtitle = subtitle or (f"{len(payloads)} chunks &middot; "
                            f"{world.tileset.n} tiles &middot; generated on the GPC")
    env = getattr(world.tileset, "env", None) or {
        "sky": [0.16, 0.21, 0.29], "fogNear": 70.0, "fogFar": 240.0,
        "drawDistance": 9}
    html = _HTML.format(title=title, subtitle=subtitle, viewer=_viewer_source(),
                        chunks=json.dumps(payloads),
                        palette=json.dumps(_palette_list(world.tileset.palette)),
                        env=json.dumps(env),
                        eye=", ".join(f"{v:.1f}" for v in eye))
    path = Path(path)
    path.write_text(html)
    return path

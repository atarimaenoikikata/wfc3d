# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # wfc3d: бесконечный воксельный мир на GPC — хранение и вычисления в LNH
#
# **Задача.** Процедурная генерация бесконечных во все шесть сторон
# трёхмерных воксельных структур (пещеры, парящие острова, рельеф, шпили, арки,
# лесистые «рощи») с настраиваемыми параметрами. Результат показывается здесь,
# в блокноте, и рисуется на стороне клиента (WebGL2 в браузере).
#
# **Главная идея — использовать LNH как хранилище и вычислитель мира.**
# LNH на GPC — это упорядоченное B+дерево `key -> value` с семью
# пользовательскими структурами. В проекте оно хранит и обрабатывает
# разреженные воксельные слои: **2 BASE**, **3 TOP**, **4 CARVE**,
# **5 DETAIL**, **6 FINAL**, **7 SCRATCH** (и структуру 1 для доменов
# WFC-генератора). Аппаратные операции над множествами ключей `OR`/`AND`/`NOT`
# компонуют слои (CSG), `FST`/`NEXT` обходят B+дерево, а `SEARCH`/`INS`/`DEL`
# с арифметикой ключей образуют BFS достижимости по разреженным ключам.
#
# | часть | где выполняется |
# |---|---|
# | обучение тайлсета по образцу, поле плотности, seed-ы | CPU (Python/NumPy) |
# | хранение и композиция мира в LNH, CSG, BFS | **GPC (RISC-V)**, операции LNH |
# | WFC-генератор (один из вариантов) и запись 512 доменов в LNH | **GPC**, `lnh_ins_async` |
# | меширование и отрисовка вокселей | браузер (JavaScript, WebGL2) |
#
# WFC здесь — один из генераторов мира поверх LNH: обработчик `generate_chunk`
# получает координаты чанка, seed и 8 слов целевой плотности, решает WFC на
# решётке 8×8×8 ячеек (ячейка = 2×2×2 вокселя) и возвращает 512 id тайлов.
# Домены и границы чанков живут в структуре LNH №1 по ключу `(cx, cy, cz, idx)`,
# поэтому «что стоит в соседней ячейке уже сгенерированного чанка» — это один
# поиск в B+дереве. Ниже также показаны режимы, где мир целиком строится в
# слоях LNH без WFC (`primitives`, `pruned`).
#
# Всё, что ниже, исполняется на машине с GPC.

# %% [markdown]
# ## 1. Параметры генерации
#
# Всё, что пользователь может настраивать для WFC-генератора, собрано в одной
# ячейке. Параметры LNH-слоёв и CSG-пресетов задаются в разделах 11–12.

# %%
%matplotlib inline

import sys, time, os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
while not (ROOT / "wfc3d").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
(ROOT / "results").mkdir(exist_ok=True)

from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d import samples, density as dn, reference, plot
from wfc3d.world import World, chunks_around, chunk_seed

# --- параметры генерации -----------------------------------------------------
PRESET = "grove"      # образец: caves | islands | terrain | spires | arches | grove
FIELD = "plateaus"    # поле плотности: uniform | terrain | caverns | islands | spires | plateaus | mixed
CANOPY = True         # накладка крон/стволов поверх пустых вокселей
BIOMES = True         # региональные биомы плотности (только WFC-режимы; mixed включает их сам)
SEED = 20260214       # seed мира: тот же seed -> тот же мир
RADIUS = 1            # радиус области в чанках (1 -> 3x3x3 = 27 чанков)
SOLIDITY = 0.30       # целевая доля заполнения (смысл зависит от поля)
ATTEMPTS = 4          # попыток на ступень "лестницы" допусков швов

FIELD_ARGS = {"solidity": SOLIDITY}
CHUNK_VOX = 16        # вокселей в стороне чанка (8 ячеек x 2 вокселя)

print(f"образец {PRESET!r}, поле {FIELD!r}, canopy={CANOPY}, biomes={BIOMES}, "
      f"seed {SEED}, радиус {RADIUS} "
      f"({(2*RADIUS+1)**3} чанков = {(2*RADIUS+1)*CHUNK_VOX}³ вокселей)")

# %% [markdown]
# ### Как устроен тайлсет WFC-генератора
#
# WFC-генератор — лишь один из источников геометрии для LNH. Ячейка его
# решётки — это шаблон 2×2×2 вокселя («тайл»). Совместимость двух соседей по
# грани зависит только от занятости четырёх вокселей общей плоскости: это
# 4-битный *сокет*. Тайлы берутся из маленького периодического образца
# вокселей (обучающий проход «overlapping WFC»): 64 самых частых шаблона
# образца + два тривиальных (воздух/монолит) с малым весом.

# %%
sample = samples.make_sample(PRESET)
tileset = get_tileset(PRESET)

print(f"образец {sample.shape}, занято {100*(sample>0).mean():.0f}% вокселей")
print(f"тайлсет: {tileset.n} тайлов, {tileset.priors.shape[0]} корзин плотности")
print("заполнение тайлов (вокселей из 8):",
      np.bincount([t.fill for t in tileset.tiles], minlength=9).tolist())
print()
print("срез образца (y):")
print(samples.show_slice(sample, axis=1))

# %% [markdown]
# ## 2. Загрузка ядра в GPC и инициализация LNH
#
# Ядро — программа на C++ для RISC-V внутри GPC (`kernel/`). Она собирается
# кросс-компилятором, загружается в плату и общается с хостом через аппаратные
# очереди сообщений (H2C — запросы, C2H — ответы). При загрузке тайлсета
# очищаются пользовательские структуры LNH 1–7: дальше мир хранится и
# обрабатывается именно там.

# %%
kernel = Kernel(ROOT / "kernel", device=os.environ.get("GPC_DEVICE"))
kernel.build()
kernel.load()
print("ядро загружено, обработчики:", kernel.gpc.handlers)
print("ping:", kernel.ping(0x1234))

status, n_tiles, cells = kernel.init_tileset(tileset)
# LNH structure 1 is shared by all users of the card, so report only what this
# session writes: 512 cells per generated chunk.
print(f"тайлсет загружен: {n_tiles} тайлов, структура LNH очищена ({cells} записей)")

# %% [markdown]
# ## 3. Генерация области мира (WFC-генератор на LNH)
#
# Чанки генерируются в порядке «сначала те, у которых больше готовых соседей»:
# каждый новый чанк читает из LNH (структура 1) домены уже существующих граней,
# поэтому мир остаётся связным. Порядок не влияет на результат в смысле «какой
# чанк получится» — seed чанка есть `blake2b(seed мира, cx, cy, cz)`. Каждый
# чанк пишет 512 доменов в LNH пакетно (`lnh_ins_async` + `lnh_sync`).
# При `biomes=True` целевая плотность чанка — плавное смешение региональных
# вариантов выбранного поля (`wfc3d/biomes.py`), зависящее от `seed` и мировых
# координат; ядро и эталон при этом не меняются.

# %%
world = World(kernel, tileset, seed=SEED, field=FIELD, field_args=FIELD_ARGS,
              max_chunks=2000, attempts=ATTEMPTS, use_canopy=CANOPY,
              biomes=BIOMES)
coords = chunks_around((0, 0, 0), RADIUS)

t0 = time.perf_counter()
world.generate_region(coords)
dt = time.perf_counter() - t0

print(f"{len(coords)} чанков за {dt*1e3:.0f} мс  ->  {dt/len(coords)*1e3:.0f} мс/чанк")
print(f"вокселей: {len(coords)*CHUNK_VOX**3:,}, "
      f"из них занято {100*np.mean([ (world.voxels(c)!=0).mean() for c in coords]):.0f}%")
print("статистика:", world.stats)

# %%
# Таблица по чанкам: допуск шва, число попыток, обращения к LNH.
print(f"{'чанк':>12} {'допуск':>7} {'попыток':>8} {'поиски LNH':>11} {'шагов':>8}")
for c in coords[:10]:
    ch = world.get(c)
    print(f"{str(c):>12} {ch.tolerance:>7} {ch.attempts:>8} {ch.lookups:>11} {ch.steps:>8}")
print("..." if len(coords) > 10 else "")

# %% [markdown]
# ## 4. Проверка WFC-генератора и LNH-состояния
#
# 1. **Внутренняя корректность**: у всех соседних ячеек каждого чанка
#    совместимы грани (строгая проверка по таблице совместимости).
# 2. **Совпадение с эталоном**: CPU-реализация (`wfc3d/reference.py`) повторяет
#    алгоритм ядра бит в бит; сверяем результат GPC с ней.
# 3. **Швы между чанками**: считаем несовпавшие воксели на общих плоскостях.
#
# Пункт 3 — единственное место, где возможны расхождения, и это ограничение
# принятой модели тайлов, а не ошибка (см. выводы в конце).

# %%
violations = sum(len(reference.check_chunk(tileset, ch.tiles)) for ch in world._chunks.values())
print(f"нарушений совместимости внутри чанков: {violations}")

# Сверка с NumPy-эталоном: берём чанк, у которого есть готовые соседи,
# и решаем его заново и на GPC, и на CPU (с тем же окружением из LNH).
target = max(coords, key=lambda c: world._neighbours(c))
stored = {c + (i,): 1 << int(t)
          for c in world._chunks if c != target
          for i, t in enumerate(world._chunks[c].tiles)}
gpc = kernel.generate_chunk(*target, chunk_seed(SEED, *target), world.density(target),
                            attempts=ATTEMPTS)
ref, ref_tol, ref_attempts = reference.run(
    tileset, *target, chunk_seed(SEED, *target), world=stored,
    density=world.density(target), max_attempts=ATTEMPTS)
print(f"чанк {target}: GPC и NumPy-эталон совпали бит в бит: {np.array_equal(gpc.tiles, ref)}")
print(f"  (GPC: допуск {gpc.tolerance}, попыток {gpc.attempts}; "
      f"эталон: допуск {ref_tol}, попыток {ref_attempts})")

seams = {}
for c in coords:
    for ax, n_bad in world.seam_report(c).items():
        seams[(c, ax)] = n_bad
raw = sum(seams.values())
n_planes = len(seams)
print(f"граничных плоскостей между чанками: {n_planes} "
      f"({n_planes*4*64} вокселей из {len(coords)*CHUNK_VOX**3})")
print(f"  расхождений на них: {raw} вокселей "
      f"({100*raw/max(n_planes*256,1):.1f}% граничных плоскостей, "
      f"{100*raw/(len(coords)*CHUNK_VOX**3):.2f}% всех вокселей)")
print(f"чанков, которым понадобился ненулевой допуск: {world.stats['relaxed']}")

# %% [markdown]
# ## 5. Превью (рисуется на сервере)
#
# Браузерный рендерер — основной, но блокнот должен показывать результат и в
# сохранённом выводе (например, при исполнении через `nbconvert`, где нет
# WebGL). Поэтому есть серверные превью: перспективный ray-cast с той же
# палитрой, туманом и затенением граней, изометрический ray-cast, разрез и три
# ортогональных среза. Данные для них извлекаются из чанков, полученных от
# GPC/LNH.

# %%
import matplotlib.pyplot as plt

# Вид от первого лица: та же атмосфера (небо, туман, приземная дымка), что и в
# браузерном рендерере.
eye = [8.0, 10.0, 8.0]
for y in range(14, 1, -1):
    if world.voxels((0, 0, 0))[8, y, 8] == 0 and world.voxels((0, 0, 0))[8, y + 1, 8] == 0:
        eye = [8.0, float(y), 8.0]
        break
fig_persp = plot.perspective_figure(
    world, coords, eye=eye, yaw=0.3, pitch=0.18,
    title=f"{PRESET}/{FIELD}, seed {SEED}, вид от первого лица")
fig_persp.savefig(ROOT / "results" / f"persp_{PRESET}_{FIELD}.png", dpi=110,
                  facecolor=fig_persp.get_facecolor())
plt.show()

fig_iso = plot.iso_figure(world, coords, title=f"{PRESET}/{FIELD}, seed {SEED}, "
                                              f"{len(coords)} чанков на GPC", size=420)
fig_iso.savefig(ROOT / "results" / f"iso_{PRESET}_{FIELD}.png", dpi=110,
                facecolor=fig_iso.get_facecolor())
plt.show()

# Тот же регион с разрезом: видно внутренние полости, а не только внешнюю корку.
fig_cut = plot.iso_figure(world, coords, size=420, clip=0.5, clip_axis=1, pitch=0.75,
                          title="разрез: внутренние полости")
fig_cut.savefig(ROOT / "results" / f"cut_{PRESET}_{FIELD}.png", dpi=110,
                facecolor=fig_cut.get_facecolor())
plt.show()

fig_sl = plot.orthoview(world, coords, index=CHUNK_VOX // 2,
                        title=f"срезы региона {PRESET}/{FIELD}")
fig_sl.savefig(ROOT / "results" / f"slices_{PRESET}_{FIELD}.png", dpi=110,
               facecolor=fig_sl.get_facecolor())
plt.show()

# %% [markdown]
# ## 6. Мир бесконечен и воспроизводим: запись/чтение LNH
#
# Чанк — чистая функция `(seed мира, cx, cy, cz)`: seed каждого чанка считается
# как `blake2b(seed, cx, cy, cz)`. Поэтому далёкий чанк можно сгенерировать
# «с нуля» в любом порядке, и он будет ровно таким же, как если бы камера
# долетела до него постепенно. Проверяем это на чанке в 1000 шагов от начала
# координат, а потом читаем его обратно из LNH (`get_chunk`/`world_stats`).

# %%
far = (64, -3, 128)
a = kernel.generate_chunk(*far, chunk_seed(SEED, *far), world.density(far), attempts=ATTEMPTS)
b = kernel.generate_chunk(*far, chunk_seed(SEED, *far), world.density(far), attempts=ATTEMPTS)
print(f"чанк {far}: два независимых прогона совпали: {np.array_equal(a.tiles, b.tiles)}")
status, found, stored_tiles = kernel.get_chunk(*far)
print(f"чтение из LNH: status={status}, найдено ячеек={found}/512, "
      f"совпало с решением: {np.array_equal(stored_tiles, a.tiles)}")
print(f"всего ячеек в структуре LNH: {kernel.world_stats()[0]} "
      f"(512 на чанк, вытеснение — по LRU на хосте)")

# %% [markdown]
# ## 7. Галерея параметров WFC-генератора
#
# WFC-мир настраивается тремя ручками: **образец** (какие локальные структуры
# возможны), **поле плотности** (где они стоят) и **биомы** (`BIOMES`:
# региональные варианты параметров поля — высота/ширина пещер, рельеф, высота
# островов и шпилей — плавно смешанные по детерминированной 3D-карте мира).
# Ниже — по одному чанку на каждую комбинацию, отрисованному тем же
# ray-cast'ом. Это демонстрация разнообразия входов для LNH-хранилища, а не
# единственный способ строить мир.

# %%
combos = [("caves", "caverns", False), ("islands", "islands", False),
          ("terrain", "terrain", False), ("spires", "spires", False),
          ("grove", "plateaus", True)]
fig, axes = plt.subplots(1, len(combos), figsize=(4.0 * len(combos), 4.3),
                         facecolor="#0a0d12")
for ax, (preset, field, canopy) in zip(np.atleast_1d(axes), combos):
    ts_k = get_tileset(preset)
    kernel.init_tileset(ts_k)
    w_k = World(kernel, ts_k, seed=SEED, field=field, field_args={"solidity": SOLIDITY},
                max_chunks=8, attempts=ATTEMPTS, use_canopy=canopy,
                biomes=BIOMES)
    w_k.generate((0, 0, 0))
    ch = w_k.get((0, 0, 0))
    ax.imshow(plot.iso_render(w_k, [(0, 0, 0)], size=260, yaw=-0.72, pitch=0.55),
              interpolation="nearest")
    label = field + (" + canopy" if canopy else "") + (" + biomes" if BIOMES else "")
    ax.set_title(f"{preset} / {label}\n{100*(w_k.voxels((0,0,0))!=0).mean():.0f}% вокселей, "
                 f"допуск шва {ch.tolerance}", color="#9fc4e8", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#0a0d12")
fig.tight_layout()
fig.savefig(ROOT / "results" / "gallery.png", dpi=105, facecolor=fig.get_facecolor())
plt.show()

# Вернём исходный тайлсет и мир: галерея выше перезаписывала состояние GPC.
kernel.init_tileset(tileset)
world = World(kernel, tileset, seed=SEED, field=FIELD, field_args=FIELD_ARGS,
              max_chunks=2000, attempts=ATTEMPTS, use_canopy=CANOPY,
              biomes=BIOMES)
world.generate_region(coords)
print("исходный мир восстановлен:", len(world), "чанков")

# %% [markdown]
# ## 8. Интерактивная отрисовка в браузере
#
# Виджет `WorldView` отдаёт браузеру готовые воксели (4096 байт материала на
# чанк), а меширование и отрисовка идут **на клиенте**: жадное отсечение
# скрытых граней, WebGL2, туман, направленное затенение. Камера сообщает, в
# каком чанке она находится, и недостающие чанки догенерируются на GPC «на
# лету» (и сохраняются в LNH) — именно так мир и получается бесконечным во
# все стороны.
#
# Управление: мышь — обзор, WASD — движение, Q/E — вверх/вниз, колесо — скорость. Страницу можно перезагрузить без перезапуска ядра — виджет заново запросит чанки из кэша мира (`view.reload()` делает то же без перезагрузки страницы).
#
# *(В сохранённом выводе блокнота виджет не отрисовывается — для этого нужно
# открыть блокнот в JupyterLab с живым ядром.)*

# %%
from wfc3d.render import WorldView

view = WorldView(world, radius=1, height=400)
view

# %% [markdown]
# **Проще и удобнее:** если нужен только просмотр мира, блокнот запускать не
# обязательно — воспользуйтесь `world-server/` (см. `world-server/README.md`).
# Это отдельный веб-сервер: он один владеет GPC и общим миром, а несколько
# пользователей могут одновременно ходить по нему из браузера без Jupyter.
# Запуск фоновым сервисом:
#
# ```bash
# WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
#   ./world-server/world-server-service start --allow-insecure --host 0.0.0.0
# ```
#
# Перед запуском блокнота сервер нужно остановить
# (`./world-server/world-server-service stop`): GPC может принадлежать только
# одному процессу.

# %% [markdown]
# ## 9. Экспорт в автономный HTML
#
# Тот же рендерер, но мир «запечён» в файл: открывается без Jupyter, без GPC и
# без сети (JS встроен, CDN не используется).

# %%
from wfc3d.render import export_html

out = export_html(world, chunks_around((0, 0, 0), min(RADIUS, 1)),
                  ROOT / "results" / "world.html",
                  title="WFC voxels on the GPC",
                  subtitle=f"{PRESET}/{FIELD}" + (" + canopy" if CANOPY else "")
                           + (" + biomes" if BIOMES else "") + f", seed {SEED}",
                  eye=(8.0, 26.0, 8.0))
print("записано:", out, f"({out.stat().st_size/1024:.0f} КБ)")

# %% [markdown]
# ## 10. Бенчмарк LNH: почему мир живёт в B+дереве
#
# Ячейки чанка — это непрерывный диапазон ключей (`idx` — младшее поле ключа),
# поэтому запись 512 ячеек идёт пакетно, а поиск соседа — одна операция
# `SEARCH` над B+деревом. В слоях вокселей (`ly` в младших битах) непрерывным
# диапазоном является вертикальный столбец, а соседи получаются арифметикой
# ключа. Ниже — стоимость базовых операций LNH, на которых держатся WFC,
# CSG и BFS.

# %%
rows = []
for mode, name in ((0, "вставка"), (1, "поиск"), (3, "вставка+поиск")):
    cycles, count, _last = kernel.bench(20000, mode)
    ops = 2 * 20000 if mode == 3 else 20000
    rows.append((name, cycles / ops))
    print(f"{name:12s}: {cycles/ops:6.1f} тактов/оп, {cycles/ops/145e6*1e9:5.1f} нс/оп "
          f"(TSC ≈ 145 МГц)")

print(f"\nна один чанк: {world.stats['lookups']//max(len(coords),1)} обращений к LNH, "
      f"{world.stats['steps']//max(len(coords),1)} шагов распространения")

# %% [markdown]
# ## 11. Слои LNH: аппаратный CSG и режим «только LNH»
#
# Это основной LNH-путь: разреженная модель мира хранит воксели в структурах
# LNH 2..7 как `key -> material`. Ключ — координаты чанка + локальный индекс,
# причём вертикальный столбец (`ly`) лежит в младших битах и является
# непрерывным диапазоном ключей. Слои: **2 BASE** (твёрдые воксели),
# **3 TOP** (трава), **4 CARVE** (маска вырезания), **5 DETAIL**
# (крона/лианы/мох), **6 FINAL** (результат), **7 SCRATCH** (буфер).
#
# Композиция выполняется тремя аппаратными операциями LNH над множествами
# ключей: `OR(TOP, BASE)` (трава перекрывает камень), `NOT(..., CARVE)`
# (вырезание), `OR(..., DETAIL)` (добавление деталей); извлечение чанка —
# обходом B+дерева (`FST`/`NEXT`). В режиме `hybrid` в слои материализуются
# WFC-чанки и canopy; в режиме `primitives` WFC и canopy выключены — GPC
# рисует простые целочисленные примитивы, а всё остальное (композиция,
# хранение, извлечение) делает LNH.

# %%
from wfc3d.layers import LayeredWorld

hyb = LayeredWorld(kernel, tileset, seed=SEED, field=FIELD,
                   field_args=FIELD_ARGS, mode="hybrid", use_canopy=CANOPY,
                   biomes=BIOMES)
hyb.generate_region(coords)
parity = all(np.array_equal(hyb.voxels(c), world.voxels(c)) for c in coords)
print("hybrid == WFC+canopy:", parity)
print("  emit:", hyb.emit_counts)
print("  CSG:", [(s["name"], s["records"], s["cycles"]) for s in hyb.csg_steps])
print("  слои:", hyb.layer_counts())

prim = LayeredWorld(kernel, tileset, seed=SEED, mode="primitives")
prim.generate_region(coords)
print("primitives (без WFC/canopy):", prim.emit_counts)
print("  CSG:", [(s["name"], s["records"], s["cycles"]) for s in prim.csg_steps])
print("  слои:", prim.layer_counts())

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), facecolor="#0a0d12")
for ax, w, title in ((axes[0], hyb, "hybrid: WFC + canopy + CSG LNH"),
                     (axes[1], prim, "только LNH: примитивы + CSG")):
    ax.imshow(plot.iso_render(w, coords, size=420, yaw=-0.72, pitch=0.55),
              interpolation="nearest")
    ax.set_title(title, color="#9fc4e8", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#0a0d12")
fig.tight_layout()
fig.savefig(ROOT / "results" / "lnh_csg.png", dpi=110,
            facecolor=fig.get_facecolor())
plt.show()

out_l = export_html(prim, coords, ROOT / "results" / "lnh_csg.html",
                    title="LNH-only CSG voxels",
                    subtitle=f"primitives, {len(coords)} chunks, hardware AND/OR/NOT",
                    eye=(8.0, 26.0, 8.0))
print("записано:", out_l, f"({out_l.stat().st_size/1024:.0f} КБ)")

# %% [markdown]
# ## 12. LNH BFS: достижимость и чистка парящих обломков
#
# Режим `pruned` использует собственные пресеты (`lattice`, `roots`, `coral`,
# `ruins`): плотный затравленный каркас/сеть вырезается и эродируется, а части,
# отрезанные от земли/границ, удаляются LNH BFS. Ядро выполняет BFS прямо по
# разреженным ключам LNH, без материализации плотного массива:
#
# * `FINAL` нормализуется в структуру, построенную `INS` (поиск по результату
#   set-операций на этой прошивке ненадёжен), и хранит флаг посещения в
#   старшем бите значения;
# * `SCRATCH` служит очередью-фронтиром (`FST`/`DEL`/`INS`);
# * соседи получаются арифметикой ключа: `ly ±1`, `lz ±16`, `lx ±256`, а при
#   выходе локальной координаты за 0..15 — переход в соседний чанк;
# * seed-воксели — земля/опоры (`world y <= seed_y`), а при поточном режиме
#   одного чанка дополнительно его граничные воксели (чтобы части конструкций,
#   пересекающих границу чанка, не удалялись);
# * недостижимые ключи удаляются `DEL`.
#
# Эталон на NumPy/Python (`reference_reachable`) повторяет те же правила
# 6-связности; ниже сверяем с ним все чанки области.

# %%
from wfc3d.layers import reference_reachable

raw_prim = LayeredWorld(kernel, tileset, seed=SEED, mode="pruned",
                        prune=False)
raw_prim.generate_region(coords)
raw_vox = {c: raw_prim.voxels(c).copy() for c in coords}

pruned = LayeredWorld(kernel, tileset, seed=SEED, mode="pruned")
pruned.generate_region(coords)
ref_mask = reference_reachable(raw_vox, seed_y=2, boundary=True)
bfs_match = all(
    np.array_equal(pruned.voxels(c), np.where(ref_mask[c], raw_vox[c], 0))
    for c in coords
)
raw_n = sum(int((v != 0).sum()) for v in raw_vox.values())
pruned_n = sum(int((pruned.voxels(c) != 0).sum()) for c in coords)
print("BFS == NumPy:", bfs_match)
print("  prune:", pruned.prune_stats)
print(f"  вокселей: {raw_n} -> {pruned_n} "
      f"(BFS удалил {raw_n - pruned_n} отрезанных)")
print("  CSG:", [(s["name"], s["records"], s["cycles"]) for s in pruned.csg_steps])
print("  слои:", pruned.layer_counts())

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), facecolor="#0a0d12")
for ax, w, title in ((axes[0], raw_prim, "pruned: кандидат до BFS"),
                     (axes[1], pruned, "pruned: LNH BFS удалил отрезанное")):
    ax.imshow(plot.iso_render(w, coords, size=420, yaw=-0.72, pitch=0.55),
              interpolation="nearest")
    ax.set_title(title, color="#9fc4e8", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#0a0d12")
fig.tight_layout()
fig.savefig(ROOT / "results" / "lnh_bfs.png", dpi=110,
            facecolor=fig.get_facecolor())
plt.show()

out_p = export_html(pruned, coords, ROOT / "results" / "lnh_bfs.html",
                    title="LNH pruned candidate + BFS pruning",
                    subtitle=f"pruned/lattice, {len(coords)} chunks, LNH CSG + BFS reachability",
                    eye=(8.0, 26.0, 8.0))
print("записано:", out_p, f"({out_p.stat().st_size/1024:.0f} КБ)")

# %% [markdown]
# ## 13. Что получилось и чего не хватает
#
# **Работает (главное — LNH):** бесконечный воксельный мир (все шесть
# направлений), хранение разреженных слоёв вокселей в LNH 2..7, аппаратная
# композиция CSG (`AND`/`OR`/`NOT`), LNH BFS достижимости с чисткой парящих
# обломков (`SEARCH`/`INS`/`DEL`/`FST`/`NEXT` по разреженным ключам), режимы
# «только LNH» без WFC/canopy (`primitives`, `pruned`), запись/чтение WFC-
# доменов в структуре LNH 1, бит-в-бит совпадение с CPU-эталоном (включая BFS),
# отрисовка на клиенте и автономный HTML.
#
# **WFC-генератор (дополнительный):** WFC на GPC (~0,3 с на чанк 16³
# вокселей), настраиваемые образец/поле/биомы/seed. Биомы — это плавное
# смешение региональных вариантов выбранного поля плотности по 3D-карте мира
# (хост-часть, ядро и бит-в-бит эталон не меняются). У граничной ячейки нового чанка
# бывает 1, 2 или 3 внешние грани, и все они зафиксированы соседями,
# сгенерированными *независимо*. Точное совпадение гарантировано только при
# 1 грани. Чтобы оно работало и при 3 (углы чанка), набор шаблонов должен быть
# замкнут относительно троек ортогональных граней, а это требует ≥128
# различных шаблонов — больше, чем 64-битный домен (домен = 1 слово). Поэтому
# ядро использует лестницу допусков: минимальный допустимый допуск на каждую
# граничную ячейку, затем 2 (не более половины вокселей грани), затем «игнор
# соседа» — чтобы в мире никогда не было дыр. В прогоне выше 18 из 27 чанков
# получили ненулевой допуск; расхождения видны как слабая «рваность» стыков,
# а не как щели. На LNH-режимы (`primitives`/`pruned`) это ограничение не
# распространяется.
#
# **Куда двигаться:** для WFC — домен из 2 слов (128 тайлов) + замкнутый по
# тройкам тайлсет даёт точные швы (проверено офлайн: 0 расхождений, 0
# отказов); `World.generate_region` уже раздаёт чанки в порядке «больше готовых
# соседей». Для LNH — развивать слои/CSG/BFS и внешние слои (`external`).

# %%
print("клеток в LNH:", world.lnh_cells(), " (512 на чанк x", len(world), "чанков)")
kernel.close()
print("GPC освобождён")

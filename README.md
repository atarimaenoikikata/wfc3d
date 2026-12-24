# Бесконечный воксельный мир: Wave Function Collapse на GPC

Процедурная генерация 3D воксельных структур (пещеры, парящие острова, рельеф,
шпили, арки, лесистые «рощи») методом **Wave Function Collapse**, бесконечных во все шесть
направлений. Тяжёлая часть — решение системы ограничений и запись состояния
мира — выполняется на плате **GPC** (TeraCloud / «Леонард Эйлер»), а отрисовка
идёт на клиенте в браузере (WebGL2) прямо из блокнота Jupyter.

```
proj/
  kernel/                     программное ядро для GPC (RISC-V, C++)
    sw-kernel/src/sw_kernel_main.cpp   обработчики (протокол обмена)
    sw-kernel/src/wfc.hxx              решатель WFC (домены, MRV, швы)
    sw-kernel-lib/                     библиотека LNH/MQ (из примеров TeraCloud)
    include/gpc_handlers.h             id обработчиков = номера строк
  wfc3d/                      python-пакет
    gpc.py                    загрузка ядра, обмен по очередям сообщений
    tileset.py                тайлы 2x2x2, сокеты, совместимость, приоры
    samples.py                периодические образцы -> тайлсеты
    density.py                поля целевой плотности (форма мира)
    reference.py              бит-в-бит NumPy-эталон ядра + валидаторы
    world.py                  хранилище чанков, seed-ы, воксели
    layers.py                 разреженные слои LNH, аппаратный CSG, режимы
    render.py                 anywidget-виджет + экспорт в автономный HTML
    plot.py                   серверные превью (ray-cast, срезы)
    static/viewer.js          WebGL2-рендерер вокселей (мешер + камера)
  notebook/wfc3d.py           источник блокнота (jupytext percent)
  notebook/wfc3d.ipynb        исполненный блокнот с выводами и картинками
  scripts/deploy.sh           выкладка на машину с GPC (tar по ssh)
  scripts/check_kernel.py     сквозная проверка: GPC против NumPy-эталона
  scripts/bench_lnh.py        микро-бенчмарк LNH
  results/                    превью и автономный HTML (создаётся при запуске)
```

## Постановка задачи

* Мир — решётка **ячеек**, ячейка = шаблон 2×2×2 вокселя («тайл»).
* Чанк = 8×8×8 ячеек = 16×16×16 вокселей.
* WFC: каждая ячейка имеет домен (какие тайлы ещё возможны), ограничение —
  совместимость граней: 4-битный «сокет» занятости общей плоскости должен
  совпадать у двух соседей.
* Домены сжимаются распространением ограничений, затем выбирается ячейка с
  минимальным доменом (MRV) и «сворачивается» в один тайл по весам,
  зависящим от целевой плотности.

## Что делает GPC

Обработчик `generate_chunk`:

1. читает из очереди H2C координаты чанка, seed и 32 слова целевой плотности;
2. читает из LNH (структура 1) домены уже сгенерированных соседних ячеек и
   строит начальные домены граничных ячеек;
3. распространяет ограничения (level-synchronous, битовая карта «грязных»
   ячеек на 512 бит);
4. сворачивает ячейки MRV до полного решения;
5. пишет 512 доменов (свёрнутых тайлов) в LNH пакетно (`lnh_ins_async` +
   `lnh_sync`) и отдаёт 512 id тайлов в очередь C2H.

Ключ LNH — `cx<<44 | cy<<28 | cz<<12 | idx` (96 значащих бит), значение —
64-битный домен. `idx` — младшее поле, поэтому ячейки одного чанка лежат
непрерывным диапазоном ключей.

Почему это уместно для GPC: задача — по сути обход графа ограничений с массовыми
операциями поиска по ключу; LNH даёт ~90 тактов на поиск и ~300 на вставку,
а вся арифметика целочисленная (FPU у ядра нет — таблица весов считается на
хосте).

## Слои LNH и аппаратный CSG

Помимо WFC-доменов (структура LNH 1) мир можно хранить разреженно в слоях
`key -> material` (структуры 2..7): `BASE`, `TOP`, `CARVE`, `DETAIL`,
`FINAL`, `SCRATCH`. Ключ — чанк + локальный индекс `16³` с вертикальным
столбцом в младших битах; значение — материал. Композиция слоёв выполняется
аппаратными операциями над множествами ключей `AND`/`OR`/`NOT`; извлечение
чанка — обходом B+дерева. Режимы:

* `hybrid` — WFC + canopy материализуются в слои (результат совпадает с
  обычным миром бит в бит);
* `primitives` — WFC и canopy выключены, GPC рисует простые целочисленные
  примитивы (CSG-пресет `garden`: земля, связанные корнями шары, мох, туннели
  и парящие обломки; есть также `spires`, `caverns`, `crystals`), а всё
  остальное делает LNH (демонстрация «только LNH»);
* `pruned` — то же, что `primitives`, плюс LNH BFS достижимости: обход
  разреженных ключей `FINAL` от земли/опор (и, при поточном режиме, от границ
  чанка) с очередью-фронтиром в `SCRATCH`; недостижимые парящие обломки
  удаляются. Соседи считаются арифметикой ключа (`ly ±1`, `lz ±16`, `lx ±256`
  и переходы через границы чанков); используются `SEARCH`, `INS`, `DEL`,
  `FST`, `NEXT`. Есть NumPy-эталон `reference_reachable`;
* `external` — слои загружает хост (`layer_load`), ядро только хранит,
  компонует, при необходимости чистит BFS и извлекает.

Проверка: `python3 scripts/check_layers.py grove 20260214` (включая
бит-в-бит сверку BFS с NumPy на одном чанке, через границу чанков и с
граничными seed-вокселями), бенчмарк:
`python3 scripts/bench_layers.py primitives 1` (или `pruned 1`).

## Запуск

Нужна машина с GPC (TeraCloud) и свободное устройство (`graphdb-service stop`
делает это автоматически при загрузке ядра).

```bash
cd proj
./scripts/deploy.sh                       # скопировать проект на машину с GPC
ssh ... 'cd ~/wfc3d && make -C kernel'    # собрать ядро (riscv64-unknown-elf-g++)
ssh ... 'cd ~/wfc3d && python3 scripts/check_kernel.py caves uniform 1 7'
ssh ... 'cd ~/wfc3d && jupytext --to ipynb notebook/wfc3d.py -o notebook/wfc3d.ipynb'
ssh ... 'cd ~/wfc3d && jupyter nbconvert --to notebook --execute --inplace notebook/wfc3d.ipynb'
```

Блокнот также можно просто открыть в JupyterLab и выполнить сверху вниз: он сам
соберёт ядро, загрузит его, сгенерирует мир, покажет превью, интерактивный
виджет и запишет `results/world.html`.

### Автономный веб-сервер для нескольких пользователей

Каталог `world-server/` — отдельный клиент-серверный вариант без блокнота:
один процесс владеет GPC и общим миром, пользователи входят по общему паролю
(первым сообщением WebSocket) и исследуют разные части мира; чанки хранятся в
SQLite, есть индикатор текущего чанка на GPC и панель статистики. Подробности,
настройки TLS/reverse proxy и протокол — в `world-server/README.md`.

```bash
# локально / в доверенной LAN, без TLS
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure
# за TLS-прокси
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --trusted-proxy
# эфемерный режим: чанки только в RAM, без SQLite и файлов на диске
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --ephemeral
# режим «только LNH» (без WFC и canopy): примитивы + аппаратный CSG
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --preset grove --field canopy \
  --mode primitives
# то же + LNH BFS-чистка парящих обломков
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --preset grove --field canopy \
  --mode pruned
```

В браузере режим выбирается флагом `--mode` (`wfc`, `hybrid`, `primitives`,
`pruned`) или переключателем **Mode** в админ-панели (смена режима сбрасывает
мир). `hybrid` собирает WFC + canopy слоями LNH и аппаратным CSG,
`primitives` — абляция без WFC/canopy, где всё делает LNH, `pruned` добавляет
к ней LNH BFS и удаляет парящие обломки. Для `primitives`/`pruned` есть
отдельный **CSG preset** (`--csg-preset garden|spires|caverns|crystals`),
независимый от WFC-пресета; в панели статистики видны режим, число записей
слоёв, такты CSG и BFS, число удалённых вокселей.

## Использование как библиотеки

```python
from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d.world import World, chunks_around

k = Kernel("kernel"); k.build(); k.load()
ts = get_tileset("caves")            # caves | islands | terrain | spires | arches | grove
k.init_tileset(ts)
world = World(k, ts, seed=42, field="caverns", field_args={"solidity": 0.3})
world.generate_region(chunks_around((0, 0, 0), 1))
open("world.html", "w").write("")     # см. wfc3d.render.export_html
k.close()
```

Параметры: `seed` (детерминизм), `field` (`uniform`, `terrain`, `caverns`,
`islands`, `spires`, `canopy`) и его аргументы, `max_chunks` (LRU-вытеснение
чанков из LNH), `attempts` (попыток на ступень лестницы допусков). Пресет
`grove` + поле `canopy` дают заросшую лесистую местность: травяные террасы под
тёмными ветвями/стволами, холодная сине-зелёная палитра и плотный туман.

## Результаты измерений (одна плата GPC)

| что | значение |
|---|---|
| чанк 16³ вокселей (с швами и повторами) | ~0,25–0,30 с |
| обращений к LNH на чанк | ~1,1 тыс. |
| шагов распространения на чанк | ~24 тыс. |
| LNH: вставка / поиск | ~300 / ~93 такта |
| тактовая частота ядра (по TSC) | ~145 МГц |
| RAM ядра | ~26 КБ из 64 КБ |

## Проверки

Полный набор (браузера в рабочем окружении нет, поэтому всё headless; node и
anywidget нужны на машине с GPC):

```bash
ssh ... 'cd ~/wfc3d && node scripts/check_viewer.js'      # viewer.js на заглушках DOM/WebGL2
ssh ... 'cd ~/wfc3d && node scripts/check_widget.js'      # настоящий _GLUE + фейковая модель
ssh ... 'cd ~/wfc3d && python3 scripts/dump_widget_state.py > /tmp/w.json &&
          node scripts/check_wire.js /tmp/w.json'         # формат anywidget (DataView)
ssh ... 'cd ~/wfc3d && node scripts/check_export.js results/world.html'
ssh ... 'cd ~/wfc3d && python3 scripts/check_widget_stream.py'  # потоковая догрузка, GPC
```

`scripts/check_kernel.py` (и раздел 4 блокнота):

* нарушений совместимости граней внутри чанков — 0;
* результат GPC **бит в бит** совпадает с NumPy-эталоном `wfc3d/reference.py`
  (тот же RNG, тот же порядок MRV, та же лестница допусков);
* швы между независимо решёнными чанками: 5650 из 13824 вокселей граничных
  плоскостей (40,9 % плоскостей имеют 1–2 несовпавших вокселя из 4, это 5,1 %
  всех вокселей региона) — структурное ограничение 64-тайлового домена, см.
  ниже. Дыр в мире не бывает: ядро всегда возвращает заполненный чанк.

## Границы применимости

Домен = одно 64-битное слово, значит тайлов ≤ 64. У граничной ячейки нового
чанка бывает 1, 2 или 3 внешние грани, зафиксированные *независимо*
сгенерированными соседями. Точные швы при 3 гранях (углы чанка) требуют, чтобы
набор шаблонов был замкнут по тройкам ортогональных граней; проекционный
аргумент даёт ≥128 шаблонов, что в 64 бита не влезает. Поэтому ядро использует
лестницу допусков: минимально возможный допуск на каждую граничную ячейку →
допуск 2 → «игнор соседа». Проверено офлайн, что замкнутый по тройкам тайлсет
из 242 шаблонов даёт **0** расхождений и 0 отказов — это следующий шаг
(домен из двух слов).

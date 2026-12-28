# wfc3d: бесконечный воксельный мир на GPC через LNH

Проект **wfc3d** показывает, как использовать аппаратную структуру **LNH**
(упорядоченное B+дерево `key -> value` на плате **GPC** / TeraCloud «Леонард
Эйлер») для хранения, композиции и обхода разреженного бесконечного
трёхмерного мира. Основная нагрузка — операции LNH, аппаратный CSG над
множествами ключей, BFS по разреженным ключам и обмен через очереди
сообщений — выполняется на GPC (RISC-V, C++); отрисовка идёт на клиенте в
браузере (WebGL2) прямо из блокнота Jupyter или через отдельный
`world-server/`.

WFC (Wave Function Collapse) в проекте — один из генераторов мира и
демонстрация хранения доменов и границ чанков в LNH (структура 1). Наряду с
ним есть режимы, где мир целиком строится слоями LNH без WFC и canopy
(`primitives`, `pruned`), а также `hybrid`/`external`, где LNH-слои
компонуют результат разных источников.

```
proj/
  kernel/                     программное ядро для GPC (RISC-V, C++)
    sw-kernel/src/sw_kernel_main.cpp   ядро и условная диспетчеризация модулей
    sw-kernel/src/wfc.hxx              WFC-генератор поверх LNH (домены, MRV, швы)
    sw-kernel/src/canopy.hxx           генератор canopy-маски
    sw-kernel/src/layers.hxx           LNH-слои, CSG, извлечение вокселей
    sw-kernel/src/emit_wfc.hxx         WFC -> слой BASE
    sw-kernel/src/emit_canopy.hxx      canopy -> слой DETAIL
    sw-kernel/src/primitives.hxx       целочисленные CSG-примитивы
    sw-kernel/src/prune.hxx            LNH BFS-чистка достижимости
    sw-kernel-lib/                     библиотека LNH/MQ (из примеров TeraCloud)
    include/gpc_handlers.h             id обработчиков = номера строк
  wfc3d/                      python-пакет
    gpc.py                    загрузка профиля ядра, обмен по очередям сообщений
    profiles.py               профили модулей и profile_for(mode, field, canopy)
    tileset.py                тайлы 2x2x2, сокеты, совместимость, приоры
    samples.py                периодические образцы -> тайлсеты
    density.py                поля целевой плотности (форма мира)
    biomes.py                 детерминированные 3D-биомы и их веса для полей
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
  scripts/check_layers.py     проверка LNH-слоёв, CSG и BFS против эталона
  scripts/check_biomes.py     CPU-проверки биомов плотности (без GPC)
  scripts/bench_layers.py     бенчмарк LNH CSG/BFS
  scripts/bench_lnh.py        микро-бенчмарк LNH
  scripts/bench_generators.py бенчмарк генераторов world-server по конфигурациям
  scripts/bench_generators_emu.sh  тот же бенчмарк через gpc-emu (без GPC)
  scripts/check_emu_parity.py проверка совпадения LNH-генерации GPC и gpc-emu
  scripts/check_emu_parity_emu.sh  та же проверка через gpc-emu (без GPC)
  results/                    превью и автономный HTML (создаётся при запуске)
```

## LNH в проекте

LNH — это главный «движок» проекта: разреженные данные мира лежат в семи
пользовательских структурах LNH, а операции поиска, вставки, удаления, обхода
и теоретико-множественные операции выполняются на GPC.

| структура LNH | назначение | ключ -> значение |
|---|---|---|
| 1 | WFC-домены и границы чанков | `cx<<44 \| cy<<28 \| cz<<12 \| idx` -> 64-битный домен |
| 2 `BASE` | твёрдые воксели | чанк + локальный индекс `16³` -> материал |
| 3 `TOP` | трава / верхний слой | то же -> материал |
| 4 `CARVE` | маска вырезания | то же -> материал |
| 5 `DETAIL` | крона, лианы, мох | то же -> материал |
| 6 `FINAL` | итоговый мир | то же -> материал |
| 7 `SCRATCH` | буфер и очередь BFS | то же -> служебное значение |

Ключ WFC-структуры устроен так, что ячейки одного чанка лежат непрерывным
диапазоном ключей (`idx` — младшее поле). В слоях вокселей вертикальный
столбец (`ly`) лежит в младших битах, поэтому столбец тоже является
непрерывным диапазоном ключей, а соседи получаются арифметикой ключа:
`ly ±1`, `lz ±16`, `lx ±256` с переходами через границы чанков.

Какие операции LNH используются:

* `lnh_ins_async` + `lnh_sync` — пакетная запись 512 доменов чанка;
* `SEARCH` — поиск соседней ячейки/ключа в B+дереве;
* `INS`/`DEL` — запись и удаление вокселей в слоях;
* `OR`/`AND`/`NOT` — аппаратные операции над множествами ключей для
  композиции слоёв (CSG): `OR(TOP, BASE)`, `NOT(..., CARVE)`,
  `OR(..., DETAIL)`;
* `FST`/`NEXT` — обход и извлечение чанка из B+дерева;
* `SEARCH`/`INS`/`DEL`/`FST`/`NEXT` — BFS достижимости по разреженным ключам
  с очередью-фронтиром в `SCRATCH`;
* `mq_send_buf`/`mq_receive_buf` — обмен хостом через очереди сообщений
  H2C/C2H.

Почему это уместно для GPC: задача — по сути обход графа/множества ключей с
массовыми операциями поиска, вставки и композиции; LNH даёт ~90 тактов на
поиск и ~300 на вставку, а вся арифметика целочисленная (FPU у ядра нет —
таблица весов считается на хосте).

### Режимы мира на LNH

* `hybrid` — WFC (и опционально canopy) материализуются в слои LNH
  (результат совпадает с обычным миром бит в бит) и компонуются аппаратным CSG;
* `primitives` — WFC выключен, GPC рисует простые целочисленные примитивы
  (CSG-пресеты `garden` — земля, связанные корнями шары, мох, туннели и
  парящие садовые острова; `spires` — шпили, арки, кольца и парящие острова-
  руины с башней/кольцом; `caverns` — слои, уходящие вниз без жёсткого пола
  на `-24`, и 3D-решётка туннельных узлов с камерами и шахтами, также
  продолжающимися вниз; `crystals` — кристаллические друзы и парящие
  кристаллы на скальных основаниях с осколками), опционально с накладкой
  canopy в слое DETAIL, а всё остальное — хранение, композиция и извлечение —
  делает LNH (демонстрация «только LNH»). `garden`, `spires` и `crystals`
  достраивают сложные парящие небесные структуры в хешированных макро-ячейках
  48×48×48 бесконечно вверх, используя все четыре слоя LNH
  (`BASE`/`TOP`/`CARVE`/`DETAIL`) и ту же CSG-композицию (OR/NOT/OR);
  `caverns` направлен только вниз и парящих островов вверх не имеет;
* `pruned` — собственный набор пресетов плотных затравленных каркасов
  (`lattice`, `roots`, `coral`, `ruins`, отдельно от CSG-пресетов
  `primitives`), которые вырезаются/эродируются (туннели, пустоты, «рвы» вокруг
  узлов) и затем чистятся LNH BFS достижимости: обход разреженных ключей
  `FINAL` от земли/опор (и, при поточном режиме, от границ чанка) с очередью-
  фронтиром в `SCRATCH`; отрезанные недостижимые части удаляются, а связанные с
  землёй/границами арки, мосты, колонны и отростки остаются. Есть NumPy-эталон
  `reference_reachable`;
* `external` — слои загружает хост (`layer_load`), ядро только хранит,
  компонует, при необходимости чистит BFS и извлекает.

Проверка: `python3 scripts/check_layers.py grove 20260214` (включая
бит-в-бит сверку BFS с NumPy на одном чанке, через границу чанков и с
граничными seed-вокселями), бенчмарк:
`python3 scripts/bench_layers.py primitives 1` (или `pruned 1`).

## WFC-генератор (одно из приложений LNH)

WFC — это дополнительный генератор, который тоже опирается на LNH:

* Мир — решётка **ячеек**, ячейка = шаблон 2×2×2 вокселя («тайл»).
* Чанк = 8×8×8 ячеек = 16×16×16 вокселей.
* У каждой ячейки есть домен (какие тайлы ещё возможны), ограничение —
  совместимость граней: 4-битный «сокет» занятости общей плоскости должен
  совпадать у двух соседей.
* Домены сжимаются распространением ограничений, затем выбирается ячейка с
  минимальным доменом (MRV) и «сворачивается» в один тайл по весам,
  зависящим от целевой плотности.

Обработчик `generate_chunk`:

1. читает из очереди H2C координаты чанка, seed и 32 слова целевой плотности;
2. читает из LNH (структура 1) домены уже сгенерированных соседних ячеек и
   строит начальные домены граничных ячеек;
3. распространяет ограничения (level-synchronous, битовая карта «грязных»
   ячеек на 512 бит);
4. сворачивает ячейки MRV до полного решения;
5. пишет 512 доменов (свёрнутых тайлов) в LNH пакетно (`lnh_ins_async` +
   `lnh_sync`) и отдаёт 512 id тайлов в очередь C2H.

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
  python3 world-server/server.py --allow-insecure --preset grove --field plateaus \
  --mode primitives
# собственный пресет pruned + эрозия + LNH BFS-чистка отрезанных частей
WFC_SERVER_PASSWORD=secret WFC_ADMIN_PASSWORD=admin-secret \
  python3 world-server/server.py --allow-insecure --preset grove --field plateaus \
  --mode pruned --csg-preset lattice
```

В браузере режим выбирается флагом `--mode` (`primitives`, `pruned`, `hybrid`,
`wfc`) или переключателем **Mode** в админ-панели (смена режима сбрасывает
мир). `primitives` — абляция без WFC/canopy, где всё делает LNH, `pruned` —
отдельный генератор: плотный каркас/сеть из пресетов `lattice`, `roots`,
`coral`, `ruins`, вырезание/эрозия и LNH BFS, удаляющий отрезанные части;
`hybrid` собирает WFC (и опционально canopy) слоями LNH и аппаратным CSG, а
`wfc` — базовый WFC-режим по умолчанию. Накладка крон/стволов включается
отдельной галочкой **Canopy** (или `--canopy`), независимо от поля плотности, во
всех режимах формата `chunks` (включая `primitives` и `pruned`).
Биомы включаются отдельной галочкой **Biomes** (или `--biomes`, по умолчанию
выключены) только для WFC-генераторов: `wfc`/`hybrid` формата `chunks` и
`hierarchical` формата `morton`; в остальных режимах флаг игнорируется и
сбрасывается в false. Биомы — это детерминированная зависящая от seed карта
крупных областей (масштаб ~96 вокселей, плавные переходы), смешивающая
региональные варианты параметров выбранного поля плотности (например, верхние/
нижние/широкие/узкие каверны, высокие/низкие/плотные/разреженные острова,
равнины/холмы/нагорья, плоские/террасные/каменистые/высокие плато, плотный/
разреженный `uniform`, высокие/короткие/широкие шпили). Отдельное поле `mixed`
всегда включает биомы и переключает между семействами полей (каверны, острова,
рельеф, шпили, плато) по регионам. Это чисто хостовая настройка плотности: ядро
не меняется, мир остаётся бесконечным и независимым от порядка генерации;
перекраски палитры пока нет. У `primitives` и `pruned` **разные наборы CSG-пресетов**
(независимые от WFC-пресета): `garden|spires|caverns|crystals` для `primitives`
и `lattice|roots|coral|ruins` для `pruned`; в панели статистики видны режим,
число записей слоёв, такты CSG и BFS, число удалённых вокселей.

## Модули ядра и профили

Ядро собирается не одним образом, а набором профилей: `full`, `wfc`,
`wfc_canopy`, `hybrid`, `hybrid_canopy`, `primitives`, `primitives_canopy`,
`pruned`, `pruned_canopy`, `layers`
(`make -C kernel` собирает все, `make -C kernel PROFILE=wfc` — один).
Каждый образ содержит только нужные модули; `kernel_info` возвращает ABI и
битовую маску модулей, которую хост проверяет при загрузке. `Kernel(...,
profile="wfc")` выбирает образ; world-server выбирает минимальный профиль по
`mode`/`field`/`canopy` и перезагружает образ только при смене набора модулей
(смена seed/solidity/attempts/CSG-пресета образ не перезагружает). Полный образ
остаётся доступен как `sw_kernel.rawbinary` для совместимости.

## Использование как библиотеки

```python
from wfc3d.gpc import Kernel
from wfc3d.tileset import get as get_tileset
from wfc3d.world import World, chunks_around

k = Kernel("kernel"); k.build(); k.load()   # profile="full" по умолчанию
# или k = Kernel("kernel", profile="wfc"); ...
ts = get_tileset("caves")            # caves | islands | terrain | spires | arches | grove
k.init_tileset(ts)
world = World(k, ts, seed=42, field="caverns", field_args={"solidity": 0.3})
world.generate_region(chunks_around((0, 0, 0), 1))
open("world.html", "w").write("")     # см. wfc3d.render.export_html
k.close()
```

Параметры: `seed` (детерминизм), `field` (`uniform`, `terrain`, `caverns`,
`islands`, `spires`, `plateaus`, `mixed`) и его аргументы, `use_canopy` (накладка
крон/стволов), `biomes` (региональные биомы плотности, по умолчанию выключены;
также доступны `LayeredWorld(..., biomes=True)`,
`wfc3d.hierarchical.macro_density(..., seed=..., biomes=True)`,
`wfc3d.hierarchical.generate_region(..., biomes=True)` и
`wfc3d.density.field(kind, ..., seed=..., biomes=True)`; определения и веса
биомов — в `wfc3d/biomes.py`), `max_chunks` (LRU-вытеснение чанков из LNH),
`attempts` (попыток на ступень лестницы допусков). Пресет `grove` + поле `plateaus` +
`use_canopy=True` дают заросшую лесистую местность: травяные террасы под
тёмными ветвями/стволами, холодная сине-зелёная палитра и плотный туман.

## Результаты измерений (одна плата GPC)

| что | значение |
|---|---|
| чанк 16³ вокселей (WFC, со швами и повторами) | ~0,25–0,30 с |
| обращений к LNH на чанк | ~1,1 тыс. |
| шагов распространения на чанк | ~24 тыс. |
| LNH: вставка / поиск | ~300 / ~93 такта |
| тактовая частота ядра (по TSC) | ~145 МГц |
| RAM ядра | full ~54 КБ, wfc ~25 КБ, primitives ~26 КБ, pruned ~28 КБ из 64 КБ |

## Бенчмарк генераторов: GPC против gpc-emu

`scripts/bench_generators.py` измеряет `world_server.generator.GpcGenerator`
напрямую, без HTTP-сервера, SQLite и записей чанков на диск (только
необязательный один JSON через `--out`). По умолчанию берутся 11 именованных
конфигураций: `wfc-caves`, `wfc-grove-canopy`, `hybrid-grove`,
`primitives-{garden,spires,caverns,crystals}` и
`pruned-{lattice,roots,coral,ruins}`. Время —
только вызов `generator.generate()` (в слоёвых режимах включает извлечение
payload из LNH); загрузка ядра и тайлсета считается отдельно.

```bash
# локально без GPC: обёртка сама собирает gpc-emu shim при необходимости
scripts/bench_generators_emu.sh --out /tmp/emu.json

# на машине с GPC: сравнить с результатом эмулятора
python3 scripts/bench_generators.py --no-build --baseline /tmp/emu.json

# сравнить два готовых JSON без GPC
python3 scripts/bench_generators.py --compare-only /tmp/emu.json /tmp/gpc.json
```

`--configs` выбирает конфигурации (`--list-configs` покажет список),
`--chunks`/`--repeat` задают объём замера. `--baseline -` читает baseline из
stdin, так что на `teracloud1` можно не писать файлы в JuiceFS.

Замер на 4 чанках на конфигурацию (среднее мс/чанк): GPC быстрее gpc-emu в
7,1–10,5 раза (среднее геометрическое ~8,4×). WFC/hybrid — ~210–240 мс
против ~2,1–2,3 с на эмуляторе; primitives/pruned — ~38–59 мс против
~270–430 мс.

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
ssh ... 'cd ~/wfc3d && python3 scripts/check_layers.py grove 20260214'
```

`scripts/check_kernel.py` (и раздел 4 блокнота):

* нарушений совместимости граней внутри чанков — 0;
* результат GPC **бит в бит** совпадает с NumPy-эталоном `wfc3d/reference.py`
  (тот же RNG, тот же порядок MRV, та же лестница допусков);
* швы между независимо решёнными чанками: 5650 из 13824 вокселей граничных
  плоскостей (40,9 % плоскостей имеют 1–2 несовпавших вокселя из 4, это 5,1 %
  всех вокселей региона) — структурное ограничение 64-тайлового домена, см.
  ниже. Дыр в мире не бывает: ядро всегда возвращает заполненный чанк.

`scripts/check_layers.py` дополнительно сверяет LNH-слои и BFS с
NumPy-эталоном бит в бит, включая переходы через границу чанков.
`python3 scripts/check_biomes.py` — CPU-проверки (без GPC) детерминизма,
непрерывности на границах чанков, зависимости от seed и неизменности пути
`biomes=False` для всех полей плотности.

### Совпадение генерации на GPC и gpc-emu

`scripts/check_emu_parity.py` прогоняет детерминированный набор чанков в
LNH-режимах (`primitives` по всем его пресетам, `pruned` по всем его пресетам,
плюс `hybrid`) и
сохраняет SHA-256 4096-байтового payload-а каждого чанка и сырых слоёв LNH
(`BASE`/`TOP`/`CARVE`/`DETAIL`/`FINAL`). Снимки с реального GPC и из `gpc-emu`
сравниваются побитово; любое расхождение payload-а или слоёв — ошибка.

```bash
# локально через gpc-emu shim
scripts/check_emu_parity_emu.sh --out /tmp/emu.json

# на машине с GPC
python3 scripts/check_emu_parity.py --no-build --out /tmp/gpc.json

# сравнить снимки (можно на любой машине)
python3 scripts/check_emu_parity.py --compare-only /tmp/emu.json /tmp/gpc.json
```

`--configs` и `--coords` позволяют сузить набор; `--baseline FILE` совмещает
генерацию и сравнение в одном запуске.

## Границы применимости WFC-генератора

Домен = одно 64-битное слово, значит тайлов ≤ 64. У граничной ячейки нового
чанка бывает 1, 2 или 3 внешние грани, зафиксированные *независимо*
сгенерированными соседями. Точные швы при 3 гранях (углы чанка) требуют, чтобы
набор шаблонов был замкнут по тройкам ортогональных граней; проекционный
аргумент даёт ≥128 шаблонов, что в 64 бита не влезает. Поэтому ядро использует
лестницу допусков: минимально возможный допуск на каждую граничную ячейку →
допуск 2 → «игнор соседа». Проверено офлайн, что замкнутый по тройкам тайлсет
из 242 шаблонов даёт **0** расхождений и 0 отказов — это следующий шаг
(домен из двух слов). На LNH-режимы (`primitives`/`pruned`/`external`) это
ограничение не распространяется: там мир строится непосредственно в слоях
LNH.

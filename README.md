# Binomial attention: эксперименты и результаты

**[Перенос на длинные цепочки и большие лабиринты, 27 декабря 2026](REPORT_20261227_RU.md)** · [PDF](results/qwen35_20261227/REPORT_20261227_RU.pdf) · [Таблицы и проверка расчётов](results/qwen35_20261227/README.md)

Ветка Qwen3.5-2B с дополнительным обучением на цепочках до восьми копирований получила 99,93% на прямой D12 и 27,08% после перемешивания фактов. D12 использовали для выбора числа шагов. В отчёте отдельно приведены предыдущие контроли на D16 и D32, результаты на 2 000 новых лабиринтов и проверка ранней фиксации внимания в R64.

**[Итоги Maze и Variable Tracking, 26 декабря 2026](REPORT_20261226_RU.md)** · [PDF](results/qwen35_20261226/REPORT_20261226_RU.pdf) · [Таблицы и проверка расчётов](results/qwen35_20261226/README.md)

В текстовых лабиринтах 8×8 с заданной маской соседства биномиальный перенос повысил долю точно решённых примеров с 6,80% до 58,90%. Без маски обе модели решили меньше 1%. На прямых цепочках из 16 и 32 копирований у Qwen3.5-2B устойчивого выигрыша нет. Итоговый отчёт включает проверку переноса на 12×12, все повторы и план следующей серии. Результаты получены на валидации.

**[Binomial Attention на цепочках переменных, 23 декабря 2026](REPORT_20261223_RU.md)** · [PDF](results/qwen35_20261223/REPORT_20261223_RU.pdf) · [Парные сравнения](results/qwen35_20261223/matched.csv) · [Все таблицы](results/qwen35_20261223/README.md)

Промежуточная валидация на трёх seed. На прямых цепочках из 16 и 32 копирований Qwen3.5-2B с LoRA дала 25,26% верных ответов, с биномиальным переносом по выученному вниманию — 25,20%. В отчёте разобраны роль порядка фактов, подстановка известных связей и ограничения причинной маски. Закрытый тест не использовался.

**[Qwen3.5-2B и глубина цепочек, 22 декабря 2026](REPORT_QWEN35_20261222_RU.md)** · [График](results/qwen35_20261222/vt_depth.svg) · [Валидация по глубинам](results/qwen35_20261222/vt_2b.csv) · [Малые модели](results/qwen35_20261222/baseline_ladder.csv)

После 2 000 шагов обычной LoRA средняя точность на глубинах 1–8 достигла 91,28%, на глубине 32 — 26,37%. В отдельной проверке на пилотных весах подстановка истинных связей подняла точность на глубине 32 с 24,80% до 91,02%. В отчёте разобраны ограничения причинной маски и причины, по которым преимущество обучаемого переноса остаётся открытым вопросом.

**[Qwen3.5 и длинные цепочки, 18 декабря 2026](REPORT_QWEN35_20261218_RU.md)** · [Таблица по seed](results/qwen35_20261218/summary.csv) · [Реестр 63 обучений](results/qwen35_20261218/runs.csv)

На валидации Variable Tracking с 16 и 32 переходами Qwen3.5-2B с обычной LoRA получила 30,47% правильных ответов, с Binomial — 27,60%. В синтетической версии StepGame преимущество по средней полноте сохранилось даже при перестановке ответов между вопросами к одному графу. В отчёте разобраны этот эффект и результаты Maze, ProntoQA, p-hop и CLUTRR. Закрытый тест не открывали.

**Maze, 30 ноября 2026.** Сравнение F4, MAGNA и Diffuser включает 25 новых обучений, перенос между размерами и генераторами и отдельную проверку изменений на фиксированных весах. На новых DFS 16×16 графовая F4 с нормализованными координатами решила 21,30% лабиринтов, MAGNA с двумя правками — 19,40%. [Основной отчёт](https://github.com/Kilkaintomat/binomial-attention-experiments/blob/maze-transfer-2026-11-30/REPORT_MAZE_TRANSFER_RU.md) · [Проверка правок](https://github.com/Kilkaintomat/binomial-attention-experiments/blob/maze-transfer-2026-11-30/REPORT_MAZE_FIXES_RU.md) · [Скачать веса и предсказания](https://github.com/Kilkaintomat/binomial-attention-experiments/releases/tag/maze-transfer-2026-11-30)

Публичный исследовательский снимок сравнения binomial, exponential, geometric и learned polynomial attention с one-hop и recurrent моделями на Maze и Sudoku. Завершены **60 основных и 20 дополнительных MLP-обучений по 30 000 обновлений**, по пять seeds на условие. Основной снимок от 10 октября 2026 дополнен финальными MLP-результатами 11 октября 2026.

**[Финальные результаты MLP](REPORT_MLP_FINAL_RU.md)** · **[Большой подробный отчёт на русском](REPORT_RU.md)** · **[Все таблицы запусков](docs/EXPERIMENT_TABLES_RU.md)** · **[Исходная серия CSV](results/tables/results.csv)**

**Языковая кампания и состояние очереди — 5 ноября 2026:** [отчёт](REPORT_LANGUAGE_STATUS_20261105_RU.md).
Прежние 218 завершённых Qwen-прогонов сохранены; MLP 14/36 ожидает GPU. Подготовлена и активирована отдельная последовательность variable tracking и p-hop: 66 основных обучений на трёх seed, две frozen оценки, шесть pilot. GPU-этап ждёт завершения MLP; 19 CPU-тестов прошли, новых модельных результатов пока нет.
[Протокол](research/language_transport_20261105/PROTOCOL_RU.md) · [Код и воспроизведение](research/language_transport_20261105/REPRODUCE_RU.md) · [Manifests, receipt и аналитический график](results/language_transport_20261105).

**Математика Qwen-эксперимента — учебный разбор, 4 ноября 2026:** [отчёт с формулами](REPORT_QWEN_MATH_20261104_RU.md).
От исходного decoder-блока Qwen и LoRA до Binomial, Geometric, Exponential, Power, всех гейтов, T=2 и внутреннего MLP.
Пошагово разобраны замены в архитектуре, матрица сравнений, loss и optimizer, KV/transport-cache, EM/F1 и парные дельты; приведены числовые примеры и схема блока.

**Qwen3, результаты завершённых обучений — 4 ноября 2026:** [подробный отчёт](REPORT_QWEN_RESULTS_20261104_RU.md).
Завершены 218 обучений по 500 шагов: 36 смешанных, 72 раздельных, 48 с sigmoid-гейтами, 48 с фиксированным gate=1 и 14 из 36 MLP/контрольных прогонов.
Таблицы построены по моделям и датасетам, attention — в столбцах; в каждой ячейке результат / Δ к соответствующему baseline.
Приведены результаты каждого seed, сравнение гейтов на общих seeds 11/22, MLP на seed 11, оценки на другом датасете и метрики поддерживающих фактов.
[CSV и параметры экспериментов](results/qwen_results_20261104). Все 27 904 сохранённых ответа повторно проверены. Срез — 04.11.2026, 14:38 МСК; MLP-серия ещё не завершена.

**Qwen3, завершённые смешанная и раздельная серии — 1 ноября 2026:** [новый подробный отчёт](REPORT_QWEN_RESULTS_20261101_RU.md).
Завершены все 108 обучений по 500 шагов: 36 смешанных и 72 раздельных, Qwen3-0.6B/1.7B, seeds 11/22/33.
Приведены результаты каждого seed на внутренних 64 вопросах HotpotQA и 64 MuSiQue, средние и разброс,
оценки на другом датасете, диагностика T=4 и состояние очереди 48 новых гейтов.
[CSV и параметры экспериментов](results/qwen_results_20261101). GPU-проверка завершилась успешно: 112 численных проверок и 24 пробных обновления. Основные обучения ещё не начались, завершено 0/48. GPU-задачи обучения: PENDING — 2.

**Qwen3, результаты по seed — 25 октября 2026, 22:25 МСК:** [подробный отчёт](REPORT_QWEN_MULTISEED_20261025_RU.md).
Срез включает 32 из 36 прогонов Qwen3-0.6B и Qwen3-1.7B: шесть вариантов, seeds 11, 22 и 33,
по 500 обновлений LoRA. После каждого завершённого прогона оценены 64 внутренних примера HotpotQA
и 64 внутренних примера MuSiQue; официальные dev/test не использовались.
В отчёте приведены постановка эксперимента, результаты каждого seed, метрики по числу hop,
динамика loss, gates, время генерации и GPU-память. Приложены [таблицы и графики](results/qwen_multiseed_20261025),
а также [предыдущий срез с 14 завершёнными прогонами](archive/20261025_134153/REPORT_QWEN_MULTISEED_20261025_RU.md).

**Перевзвешивание без дообучения — 12 октября 2026:** [итоговый отчёт](REPORT_REWEIGHT_RU.md).
Завершены 720 оценок 30 готовых моделей на новых случайных тестовых графах; проверены 2,7 млн сохранённых ответов.
При r=32 ER-обученные exponential и geometric после согласования среднего шага получают 100% BA
на ациклических путях длины 48 вместо 50%, на всех пяти seeds. На циклических задачах эффект ограничен;
для DAG-обученной exponential качество обычного far-теста может ухудшаться. Обученные параметры не менялись.

**Графовая серия завершена — 12 октября 2026, 19:11 МСК:** [итоговый отчёт](REPORT_GRAPHS_FINAL_RU.md).
Готовы 48 пилотов/подтверждений, 80 финальных обучений и все 1400 fixed/extra тестовых оценок.
На полном ER test n=128 BA: one-hop 70,97%, binomial 96,64%, exponential 96,80%,
geometric 96,70%, recurrent32 98,91% — средние по пяти seeds.
Stress и дополнительное вычисление показывают ограничения переноса на длинные пути.
Перепроверены 24,25 млн сохранённых ответов; исправлена агрегация far/macro по seeds.
Выполнена допущенная восьмимодельная сетка; F4-learned в неё не входил.

**Обновление по графам 12 октября 2026, 11:24 МСК:** [новый отчёт](REPORT_GRAPHS_PROGRESS_RU.md).
Завершены 48/48 пилотов и 77/80 финальных обучений; последние обучения продолжаются.
На четырёх общих seeds ER validation BA: one-hop 93,9747%, binomial 99,9993%,
exponential 99,9993%, geometric 99,9993%, R32 100%. Тесты переноса ещё не начались.
Опубликованы все готовые seeds, конфигурации, кривые и результаты отдельного аудита.

**Обновление 12 октября 2026, 01:14 МСК:** [отчёт по Sudoku и графам](REPORT_SUDOKU_GRAPHS_RU.md).
Локальная Sudoku-серия завершена: 18 пилотов, 15 финалов и 15 тестов.
Test blank accuracy: one-hop 33,02%, binomial 60,14%, R32 65,29%; test solved:
0%, 0%, 0,356% соответственно, среднее по пяти seeds.
У directed reachability завершены 48 пилотов и 33/80 финальных обучений;
публикуется только validation, тестов переноса ещё нет. Обучение продолжается.
Сокращённая рекуррентная Sudoku-серия также завершена: 5 новых финалов.
Код новых серий опубликован в отдельных ветках; ссылки и точные commits
приведены в новом отчёте. Основная ветка сохраняет прежний обучающий код.

В отчёте описаны данные, формулы, архитектура, инициализация, loss, выбор гиперпараметров, обучение, checkpoint/resume, измерение времени, каждый этап экспериментов, найденные ошибки и ограничения выводов.

Основная серия без внутреннего MLP:

| Метод | Maze test solved, % | Sudoku test solved, % |
| --- | --- | --- |
| One hop | 0,62 ± 0,04 | 5,49 ± 0,33 |
| Binomial | 98,76 ± 0,18 | 5,23 ± 1,08 |
| Truncated exponential | 99,58 ± 0,22 | 5,76 ± 0,94 |
| Finite geometric | 99,88 ± 0,04 | 5,34 ± 0,86 |
| Learned polynomial | 99,88 ± 0,13 | 6,05 ± 0,44 |
| Recurrent | 96,40 ± 6,94 | 94,77 ± 0,37 |

Здесь mean ± sample SD по пяти seeds. В этой постановке особое преимущество binomial не подтверждено. Рекуррентная модель отличается также числом параметров, глубиной вычисления и временем; сравнение не выделяет причинный эффект одного механизма.

![Финальные результаты](results/figures/final_solved.png)

Финальная серия с внутренним MLP **завершена: 20/20**. Её 24 коротких пилота остаются отдельным этапом. Ниже — финальные test-результаты, mean ± sample SD по пяти seeds.

<!-- MLP_FINAL_RESULTS_START -->
| Задача | Фильтр | Без MLP, % | С MLP, % | Δ, п.п. | 95% CI Δ, п.п. |
| --- | --- | --- | --- | --- | --- |
| maze | Binomial | 98.7600 ± 0.1817 | 99.7200 ± 0.1789 | +0.9600 | [+0.7400; +1.1800] |
| maze | Exponential | 99.5800 ± 0.2168 | 99.9400 ± 0.0894 | +0.3600 | [+0.1800; +0.5600] |
| sudoku | Binomial | 5.2278 ± 1.0799 | 38.9789 ± 1.5801 | +33.7511 | [+32.1644; +34.9556] |
| sudoku | Exponential | 5.7622 ± 0.9416 | 39.6578 ± 1.3395 | +33.8956 | [+33.3889; +34.4022] |
<!-- MLP_FINAL_RESULTS_END -->

Перепроверены 190 000 сохранённых test-предсказаний и 320 ответов лучших checkpoint; [аудит](results/audit/mlp_final_publication_audit.json) пройден. Дополнительные параметры и вычисления не выровнены с контролем: прирост нельзя приписывать только одному механизму. Прежний частичный [статус выполнения](results/metadata/execution_snapshot.json) сохранён как архив; актуальное завершение — в [MLP metadata](results/metadata/mlp_final_publication.json).

## Содержимое

- [REPORT_RU.md](REPORT_RU.md): подробный отчёт, 24 раздела.
- [src](src): исходники моделей, генераторов, обучения, проверки решений и метрик.
- [tests](tests): проверки математических операций, валидаторов и воспроизводимого продолжения.
- [results/records](results/records): конфигурации, result/evaluation JSON и validation-кривые запусков.
- [results/mlp_final/records](results/mlp_final/records):20 завершённых MLP-обучений, отдельно от прежнего частичного снимка.
- [results/tables](results/tables): агрегаты, парные различия, timing и pointer diagnostics.
- [results/protocols](results/protocols): замороженные протоколы и очереди.
- [results/audit](results/audit): результаты независимой ревизии и её ограничения.
- [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json): происхождение снимка и изменения переносимых служебных скриптов.

Исходные PDF/XLSX, сторонние исходные данные, model checkpoints и массивы индивидуальных предсказаний не включены. Maze воспроизводится генератором. Sudoku использует официальный sudoku-hard из [кода Recurrent Relational Networks](https://github.com/rasmusbergpalm/recurrent-relational-networks/blob/master/tasks/sudoku/data.py). Наша recurrent-модель не повторяет архитектуру этой статьи.

## Окружение и быстрая проверка

Рабочая среда исходных запусков: Python 3.11.11, PyTorch 2.6.0+cu124, NumPy 2.2.2, NVIDIA A100-SXM4-80GB. Точные сведения сохранены в [gpu_environment.json](results/metadata/gpu_environment.json).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest
python scripts/build_mlp_final_assets.py
python scripts/build_public_assets.py
python scripts/check_public_snapshot.py
python scripts/check_mlp_final_snapshot.py
```

На вычислительном кластере выполняйте tests, подготовку данных и построение рисунков внутри CPU allocation, а обучение — внутри GPU allocation. `requirements.lock` — архивный перечень пакетов объединённого контейнера и venv; в нём есть повторяющиеся версии pip/setuptools. Он сохранён как свидетельство окружения и не является готовым входом для `pip install -r`. Установка через pyproject обеспечивает запуск, но сама по себе не гарантирует побитное совпадение с историческим окружением.

Проверить полный путь на маленьком синтетическом Maze можно так:

```bash
python -m transport_reasoning prepare-data --config configs/cpu_smoke_maze.json
python -m transport_reasoning train --config configs/cpu_smoke_maze.json
```

Новые артефакты пишутся в `experiments/transport_reasoning`; опубликованные `results` остаются архивом. Запускайте команды из корня репозитория: вычисление source hash использует относительные пути `src`.

## Повторное обучение финальной конфигурации

Все фактически использованные конфигурации находятся рядом с метриками в `results/records`. Например, Maze/binomial/seed 71:

```bash
python -m transport_reasoning prepare-data --config results/records/maze/binomial/0cf228f2a68c50e7/seed_71/config.json
python -m transport_reasoning train --config results/records/maze/binomial/0cf228f2a68c50e7/seed_71/config.json
```

Вторая команда требует CUDA и действующий Slurm allocation; автоматического заказа GPU она не делает. Пример с ресурсами, заданными пользователем:

```bash
srun --account="$TRANSPORT_ACCOUNT" --partition="$TRANSPORT_GPU_PARTITION" \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=02:00:00 \
  .venv/bin/python -m transport_reasoning train \
  --config results/records/maze/binomial/0cf228f2a68c50e7/seed_71/config.json
```

Для Sudoku скачайте sudoku-hard по ссылке из официального upstream-кода, распакуйте `train.csv`, `valid.csv`, `test.csv` в одну директорию и задайте `TRANSPORT_RRN_DIR` её путём. Файлы должны содержать 180 000 / 18 000 / 18 000 строк. SHA-256 исходных CSV и manifest приведены в [протоколе](results/protocols/mlp_final_protocol.json). Поля train_count/val_count/test_count в старых RRN-конфигах не ограничивают эти CSV: фактические размеры исправлены в сводных таблицах и подробно разобраны в отчёте.

Выберите Sudoku config из `results/records/sudoku`, затем выполните те же `prepare-data` и `train`. Во время train выполняются validation и выбор лучшего checkpoint. После завершения всех 30 000 обновлений выполните test отдельно; для приведённого выше Maze-примера команда такая:

```bash
python -m transport_reasoning evaluate \
  --config results/records/maze/binomial/0cf228f2a68c50e7/seed_71/config.json \
  --checkpoint experiments/transport_reasoning/runs/maze/binomial/0cf228f2a68c50e7/seed_71/checkpoint_best.pt \
  --split test
```

Команда evaluate также исполняется внутри GPU allocation для CUDA-конфигурации. Для resume используется `train --config ... --resume <checkpoint_last.pt>`; для старых запусков необходимы не включённые сюда веса. Из CSV восстановить состояние optimizer невозможно.

## Служебные скрипты и границы воспроизводимости

`scripts/cpu_prepare.py` и `scripts/pointer_bridge.py` сохранены как исторические оркестраторы и ожидают исходные документы в `/inputs`. Первый также устанавливает зависимости и готовит всю кампанию. Они не являются входной командой для публичной копии без этих документов. Ядро pointer-задачи доступно в [data/pointer.py](src/transport_reasoning/data/pointer.py), а весь обучающий цикл — в `pointer_bridge.py`; исторический workbook audit выполняется после него и требует исходный XLSX.

Для продолжения уже начатой приватной кампании использовались `mlp_final_campaign.py`, `audited_mlp_runtime.py`, `chunked_mlp_runtime.py` и `mlp_chunk_scheduler.py`. Они ожидают полный рабочий каталог с бюджетом, протоколами, данными и checkpoint. Публичный снимок сам по себе таким каталогом не является. Перед переносом задайте `TRANSPORT_ROOT`, `TRANSPORT_INPUTS`, `TRANSPORT_IMAGE`, `TRANSPORT_ACCOUNT`, `TRANSPORT_GPU_PARTITION`, `TRANSPORT_CPU_PARTITION` и проверьте политику своего scheduler. Исторический dispatcher не следует запускать вслепую как команду новой кампании.

Архивный аудит заново проверил 570 000 сохранённых test-предсказаний и повторил inference на 960 примерах из checkpoints. Эти исходные массивы и веса не опубликованы; публичная проверка сверяет скаляры evaluation JSON, конфигурации, hashes, validation-кривые, выбор best checkpoint и агрегаты. [Результат проверки публичного снимка](results/metadata/publication_validation.json) описывает этот более узкий объём проверки.

MLP final для binomial/exponential завершён. Нерешённые пункты — OOD Maze, dense controls, parameter-matched и equal-wall-time controls, MLP final для других фильтров, полная Sudoku symmetry/uniqueness certification — перечислены в отчёте. Успешная техническая проверка не означает завершения всего исходного плана.



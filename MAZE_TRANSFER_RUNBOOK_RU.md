# Воспроизведение экспериментов Maze от 30 ноября 2026 года

Публикация включает 15 восстановленных лучших чекпойнтов и обе версии весов для каждого из 25 новых обучений. В пяти архивах находятся синтетические DFS и Wilson, конфиги, метрики и предсказанные маски основной кампании и отдельной валидации. Для просмотра отчётов достаточно репозитория. Для проверки результатов на уровне каждого лабиринта скачайте архивы. [Релиз Maze](https://github.com/Kilkaintomat/binomial-attention-experiments/releases/tag/maze-transfer-2026-11-30)

## Скачать и проверить

Команды выполняются в новом каталоге. Для проверки SHA-256 и чтения архивов достаточно Python 3.10+ и GitHub CLI.

```bash
git clone --branch reports/maze-transfer-20261130 https://github.com/Kilkaintomat/binomial-attention-experiments.git
cd binomial-attention-experiments
gh release download maze-transfer-2026-11-30 --repo Kilkaintomat/binomial-attention-experiments --dir downloads
python3 scripts/package_maze_transfer_20261130.py verify --out downloads
for asset in downloads/*.tar.gz; do tar -xzf "$asset"; done
```

После распаковки `transfer_runs/origin` содержит 15 ноябрьских весов, `transfer_runs/training` — 25 пар best/last, метрики обучения и манифесты выборок. `transfer_runs/evaluations` и `transfer_runs/horizon_extension/evaluations` содержат основные и дополнительные оценки. В `transfer_runs/validation_fixes_20261130` находятся три отдельные валидационные выборки и 120 архивов предсказаний проверки правок.

Для каждого опубликованного файла указаны размер и SHA-256. В десяти архивных манифестах исключён адрес локальной копии, в служебных состояниях очереди исключены параметры аренды. Для этих JSON манифест также указывает SHA-256 исходного файла. Численные массивы и чекпойнты побайтово совпадают с исходными. [Манифест файлов](results/maze_release_20261130/ARTIFACT_MANIFEST.json) · [Контрольные суммы архивов](results/maze_release_20261130/SHA256SUMS)

## Пересчитать таблицы

Серия выполнена на RTX 3090, Python 3.11.13 и PyTorch 2.7.1+cu128. Валидация и основные тесты имеют отдельные протоколы и идентификаторы. Для пересчёта метрик по готовым маскам подходит CPU. [Версии библиотек](results/maze_transfer_20261130/evidence/versions.json)

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e .
export PYTHONPATH=src
.venv/bin/python -m maze_transfer.verify_weights --archive transfer_runs/rank_source
.venv/bin/python -m maze_transfer.audit --require-complete
.venv/bin/python -m maze_transfer.horizon summarize
.venv/bin/python -m maze_transfer.report
.venv/bin/python -m maze_transfer.summarize_fixes
```

В каждом основном файле `objects.npz` хранятся ID, длина в рёбрах, начало и конец, признак полного решения, TP/FP/FN и упакованная маска клеток. Эталонная маска `y` лежит в соответствующем файле `transfer_runs/data`. Все маски упакованы `numpy.packbits` с порядком битов big. Пример чтения предсказанных клеток для DFS 12×12

```python
import numpy as np

with np.load("transfer_runs/evaluations/F4-graph/seed_11/dfs12/r16/objects.npz") as f:
    predicted = np.unpackbits(f["pred_mask"], axis=1, count=144).astype(bool)
    ids, length, solved = f["ids"], f["length"], f["solved"]
    tp, fp, fn = f["tp"], f["fp"], f["fn"]
```

## Запуск инференса на GPU

В выделенном GPU-инстансе установите `TRANSPORT_DEDICATED_GPU=1`. Для Slurm используется действующая GPU-аллокация. Команда основной оценки проверяет и переиспользует готовые результаты. Для повторного вычисления на GPU используйте отдельную рабочую копию с распакованными данными, происхождением и весами. Каталоги вывода `evaluations` и `validation_fixes_repeat` в этой копии должны быть новыми.

```bash
export PYTHONPATH=src TRANSPORT_DEDICATED_GPU=1
.venv/bin/python -m maze_transfer.check_backends
.venv/bin/python -m maze_transfer.evaluate --method F4-graph --seeds 11 23 37 53 71 --sets dfs8 dfs12 dfs16 --horizons 16 32
.venv/bin/python -m maze_transfer.fix_validation --dest transfer_runs/validation_fixes_repeat
.venv/bin/python -m maze_transfer.summarize_fixes --dest transfer_runs/validation_fixes_repeat --out results/validation_fixes_repeat
```

Верхние горизонты и генерация свежих наборов описаны в [протоколе дополнения](configs/maze_transfer/horizon_extension.json). Сравнения координат, связей и вероятности возврата заданы в [протоколе валидации](configs/maze_transfer/fix_validation.json). Реализация сохраняет SHA-256 весов, программы, протокола и выборки вместе с предсказаниями.

## Обучение и resume

25 новых обучений использовали исходники `f660c9b37f645ed9b838282cfc81f228236866b8`. Хеш исполнявшихся научных модулей — `bca712d3cb618ace821070b3914316eda1261790b842d277be8ea12820cc43f5`. Для воспроизведения обучения создайте отдельную рабочую копию этой ревизии. Последующие дополнения для анализа изменили загрузчик данных. Команды ниже дают новой копии доступ к опубликованным входам и создают собственный каталог обучения.

```bash
export MAZE_EVIDENCE_DIR="$PWD/transfer_runs"
export MAZE_PYTHON="$PWD/.venv/bin/python"
git worktree add --detach ../maze-training-reproduction f660c9b37f645ed9b838282cfc81f228236866b8
cd ../maze-training-reproduction
mkdir -p transfer_runs
for item in origin data stock; do ln -s "$MAZE_EVIDENCE_DIR/$item" "transfer_runs/$item"; done
export PYTHONPATH=src TRANSPORT_DEDICATED_GPU=1 TRANSPORT_OUTPUT_ROOT=transfer_runs/stock
"$MAZE_PYTHON" -m maze_transfer.train --method MAGNA-graph --seed 11
```

Завершённое обучение содержит 30 000 обновлений. В приостановленном запуске `checkpoint_last.pt` содержит веса, состояние AdamW, расписание, счётчик обновлений и состояния генераторов. Команда продолжения в той же рабочей копии

```bash
"$MAZE_PYTHON" -m maze_transfer.train --method MAGNA-graph --seed 11 --resume transfer_runs/training/MAGNA-graph/seed_11/checkpoint_last.pt
```

Для точной проверки авторских блоков используйте исходники MAGNA `b37162830b5fe2582316390ca7853b4f30bbd129` и Diffuser `e6ce388a2e80665a62b609627508b91a74b7ca2c`. Отдельная CPU-среда использовала DGL 1.1.3. [Паритет выходов и градиентов](results/maze_transfer_20261130/evidence/upstream_dgl_check.json)

# Online News Popularity — воспроизводимый ML-пайплайн

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/data%20versioning-DVC-945DD6)](https://dvc.org/)
[![Task](https://img.shields.io/badge/task-regression-2E8B57)](#постановка-задачи)

Репозиторий лабораторной работы по MLOps: версионирование данных с DVC, воспроизводимый пайплайн обработки и обучения, фиксация метрик и демонстрация перехода между версиями датасета.

## Содержание

- [Постановка задачи](#постановка-задачи)
- [Окружение и установка](#окружение-и-установка)
- [Получение данных](#получение-данных)
- [Запуск пайплайна](#запуск-пайплайна)
- [Граф пайплайна](#граф-пайплайна)
- [Результаты и метрики](#результаты-и-метрики)
- [Смена версии данных](#смена-версии-данных)
- [Проверки качества](#проверки-качества)
- [Структура проекта](#структура-проекта)

## Постановка задачи

**Вариант 7 — Online News Popularity (UCI).** Требуется решить задачу регрессии: предсказать количество репостов статьи (`shares`) по её признакам.

Разбиение выполняется по времени с использованием `timedelta`: старые статьи используются для обучения, более новые — для тестирования, имитирующего поток новых публикаций. В этом наборе большее значение `timedelta` соответствует более старой статье; поэтому в обучающую выборку попадают строки с большими значениями, а в тестовую — с меньшими значениями относительно выбранной границы. Такая схема помогает избежать временной утечки.

Модель обучается на `log1p(shares)`, а предсказания преобразуются обратно через `expm1` и ограничиваются снизу нулём. Модель по умолчанию — `HistGradientBoostingRegressor` (`train.model: hist_gb`). В качестве ориентира рассчитывается baseline, предсказывающий константу на основе среднего `log1p(shares)` обучающей выборки.

## Окружение и установка

Требуются Python 3.10 или новее, Git, `uv` и доступ к репозиторию GitHub и DVC-хранилищу в DagsHub.

```bash
git clone https://github.com/IsamuYosida/lr1newspopularity.git
cd lr1newspopularity

# Установить менеджер окружения
python -m pip install uv

# Установить зависимости из зафиксированного lock-файла
uv sync --frozen
```

Если проект запускается не через `uv`, можно экспортировать зафиксированные зависимости и установить их через `pip`:

```bash
uv export --frozen --no-hashes -o requirements.lock.txt
python -m pip install -r requirements.lock.txt
```

## Получение данных

Исходный CSV и артефакты хранятся в DVC remote на DagsHub, а в Git находятся `.dvc`-метафайлы, связывающие файлы с конкретными версиями. Для загрузки нужен DagsHub Personal Access Token.

Настройте доступ к DVC-хранилищу локально:

```bash
dvc remote modify --local origin access_key_id <DAGSHUB_TOKEN>
dvc remote modify --local origin secret_access_key <DAGSHUB_TOKEN>
```

Замените `<DAGSHUB_TOKEN>` своим токеном. Не вставляйте токен в README, код или Git. Команды с `--local` сохраняют настройки в `.dvc/config.local`, который не должен попадать в коммит.

Загрузите данные и доступные DVC-артефакты:

```bash
dvc pull
```

Если при `dvc pull` DVC сообщает, что часть выходных файлов отсутствует в remote, это не мешает пересоздать их через пайплайн, если исходный CSV доступен.

## Запуск пайплайна

Из корня репозитория выполните:

```bash
uv run dvc repro
```

Либо, если зависимости установлены в активное окружение:

```bash
dvc repro
```

DVC выполнит только те стадии, у которых изменились входы, код или параметры. Для принудительного повторного выполнения всех стадий:

```bash
dvc repro --force
```

Посмотреть метрики:

```bash
cat reports/metrics.json
```

Посмотреть граф зависимостей:

```bash
dvc dag
```

## Граф пайплайна

```text
data/external/OnlineNewsPopularity.csv
                  |
                  v
              prepare
                  |
                  v
              featurize
                  |
                  v
                train
                  |
                  v
               evaluate
                  |
                  v
         reports/metrics.json
```

| Стадия | Назначение | Основные результаты |
|---|---|---|
| `prepare` | Проверка схемы и временное разбиение данных | `data/processed/train.csv`, `test.csv` |
| `featurize` | Подготовка матриц признаков и целевой переменной | `data/features/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` |
| `train` | Обучение модели на обучающей выборке | `models/model.joblib` |
| `evaluate` | Расчёт метрик модели и baseline, проверка порога `min_r2` | `reports/metrics.json` |

Определение стадий и их зависимостей находится в `dvc.yaml`, параметры — в `params.yaml`, зафиксированные версии зависимостей стадий — в `dvc.lock`.

## Результаты и метрики

Ниже приведены результаты сохранённых прогонов для двух версий данных. Метрики считаются на тестовой выборке, состоящей из более новых статей. MAE и RMSE измеряются в количестве репостов; для них меньшие значения лучше. Для `R²` большее значение лучше.

### Метрики модели

| Версия данных | Всего строк | Строк в тесте | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| v1 (`data-v1`) | 39 644 | 7 951 | 2087.53 | 8128.65 | 0.0012 |
| v2 (`data-v2`) | 40 644 | 8 106 | 2081.58 | 8089.39 | 0.0012 |

### Baseline

| Версия данных | MAE | RMSE | R² |
|---|---:|---:|---:|
| v1 (`data-v1`) | 2216.37 | 8224.00 | -0.0224 |
| v2 (`data-v2`) | 2215.69 | 8186.54 | -0.0230 |

Модель немного превосходит baseline по MAE и RMSE, однако `R²` близок к нулю. Это означает, что в текущей конфигурации признаки слабо объясняют разброс количества репостов. Числа выше — результаты сохранённых прогонов.

Полный набор скалярных значений, включая число признаков и метрики baseline, записывается в `reports/metrics.json`. Для сравнения метрик двух Git-ревизий можно использовать:

```bash
dvc metrics diff data-v1 data-v2
```

## Смена версии данных

Версии данных связаны с Git-тегами и соответствующими `.dvc`-метафайлами. DVC хранит содержимое данных в своём кэше/remote, а Git фиксирует метаданные и состояние кода.

- **`data-v1`** — исходный датасет UCI, 39 644 строки.
- **`data-v2`** — к исходному набору добавлены 1 000 строк, полученных копированием строк с наибольшим `timedelta` и присвоением им новых значений `timedelta = max_td + 1 + i`. Размер версии — 40 644 строки.

Это искусственное изменение предназначено для демонстрации воспроизводимого переключения версий и пересчёта метрик; оно не является реальным поступлением новых статей. При воспроизведении следует учитывать, что добавленные строки — копии существующих наблюдений с изменённым временным признаком.

### Переключение между версиями

Сначала убедитесь, что рабочее дерево не содержит незакоммиченных изменений. Затем переключитесь на нужный Git-тег и синхронизируйте файлы данных:

```bash
# Перейти к исходной версии
git checkout data-v1
dvc checkout
dvc repro
cat reports/metrics.json

# Перейти к версии v2
git checkout data-v2
dvc checkout
dvc repro
cat reports/metrics.json
```

Чтобы вернуться к основной ветке:

```bash
git checkout main
dvc checkout
dvc repro
```

`git checkout` переключает код и DVC-метафайлы, а `dvc checkout` восстанавливает соответствующие версии файлов данных из локального DVC-кэша. Если нужных объектов нет локально, сначала выполните `dvc pull` при настроенном доступе к remote.

## Проверки качества

```bash
# Установить Git-хуки (один раз)
uv run pre-commit install

# Запустить проверки по всем файлам
uv run pre-commit run --all-files

# Запустить smoke-тесты
uv run pytest -q
```

В проекте используются проверки схемы данных, согласованности признаков обучающей и тестовой выборок, отсутствия пропусков/нечисловых признаков и порога `evaluate.min_r2`.

## Структура проекта

```text
.
├── src/
│   ├── schema.py       # схема и валидация исходных данных
│   ├── prepare.py      # валидация и временное разбиение
│   ├── featurize.py    # подготовка X и y
│   ├── train.py        # обучение модели
│   └── evaluate.py     # метрики модели и baseline
├── tests/
│   └── test_smoke.py   # smoke-тесты
├── data/
│   ├── external/       # исходный CSV и .dvc-метафайл
│   ├── processed/      # train/test после разбиения
│   └── features/       # подготовленные признаки и target
├── models/             # обученная модель
├── reports/
│   └── metrics.json    # итоговые метрики
├── params.yaml         # параметры стадий
├── dvc.yaml            # описание стадий пайплайна
├── dvc.lock            # фиксация входов/выходов стадий
├── pyproject.toml      # зависимости и конфигурация инструментов
├── uv.lock             # зафиксированные версии зависимостей
└── README.md
```


## ЛР2 — Эксперименты и реестр моделей

**Адрес эксперимента в DagsHub:** https://dagshub.com/IsamuYosida/lr1newspopularity.mlflow  
**Имя эксперимента:** `news-popularity`  
**Имя модели в реестре:** `news-popularity-regressor`

### Таблица запусков

| № | Конфигурация | R² | MAE | RMSE |
|---|---|---|---|---|
| 1 | hist_gb / iter=400 / depth=6 / lr=0.05 | 0.0012 | 2087.5 | 8128.6 |
| 2 | hist_gb / iter=800 / depth=6 / lr=0.02 | 0.0014 | 2083.0 | 8127.9 |
| 3 | hist_gb / iter=400 / depth=10 / lr=0.05 | -0.0000 | 2077.6 | 8133.5 |
| 4 | random_forest / n=300 / depth=20 / leaf=3 | 0.0034 | 2114.9 | 8119.5 |
| 5 | random_forest / n=500 / depth=30 / leaf=2 | 0.0047 | 2129.3 | 8114.4 |

**Вывод:** Наилучшие результаты показала конфигурация `random_forest / n=500 / depth=30 / leaf=2` 
(R²=0.0047). Увеличение числа итераций с меньшим learning rate 
даёт прибавку при сопоставимом времени. Линейная регрессия (Ridge) значительно 
уступает ансамблевым методам на этом датасете с нелинейными зависимостями.

### Текущее состояние реестра

| Алиас | Версия | R² |
|---|---|---|
| champion | 1 | 0.004667823282112238 |
| challenger | 2 | -0.17872309589707336 |

### Загрузка модели по алиасу

```python
import mlflow

model = mlflow.sklearn.load_model("models:/news-popularity-regressor@champion")
predictions = model.predict(X_test)
```

## ЛР3 — Тесты, валидация данных и CI

[![CI](https://github.com/IsamuYosida/lr1newspopularity/actions/workflows/ci.yml/badge.svg)](https://github.com/IsamuYosida/lr1newspopularity/actions/workflows/ci.yml)

Проект проверяет себя сам: ни один коммит не попадает в `main`, не пройдя линтер, тесты и валидацию данных, а метрики пайплайна видны прямо в pull request.

### Что проверяется и зачем

| Проверка | Где | Какую ошибку предотвращает |
|---|---|---|
| Схема данных (Pandera) | `src/schema.py`, начало этапа `prepare` | молчаливое обучение на испорченной выгрузке |
| Признаки и разбиение | `tests/test_featurize.py` | цель в признаках (R² ≈ 1 на утечке); тест «старее» обучения |
| Предсказание | `tests/test_predict.py` | перепутанный порядок колонок; забытый `expm1` |
| HTTP-интерфейс | `tests/test_api.py` | некорректный вход доходит до модели |
| Стиль | `ruff check`, `ruff format --check` | разный стиль, типичные ошибки |
| Воспроизводимость | `dvc status --quiet` до `dvc repro` | изменили код или параметры, но не закоммитили `dvc.lock` |

### Схема данных

`src/schema.py` описывает 59 признаков, `url` и целевую `shares`: тип, диапазон, обязательность, отсутствие пропусков. Проверка выполняется первой в `prepare`, с `lazy=True` — собираются все нарушения. Диапазоны заданы один раз и используются и схемой, и моделью запроса API. Пример на испорченных данных (`python -m src.schema файл.csv`):

```text
Нарушений схемы: 5 (показано 5)
schema_context            column                       check check_number  failure_case  index
        Column    n_tokens_title                not_nullable         None           NaN    100
        Column      num_keywords             in_range(0, 10)            0          25.0    250
        Column            LDA_00              in_range(0, 1)            0           1.7     10
        Column weekday_is_monday                isin([0, 1])            0           2.0      3
        Column            shares greater_than_or_equal_to(0)            0          -7.0     42
```

### Состав тестов

```text
tests/test_api.py::test_health
tests/test_api.py::test_predict_returns_one_number_per_record
tests/test_api.py::test_api_uses_the_same_code_path_as_batch_predict
tests/test_api.py::test_invalid_value_is_rejected_before_model
tests/test_api.py::test_binary_flag_must_be_zero_or_one
tests/test_api.py::test_missing_field_is_rejected
tests/test_api.py::test_empty_list_is_rejected
tests/test_api.py::test_untrained_model_gives_503
tests/test_api.py::test_real_model_end_to_end
tests/test_featurize.py::test_target_and_url_are_not_features
tests/test_featurize.py::test_build_features_keeps_original_frame_intact
tests/test_featurize.py::test_featurize_writes_aligned_matrices
tests/test_featurize.py::test_featurize_rejects_mismatched_train_and_test
tests/test_featurize.py::test_featurize_rejects_non_numeric_feature
tests/test_featurize.py::test_featurize_rejects_missing_values
tests/test_featurize.py::test_time_split_keeps_order
tests/test_featurize.py::test_time_split_keeps_equal_timedelta_together
tests/test_predict.py::test_columns_match_model_order
tests/test_predict.py::test_missing_feature_becomes_empty_column
tests/test_predict.py::test_extra_columns_are_dropped
tests/test_predict.py::test_to_shares_inverts_log1p_and_clips_negative
tests/test_predict.py::test_predict_frame_returns_non_negative_number_per_row
tests/test_schema.py::test_valid_frame_passes
tests/test_schema.py::test_binary_flag_out_of_range_is_rejected
tests/test_schema.py::test_share_of_words_out_of_range_is_rejected
tests/test_schema.py::test_negative_target_is_rejected
tests/test_schema.py::test_missing_value_is_rejected
tests/test_schema.py::test_missing_column_is_rejected
tests/test_schema.py::test_non_numeric_value_is_rejected
tests/test_schema.py::test_lazy_validation_collects_every_violation
tests/test_schema.py::test_features_schema_does_not_require_target
tests/test_schema.py::test_prepare_stops_on_invalid_data_before_writing
tests/test_smoke.py::test_src_modules_exist
tests/test_smoke.py::test_metrics_file_has_keys
```

Тесты не требуют ни данных, ни обученной модели (маленькая модель строится в фикстуре), поэтому проходят на чистой машине. Два теста работают с настоящими артефактами и пропускаются, если их нет; в CI они выполняются в задании `pipeline`.

### Непрерывная интеграция

Рабочий процесс [`ci.yml`](https://github.com/IsamuYosida/lr1newspopularity/actions/workflows/ci.yml) запускается на каждый pull request и на push в `main`.

- **`checks`** — окружение строго из `uv.lock`, `ruff check`, `ruff format --check`, `pytest`.
- **`pipeline`** — `dvc pull`, `dvc status --quiet`, `dvc repro`, тесты с настоящей моделью, метрики в сводке запуска и комментарием к pull request.

### Запуск локально

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
uv run dvc pull && uv run dvc status --quiet && uv run dvc repro
uv run uvicorn src.api:app --port 8000   # GET /health, POST /predict
```

### Что выяснилось по ходу работы

- `astral-sh/setup-uv` не имеет плавающего тега `@v10`; используется полный `v10.3.3`.
- `dvc status` без `--quiet` всегда возвращает 0 — как проверка бесполезен; с `--quiet` код 1 при расхождении.
- Строки `/data/external/*` + `!/data/external/*.dvc` в `.gitignore` скрывали `.dvc`-файл от DVC: `dvc push` и `dvc pull` молча пропускали сырой CSV. Теперь игнорируется только сам CSV.
- Код ЛР1–ЛР2 не проходил `ruff` (в том числе зависимость `numpy` без версии в `tracking.py`); исправлено.

### Результаты CI

### Опыт с намеренно сломанным тестом

В ветви `experiment/red-ci` в тесте `test_valid_frame_passes` ожидаемое число строк увеличено на единицу, и тест стал ложным. Результат:

- задание «Линтер и тесты» покраснело на шаге «Тесты»;
- задание «Пайплайн и метрики» не запустилось, потому что зависит от первого (`needs: checks`);
- слияние было заблокировано правилом защиты ветви `main` (обязательные проверки);
- починка — `git revert` сломанного коммита; после него CI снова зелёный и слияние разрешено.

# Ранжирование объявлений в поиске Авито

Переранжирование кандидатов внутри каждой выдачи `search_id`. Модель выдаёт один
скор на пару `search_id, item_id`; цель — поднять в топ-10 объявления с открытием
или контактом.

## Данные и метрика

- `dataset/train.csv` — 3 241 272 показа, дни 0–4, есть `target`.
- `dataset/test.csv.gz` — 979 632 пары, 29 368 выдач (есть и `test.csv`).
- `target`: 0 — нет действия, 1 — открытие, 3 — контакт.
- Метрика — средний NDCG@10 только по выдачам с действием. Вклад объявления на
  позиции `i`: `target / log2(i + 1)`, учитывается топ-10. При равном `score`
  выше идёт лексикографически меньший `item_id`.

## Временной сплит

- дни **0–2** — обучение;
- день **3** — выбор числа деревьев по NDCG@10;
- день **4** — локальная валидация.

Для сабмита финальная модель переобучается на всех днях **0–4** с фиксированным
числом деревьев — **50**.

## Три шага решения

### 1. CatBoostRegressor

`src/train_baseline.py` — точечная регрессия RMSE на табличных признаках.
Обучение на днях 0–3, валидация на дне 4, 600 деревьев. Локальный NDCG@10 —
**0.271574**.

### 2. Табличный YetiRank

`src/train_ranker.py` — CatBoostRanker с групповым лоссом:

```text
YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition
```

Сплит 0–2 → 3 → 4, бюджет 600 деревьев; на дне 3 выбирается лучшее число
деревьев (100). NDCG@10 на дне 4 — **0.277042**. Модель сохраняется в
`models/yetirank_tabular.cbm`, выбранное число деревьев — в
`models/yetirank_tabular_trees.txt`.

### 3. YetiRank + query/title

`src/train_ranker_text.py` добавляет два признака пары запрос–заголовок:

- `query_title_token_overlap` — доля уникальных токенов запроса, найденных в
  заголовке после нормализации;
- `query_title_char_tfidf_cos` — косинусное сходство символьного TF-IDF
  (3–5-граммы, 200k признаков, `min_df=3`).

Текст нормализуется: нижний регистр, `[скрыто]` и пунктуация заменяются
пробелами, поэтому `DSC-W310` и `DSC W310` дают одинаковые токены и общие
символьные n-граммы. Векторизатор обучается только на текстах обучающей части,
сходство считается побатчево на разреженных матрицах.

На дне 4 лучшим оказалось **50 деревьев**, локальный NDCG@10 — **0.293075**.
На Stepik этот сабмит дал **0.28846408** на 10 466 выдачах с действием.

## Запуск

```powershell
uv sync
cd src

# 1. Регрессор
python train_baseline.py

# 2. Табличный YetiRank
python train_ranker.py --iterations 600

# 3. Валидация текстовой модели на сплите 0-2 -> 3 -> 4
python train_ranker_text.py --iterations 200 --max-iterations 600
```

Финальная модель на всех днях 0–4 с 50 деревьями и `submission.csv`:

```powershell
cd src
python make_submission.py
```

Скрипт создаёт `submission.csv` в корне проекта и
`models/yetirank_text_final.cbm`, проверяет полноту пар, дубликаты и
конечность скоров.

Упаковка ответа для Stepik — из корня проекта:

```powershell
python pack_submission.py submission.csv --candidates dataset/test.csv.gz --output submission-top10.txt
```

Файл `dataset/dataset_2749850_3.txt` — это инструкция шага: ответом служит
содержимое `submission-top10.txt`.

## Результаты

| Шаг | Локальный NDCG@10, день 4 | Stepik |
|---|---:|---:|
| CatBoostRegressor, дни 0–3 | 0.271574 | — |
| Табличный YetiRank, 100 деревьев | 0.277042 | — |
| YetiRank + token_overlap + char TF-IDF, 50 деревьев | **0.293075** | **0.28846408** |

## Структура

```text
src/
  features.py            # табличные и текстовые признаки
  metrics.py             # NDCG@10 и NDCG@10 по выдачам
  train_baseline.py      # шаг 1: CatBoostRegressor
  train_ranker.py        # шаг 2: табличный YetiRank
  train_ranker_text.py   # шаг 3: валидация YetiRank + query/title
  make_submission.py     # финальное обучение 0-4 и submission.csv
pack_submission.py       # упаковка submission-top10.txt
dataset/                 # train.csv, test.csv.gz
```

`models/`, `submission.csv`, `submission-top10.txt` и `experiments/` — результаты
запусков, они не являются исходным кодом.

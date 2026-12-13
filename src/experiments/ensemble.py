"""Локальное сравнение ранговых ансамблей. Запуск: uv run python -m src.experiments.ensemble"""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.experiments.train_classifier import CACHE, KEYS, load_split
from src.features import CAT_FEATURES, E5_FEATURES, TEXT_FEATURES
from src.metrics import ndcg_at_10


OUTPUT = CACHE / "ensemble"
YETI = {
    "yetirank_tfidf": (TEXT_FEATURES, 50),
    "yetirank_e5": (E5_FEATURES, 200),
}
SAVED = ["classifier_tfidf", "classifier_e5", "lightgbm_tfidf", "lightgbm_e5"]
LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"


def train_yeti():
    train = load_split("train", E5_FEATURES)
    if not train["search_id"].is_monotonic_increasing:
        train = train.sort_values("search_id", kind="stable", ignore_index=True)
    groups = pd.factorize(train["search_id"], sort=False)[0]
    models = {}
    for name, (features, trees) in YETI.items():
        # Повторяем исходный прогон на 200 деревьев и берём выбранный на дне 3 срез.
        print(f"Обучаем {name}, используем первые {trees} деревьев", flush=True)
        model = CatBoostRanker(
            loss_function=LOSS,
            iterations=200,
            depth=6,
            learning_rate=0.1,
            random_seed=42,
            task_type="CPU",
            used_ram_limit="12gb",
            verbose=50,
            allow_writing_files=False,
        )
        pool = Pool(
            train[features],
            label=train["target"],
            group_id=groups,
            cat_features=CAT_FEATURES,
        )
        model.fit(pool)
        del pool
        model.shrink(ntree_end=trees)
        models[name] = model
    return models


def collect_predictions(split, models):
    frame = load_split(split, E5_FEATURES)
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{split}: проверь пропуски и дубликаты ключей")
    predictions = frame[[*KEYS, "target"]].copy()
    for name, (features, _) in YETI.items():
        predictions[name] = models[name].predict(frame[features])

    for name in SAVED:
        path = CACHE / name / f"{split}.parquet"
        scores = pd.read_parquet(path, columns=[*KEYS, "score"])
        if len(scores) != len(predictions):
            raise ValueError(f"{path}: число строк отличается от {split}.parquet")
        # Порядок строк в сохранённых прогнозах может отличаться.
        predictions = predictions.merge(
            scores.rename(columns={"score": name}),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        if not np.isfinite(predictions[name].to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{path}: есть пропуски, несовпадения ключей или бесконечные скоры")
    return predictions


def rank_scores(frame):
    # Большее значение соответствует более высокому месту. Равные скоры делят ранг.
    return frame.groupby("search_id", sort=False)[[*YETI, *SAVED]].rank(method="average")


def weight_grid():
    # Доли в процентах. Два варианта каждой вспомогательной модели делят её вес поровну.
    for classifier in (0, 20, 40):
        for lightgbm in (0, 10):
            yeti = 100 - classifier - lightgbm
            for tfidf in (0, yeti, yeti // 2):
                yield {
                    "yetirank_tfidf": tfidf,
                    "yetirank_e5": yeti - tfidf,
                    "classifier_tfidf": classifier // 2,
                    "classifier_e5": classifier // 2,
                    "lightgbm_tfidf": lightgbm // 2,
                    "lightgbm_e5": lightgbm // 2,
                }


def blend(ranks, weights):
    return sum(ranks[name] * weight for name, weight in weights.items() if weight)


def choose_weights(select):
    # Целиком исключаем выдачи без действий только при оценке.
    active = select.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    ranks = rank_scores(select.loc[active])
    evaluation = select.loc[active, [*KEYS, "target"]].copy()
    results = []
    for weights in weight_grid():
        evaluation["score"] = blend(ranks, weights)
        score = ndcg_at_10(evaluation, "score")
        results.append({"ndcg": score, **weights})

    table = pd.DataFrame(results).sort_values("ndcg", ascending=False, kind="stable")
    table.to_csv(OUTPUT / "weights_day3.csv", index=False)
    print("\nДень 3 | лучшие варианты, веса в процентах")
    print(table.head(5).to_string(index=False))
    best = table.iloc[0]
    return {name: int(best[name]) for name in ranks.columns}


def main():
    for name in SAVED:
        for split in ("select", "valid"):
            path = CACHE / name / f"{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Сначала сохрани прогнозы модели {name}: {path}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = train_yeti()
    select = collect_predictions("select", models)
    weights = choose_weights(select)
    print("Выбраны веса (%)", weights, flush=True)

    # День 4 открываем после фиксации весов.
    valid = collect_predictions("valid", models)
    results = {}
    for split, frame in (("select", select), ("valid", valid)):
        frame["score"] = blend(rank_scores(frame), weights)
        frame.drop(columns="target").to_parquet(OUTPUT / f"{split}.parquet", index=False)
        results[split] = {
            name: ndcg_at_10(frame[[*KEYS, "target", name]], name)
            for name in [*YETI, *SAVED, "score"]
        }

    summary = pd.DataFrame(results).rename(index={"score": "selected"})
    summary.to_csv(OUTPUT / "summary.csv", index_label="model")
    print("\nNDCG@10 | select = день 3, valid = день 4")
    print(summary.to_string(float_format="{:.6f}".format))
    for name in YETI:
        delta = summary.loc["selected", "valid"] - summary.loc[name, "valid"]
        print(f"День 4 | разница с {name}: {delta:+.6f}")
    (OUTPUT / "weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
    print(f"Веса и локальные прогнозы: {OUTPUT}")


if __name__ == "__main__":
    main()
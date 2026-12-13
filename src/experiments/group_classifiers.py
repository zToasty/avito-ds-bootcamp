import json
from itertools import product

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.experiments.blend_yetirank import bootstrap
from src.experiments.ensemble import blend
from src.experiments.group_features import GROUP_FEATURES, MODEL_FEATURES, load_data
from src.experiments.train_classifier import CACHE, KEYS, TREE_GRID
from src.features import CAT_FEATURES, TEXT_FEATURES
from src.metrics import ndcg_at_10_per_query


OUTPUT = CACHE / "group_classifiers"
FEATURES = {
    "tfidf_group": TEXT_FEATURES + [f for f in GROUP_FEATURES if f != "e5_rank"],
    "e5_group": MODEL_FEATURES,
}
OLD = ["classifier_tfidf", "classifier_e5"]


def weights(tfidf, e5):
    return {
        "yetirank_e5": 10, "yeti_group": 50,
        "classifier_tfidf": 20 - tfidf, "tfidf_group": tfidf,
        "classifier_e5": 20 - e5, "e5_group": e5,
    }


def train_models():
    train = load_data("train")
    labels = train["target"].gt(0).astype("int8")
    models = {}
    for name, features in FEATURES.items():
        print(f"Обучаем {name}, признаков {len(features)}", flush=True)
        pool = Pool(train[features], label=labels, cat_features=CAT_FEATURES)
        # Точно повторяем бюджет Stage 3 и его срез на 50 деревьях.
        model = CatBoostClassifier(
            loss_function="Logloss", iterations=max(TREE_GRID), depth=6,
            learning_rate=0.1, random_seed=42, task_type="CPU",
            used_ram_limit="12gb", allow_writing_files=False, verbose=50,
        )
        model.fit(pool)
        del pool
        model.shrink(ntree_end=50)
        model.save_model(str(OUTPUT / f"{name}.cbm"))
        models[name] = model
    return models


def predict(split, models):
    data = load_data(split)
    frame = data[[*KEYS, "target"]].copy()
    for name, features in FEATURES.items():
        frame[name] = models[name].predict_proba(data[features])[:, 1]
    del data

    for folder, columns in (
        ("ensemble", ["yetirank_e5", *OLD]),
        ("group_features", ["yeti_group"]),
        ("blend_yetirank", ["score"]),
    ):
        path = CACHE / folder / f"{split}.parquet"
        saved = pd.read_parquet(path, columns=[*KEYS, *columns])
        if len(saved) != len(frame):
            raise ValueError(f"Число строк в {path} не совпадает с {split}")
        frame = frame.merge(saved, on=KEYS, how="left", validate="one_to_one")

    columns = list(weights(0, 0))
    if not np.isfinite(frame[[*columns, "score"]].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"Проверь ключи и пропуски в прогнозах {split}")
    ranks = frame.groupby("search_id", sort=False)[columns].rank(method="average")
    if not np.array_equal(blend(ranks, weights(0, 0)), frame["score"]):
        raise ValueError(f"Кеш {split} не воспроизводит Stage 4.1 с весами 10/50/20/20")
    return frame, ranks


def evaluate(frame, ranks, candidates):
    # Оставляем все позиции в выдачах с действием.
    active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    data = frame.loc[active, [*KEYS, "target", *OLD, *FEATURES]].copy()
    ranks = ranks.loc[active]
    scores = {}
    for col in [*OLD, *FEATURES]:
        scores[col] = ndcg_at_10_per_query(data, col)
    for pair in dict.fromkeys(candidates):
        data["mixed"] = blend(ranks, weights(*pair))
        scores[pair] = ndcg_at_10_per_query(data, "mixed")
    return scores


def save_predictions(split, frame, ranks, best):
    result = frame[[*KEYS, *FEATURES]].copy()
    result["score"] = blend(ranks, weights(*best))
    result.to_parquet(OUTPUT / f"{split}.parquet", index=False)


def main():
    for split in ("select", "valid"):
        for folder in ("", "ensemble", "group_features", "blend_yetirank"):
            path = CACHE / folder / f"{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Для сравнения со Stage 4.1 нужен {path}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = train_models()
    frame, ranks = predict("select", models)
    pairs = list(product((0, 10, 20), repeat=2))
    select = evaluate(frame, ranks, pairs)
    # При точном равенстве с исходным ансамблем оставляем исходный.
    best = max(pairs, key=lambda pair: select[pair].mean())
    grid = pd.DataFrame([
        {**weights(*pair), "ndcg": select[pair].mean()} for pair in pairs
    ]).sort_values("ndcg", ascending=False, kind="stable")
    print("\nДень 3 | веса в процентах")
    print(grid.to_string(index=False, float_format="{:.6f}".format))
    print("Выбрано на дне 3:", weights(*best), flush=True)
    grid.to_csv(OUTPUT / "weights_day3.csv", index=False)
    (OUTPUT / "weights.json").write_text(json.dumps(weights(*best), indent=2), encoding="utf-8")
    save_predictions("select", frame, ranks, best)
    del frame, ranks

    frame, ranks = predict("valid", models)
    valid = evaluate(frame, ranks, [(0, 0), (20, 20), best])
    save_predictions("valid", frame, ranks, best)
    comparisons = [
        ("TF-IDF", "classifier_tfidf", "tfidf_group"),
        ("E5", "classifier_e5", "e5_group"),
        ("Both new", (0, 0), (20, 20)),
        ("Selected", (0, 0), best),
    ]
    rows = []
    for name, old, new in comparisons:
        delta = valid[new] - valid[old]
        low, high = bootstrap(delta.to_numpy())
        rows.append({
            "model": name, "select_old": select[old].mean(), "select_new": select[new].mean(),
            "valid_old": valid[old].mean(), "valid_new": valid[new].mean(),
            "delta_valid": delta.mean(), "ci_low": low, "ci_high": high,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    print("\nNDCG@10 | классификаторы против своих прежних версий, ансамбли против Stage 4.1")
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    print(f"Результаты сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()

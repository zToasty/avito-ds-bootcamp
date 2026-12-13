"""Локальная проверка LambdaRank на тех же сплитах, что и CatBoostClassifier."""

import argparse

from lightgbm import LGBMRanker

from src.experiments.train_classifier import CACHE, KEYS, TREE_GRID, load_split
from src.features import CAT_FEATURES, E5_FEATURES, TEXT_FEATURES
from src.metrics import ndcg_at_10


def load_rank_data(name, features):
    frame = load_split(name, features)
    if frame[KEYS].isna().any().any() or not frame["target"].isin([0, 1, 3]).all():
        raise ValueError(f"{name}: проверь ключи и метки 0/1/3 в кеше")
    for column in CAT_FEATURES:
        # LightGBM сохраняет категории train и сопоставляет их при predict.
        frame[column] = frame[column].astype("category")
    return frame


def train_ranker(features):
    train = load_rank_data("train", features)
    if not train["search_id"].is_monotonic_increasing:
        train = train.sort_values("search_id", kind="stable", ignore_index=True)

    # Каждая группа занимает подряд ровно group_sizes[i] строк.
    group_sizes = train.groupby("search_id", sort=False, observed=True).size().to_numpy()
    model = LGBMRanker(
        objective="lambdarank",
        label_gain=[0, 1, 2, 3],  # Индекс равен target. Контакт даёт 3.
        lambdarank_truncation_level=13,
        n_estimators=max(TREE_GRID),
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        train[features],
        train["target"].astype("int32"),
        group=group_sizes,
        categorical_feature=CAT_FEATURES,
    )
    return model


def choose_trees(model, select, features):
    inputs = select[features]
    evaluation = select[[*KEYS, "target"]].copy()
    # Метрика проекта учитывает item_id при равенстве скоров и пропускает
    # выдачи без действий. Число деревьев подбираем только на дне 3.
    scores = {}
    for trees in TREE_GRID:
        trees = min(trees, model.n_estimators_)
        evaluation["score"] = model.predict(inputs, num_iteration=trees)
        scores[trees] = ndcg_at_10(evaluation, "score")
        print(f"День 3 | деревьев {trees:3d} | NDCG@10 {scores[trees]:.6f}", flush=True)
        if trees == model.n_estimators_:
            break
    return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=("tfidf", "e5"), default="e5")
    args = parser.parse_args()
    features = E5_FEATURES if args.features == "e5" else TEXT_FEATURES
    print(f"LightGBM | LambdaRank | {args.features}", flush=True)

    model = train_ranker(features)
    select = load_rank_data("select", features)
    trees = choose_trees(model, select, features)
    print(f"Выбрано деревьев: {trees}")

    output = CACHE / f"lightgbm_{args.features}"
    output.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(output / "model.txt"), num_iteration=trees)
    select["score"] = model.predict(select[features], num_iteration=trees)
    select[[*KEYS, "score"]].to_parquet(output / "select.parquet", index=False)
    del select

    valid = load_rank_data("valid", features)
    valid["score"] = model.predict(valid[features], num_iteration=trees)
    valid[[*KEYS, "score"]].to_parquet(output / "valid.parquet", index=False)
    baseline = ndcg_at_10(valid[[*KEYS, "target", "pctr"]], "pctr")
    score = ndcg_at_10(valid[[*KEYS, "target", "score"]], "score")
    print("\nNDCG@10 на дне 4")
    print(f"pctr                 {baseline:.6f}")
    print(f"LightGBM LambdaRank  {score:.6f}")
    print(f"Разница с pctr       {score - baseline:+.6f}")
    print(f"Модель и прогнозы: {output}")


if __name__ == "__main__":
    main()
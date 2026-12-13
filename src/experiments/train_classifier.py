"""Запуск из корня проекта: uv run python -m src.experiments.train_classifier"""

import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.features import CAT_FEATURES, E5_FEATURES, TEXT_FEATURES
from src.metrics import ndcg_at_10


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "dataset" / "processed"
KEYS = ["search_id", "item_id"]
TREE_GRID = (25, 50, 100, 150, 200, 300, 400)


def load_split(name, features):
    path = CACHE / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет {path}. Сначала запусти uv run python -m src.experiments.prepare_features"
        )

    frame = pd.read_parquet(path, columns=[*KEYS, "target", *features])
    for column in CAT_FEATURES:
        frame[column] = frame[column].astype("string").fillna("__missing__").astype(str)

    print(f"{name}: {len(frame):,} строк, {frame['search_id'].nunique():,} выдач", flush=True)
    return frame


def train_classifier(features):
    train = load_split("train", features)
    # В обучение входят все показы, включая выдачи без действий.
    labels = train["target"].gt(0).astype("int8")
    pool = Pool(train[features], label=labels, cat_features=CAT_FEATURES)
    del train, labels

    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=max(TREE_GRID),
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        task_type="CPU",
        used_ram_limit="12gb",
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(pool)
    return model


def choose_trees(model, select, features):
    pool = Pool(select[features], cat_features=CAT_FEATURES)
    # Для NDCG сохраняем исходные веса 0/1/3.
    evaluation = select[[*KEYS, "target"]].copy()
    scores = {}
    for trees in TREE_GRID:
        evaluation["score"] = model.predict_proba(pool, ntree_end=trees)[:, 1]
        scores[trees] = ndcg_at_10(evaluation, "score")
        print(f"День 3 | деревьев {trees:3d} | NDCG@10 {scores[trees]:.6f}", flush=True)

    return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=("tfidf", "e5"), default="e5")
    args = parser.parse_args()
    features = E5_FEATURES if args.features == "e5" else TEXT_FEATURES
    print(f"CatBoostClassifier | Logloss | {args.features}", flush=True)

    model = train_classifier(features)
    select = load_split("select", features)
    best_trees = choose_trees(model, select, features)
    model.shrink(ntree_end=best_trees)
    print(f"Выбрано деревьев: {best_trees}")

    output = CACHE / f"classifier_{args.features}"
    output.mkdir(parents=True, exist_ok=True)
    # Это модель для локальной проверки, обученная на днях 0–2.
    model.save_model(str(output / "model.cbm"))
    select["score"] = model.predict_proba(select[features])[:, 1]
    select[[*KEYS, "score"]].to_parquet(output / "select.parquet", index=False)
    del select

    valid = load_split("valid", features)
    valid["score"] = model.predict_proba(valid[features])[:, 1]
    valid[[*KEYS, "score"]].to_parquet(output / "valid.parquet", index=False)

    baseline = ndcg_at_10(valid[[*KEYS, "target", "pctr"]], "pctr")
    score = ndcg_at_10(valid[[*KEYS, "target", "score"]], "score")
    print("\nNDCG@10 на дне 4")
    print(f"pctr                 {baseline:.6f}")
    print(f"CatBoostClassifier   {score:.6f}")
    print(f"Разница с pctr       {score - baseline:+.6f}")
    print(f"Модель и прогнозы: {output}")


if __name__ == "__main__":
    main()
"""Stage 4."""

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.experiments.ensemble import LOSS, YETI, blend
from src.experiments.train_classifier import CACHE, KEYS, load_split
from src.features import CAT_FEATURES, E5_FEATURES
from src.metrics import ndcg_at_10_per_query


OUTPUT = CACHE / "group_features"
WEIGHTS = {"yetirank_e5": 60, "classifier_tfidf": 20, "classifier_e5": 20}
RANKS = {
    "pctr": "pctr_rank",
    "embedding_cosine": "e5_rank",
    "query_title_char_tfidf_cos": "tfidf_rank",
}
GROUP_FEATURES = [*RANKS.values(), "pctr_minus_mean", "price_vs_search_median"]
MODEL_FEATURES = [*E5_FEATURES, *GROUP_FEATURES]


def add_group_features(frame):
    """На входе полные выдачи одного сплита. Порядок строк сохраняется."""
    groups = frame.groupby("search_id", sort=False)
    for source, feature in RANKS.items():
        # Лучшее значение получает место 1. При равенстве делим места поровну.
        rank = groups[source].rank(ascending=False, method="average", na_option="keep")
        frame[feature] = rank.astype("float32")

    frame["pctr_minus_mean"] = (
        frame["pctr"] - groups["pctr"].transform("mean")
    ).astype("float32")
    median = groups["price"].transform("median")
    frame["price_vs_search_median"] = (frame["price"] / median.where(median > 0)).astype("float32")
    return frame


def load_data(split):
    frame = load_split(split, E5_FEATURES)
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{split} содержит пустые или повторяющиеся пары search_id, item_id")
    if not frame["search_id"].is_monotonic_increasing:
        frame = frame.sort_values("search_id", kind="stable", ignore_index=True)
    return add_group_features(frame)


def train_ranker():
    train = load_data("train")
    pool = Pool(
        train[MODEL_FEATURES],
        label=train["target"],
        group_id=pd.factorize(train["search_id"], sort=False)[0],
        cat_features=CAT_FEATURES,
    )
    del train
    model = CatBoostRanker(
        loss_function=LOSS,
        iterations=YETI["yetirank_e5"][1],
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


def predict(split, model):
    data = load_data(split)
    frame = data[[*KEYS, "target"]].copy()
    frame["yeti_group"] = model.predict(data[MODEL_FEATURES])
    del data

    path = CACHE / "ensemble" / f"{split}.parquet"
    previous = pd.read_parquet(path, columns=[*KEYS, *WEIGHTS, "score"])
    if len(previous) != len(frame):
        raise ValueError(f"Число строк в {path} не совпадает с {split}")
    frame = frame.merge(previous, on=KEYS, how="left", validate="one_to_one")
    columns = [*WEIGHTS, "yeti_group", "score"]
    if not np.isfinite(frame[columns].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"Проверь ключи и числовые прогнозы для {split}")

    ranks = frame.groupby("search_id", sort=False)[[*WEIGHTS, "yeti_group"]].rank(method="average")
    if not np.array_equal(blend(ranks, WEIGHTS), frame["score"]):
        raise ValueError(f"Скор в {path} не соответствует ансамблю 60/20/20 из Stage 3")
    ranks["yetirank_e5"] = ranks["yeti_group"]
    frame["score_group"] = blend(ranks, WEIGHTS)
    return frame


def compare(frame, split, name, old, new):
    before = ndcg_at_10_per_query(frame, old)
    after = ndcg_at_10_per_query(frame, new)
    delta = (after - before).to_numpy()
    rng = np.random.default_rng(42)
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "split": split, "model": name, "stage3": before.mean(), "stage4": after.mean(),
        "delta": delta.mean(), "ci_low": low, "ci_high": high,
    }


def main():
    for split in ("select", "valid"):
        path = CACHE / "ensemble" / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Нет {path}. Сначала запусти uv run python -m src.experiments.ensemble")

    print("Новые признаки:", ", ".join(GROUP_FEATURES), flush=True)
    model = train_ranker()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model.save_model(str(OUTPUT / "yetirank_group.cbm"))
    results = []
    for split in ("select", "valid"):
        frame = predict(split, model)
        frame[[*KEYS, "yeti_group", "score_group"]].to_parquet(OUTPUT / f"{split}.parquet", index=False)
        active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)
        evaluation = frame.loc[active]
        results.append(compare(evaluation, split, "YetiRank", "yetirank_e5", "yeti_group"))
        results.append(compare(evaluation, split, "Ensemble", "score", "score_group"))

    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    print("\nNDCG@10 и 95% интервал для разницы (парный bootstrap по выдачам)")
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    print(f"Модель, прогнозы и метрики сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()

"""Stage 6."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.experiments.blend_yetirank import bootstrap, weights
from src.experiments.ensemble import LOSS, blend
from src.experiments.group_features import MODEL_FEATURES, load_data
from src.experiments.train_classifier import CACHE, KEYS
from src.features import CAT_FEATURES
from src.metrics import ndcg_at_10_per_query


OUTPUT = CACHE / "number_features"
NUMERIC = ["query_num_count", "title_num_count", "num_overlap", "num_recall", "all_nums_match"]
FEATURES = [*MODEL_FEATURES, *NUMERIC]
PATTERN = re.compile(r"[0-9]+(?:[.,][0-9]+)?")


def numbers(text):
    # Сохраняем ведущие нули в моделях и артикулах. 6,5 и 6.5 считаем равными.
    if not isinstance(text, str):
        return set()
    return {value.replace(",", ".") for value in PATTERN.findall(text)}


@lru_cache(maxsize=4096)
def query_numbers(query):
    return numbers(query)


def match(query, title):
    q = query_numbers(query) if isinstance(query, str) else set()
    t = numbers(title)
    common = len(q & t)
    # Отсутствие чисел в запросе отличается от полного несовпадения.
    if not q:
        return 0, len(t), 0, np.nan, np.nan
    return len(q), len(t), common, common / len(q), float(common == len(q))


def load(split):
    frame = load_data(split)
    text = pd.read_parquet(CACHE / f"{split}.parquet", columns=[*KEYS, "query", "title"])
    values = np.empty((len(text), len(NUMERIC)), dtype=np.float32)
    for i, (query, title) in enumerate(zip(text["query"], text["title"])):
        values[i] = match(query, title)
    extra = text[KEYS].copy()
    extra[NUMERIC] = values
    return frame.merge(extra, on=KEYS, how="left", sort=False, validate="one_to_one")


def train():
    data = load("train")
    pool = Pool(data[FEATURES], label=data["target"], cat_features=CAT_FEATURES,
                group_id=pd.factorize(data["search_id"], sort=False)[0])
    del data
    model = CatBoostRanker(
        loss_function=LOSS, iterations=200, depth=6, learning_rate=0.1, random_seed=42,
        task_type="CPU", used_ram_limit="12gb", verbose=50, allow_writing_files=False,
    )
    model.fit(pool)
    return model


def evaluate(model, split):
    data = load(split)
    frame = data[[*KEYS, "target", "query_num_count"]].copy()
    frame["yeti_numbers"] = model.predict(data[FEATURES])
    del data
    for folder, cols in (
        ("ensemble", ["yetirank_e5", "classifier_tfidf", "classifier_e5"]),
        ("group_features", ["yeti_group"]),
        ("blend_yetirank", ["score"]),
    ):
        path = CACHE / folder / f"{split}.parquet"
        saved = pd.read_parquet(path, columns=[*KEYS, *cols])
        if len(saved) != len(frame):
            raise ValueError(f"Число строк в {path} не совпадает с {split}")
        frame = frame.merge(saved, on=KEYS, how="left", validate="one_to_one")

    # Меняем только YetiRank с групповыми признаками, его вес остаётся 50%.
    config = weights(10)
    cols = [*config, "yeti_numbers"]
    if not np.isfinite(frame[[*cols, "score"]].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"Проверь ключи и прогнозы {split}")
    ranks = frame.groupby("search_id", sort=False)[cols].rank(method="average")
    if not np.array_equal(blend(ranks, config), frame["score"]):
        raise ValueError("Ожидался кеш Stage 4.1 с весами 10/50/20/20")
    ranks["yeti_group"] = ranks["yeti_numbers"]
    frame["score_numbers"] = blend(ranks, config)
    frame[[*KEYS, "yeti_numbers", "score_numbers"]].to_parquet(OUTPUT / f"{split}.parquet", index=False)

    # В каждом срезе остаются полные выдачи, включая все нерелевантные позиции.
    active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    frame = frame.loc[active]
    has_numbers = frame.groupby("search_id")["query_num_count"].max().gt(0)
    rows = []
    for name, old, new in (("YetiRank", "yeti_group", "yeti_numbers"),
                           ("Ensemble", "score", "score_numbers")):
        before = ndcg_at_10_per_query(frame, old)
        after = ndcg_at_10_per_query(frame, new)
        for label, ids in (("all", before.index), ("numbers", has_numbers[has_numbers].index),
                           ("no_numbers", has_numbers[~has_numbers].index)):
            if not len(ids):
                continue
            delta = after.loc[ids] - before.loc[ids]
            low, high = bootstrap(delta.to_numpy())
            rows.append(dict(split=split, model=name, subset=label, searches=len(ids),
                             stage41=before.loc[ids].mean(), stage6=after.loc[ids].mean(),
                             delta=delta.mean(), ci_low=low, ci_high=high))
    return rows


def main():
    for split in ("select", "valid"):
        for folder in ("", "ensemble", "group_features", "blend_yetirank"):
            path = CACHE / folder / f"{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(path)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = train()
    model.save_model(str(OUTPUT / "yetirank_numbers.cbm"))
    results = evaluate(model, "select") + evaluate(model, "valid")
    table = pd.DataFrame(results)
    table.to_csv(OUTPUT / "summary.csv", index=False)
    print("\nNDCG@10 по выдачам с действием и 95% интервал разницы")
    print(table.to_string(index=False, float_format="{:.6f}".format))
    print(f"Модель, прогнозы и метрики сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()

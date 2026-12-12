"""Шаг 2: табличный YetiRank на временном сплите 0-2 -> 3 -> 4."""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from features import CAT_FEATURES, FEATURES
from metrics import ndcg_at_10

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "dataset" / "train.csv"
MODEL_PATH = ROOT / "models" / "yetirank_tabular.cbm"
TREES_PATH = ROOT / "models" / "yetirank_tabular_trees.txt"
LOG_PATH = ROOT / "experiments" / "ranker_runs.csv"

TRAIN_DAYS = (0, 1, 2)
SELECT_DAY = 3
VALID_DAY = 4

# NDCG-режим с top=10, линейным gain и знаменателем log2(i + 1), как в metrics.py.
YETIRANK_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"

BASE_PARAMS = dict(
    iterations=600,
    depth=6,
    learning_rate=0.1,
    random_seed=42,
    thread_count=-1,
    verbose=100,
    allow_writing_files=False,
    used_ram_limit="12gb",
)


def load_data(limit_groups: int | None, with_text: bool = False):
    usecols = [*FEATURES, "day", "target", "search_id", "item_id"]
    dtypes = {
        "search_id": "string",
        "item_id": "string",
        "category": "string",
        "location_id": "string",
    }
    if with_text:
        usecols += ["query", "title"]
        dtypes.update({"query": "string", "title": "string"})
    data = pd.read_csv(TRAIN_PATH, usecols=usecols, dtype=dtypes)
    for column in CAT_FEATURES:
        data[column] = data[column].fillna("__missing__").astype(str)


    splits = {
        "train": data.loc[data["day"].isin(TRAIN_DAYS)],
        "select": data.loc[data["day"].eq(SELECT_DAY)],
        "valid": data.loc[data["day"].eq(VALID_DAY)],
    }
    del data
    if limit_groups is not None:
        for name, frame in splits.items():
            keep = frame["search_id"].drop_duplicates().sort_values().head(limit_groups)
            splits[name] = frame.loc[frame["search_id"].isin(keep)]
    return splits


def sort_by_search_id(frame: pd.DataFrame) -> None:
    """Отсортировать фрейм на месте, не создавая вторую копию на ~2M строк."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        frame.sort_values("search_id", inplace=True, kind="stable")


def ranker_pool(frame: pd.DataFrame, features: list[str] = FEATURES) -> Pool:
    """Pool с group_id; строки сортируются по search_id, чтобы groups шли подряд."""
    sort_by_search_id(frame)
    groups = pd.factorize(frame["search_id"], sort=True)[0].astype("int32")
    assert np.all(np.diff(groups) >= 0), "group_id должен быть неубывающим"
    return Pool(
        frame[features],
        label=frame["target"].to_numpy(),
        group_id=groups,
        cat_features=CAT_FEATURES,
    )


def ndcg_on(frame: pd.DataFrame, scores: np.ndarray) -> float:
    evaluation = frame[["search_id", "item_id", "target"]].copy()
    evaluation["score"] = scores
    return ndcg_at_10(evaluation, "score")


def tree_grid(iterations: int, step: int) -> list[int]:
    grid = list(range(step, iterations + 1, step))
    if not grid or grid[-1] != iterations:
        grid.append(iterations)
    return grid


def choose_trees(model, frame: pd.DataFrame, iterations: int, step: int,
                 features: list[str] = FEATURES) -> tuple[int, float]:
    best_trees, best_score = iterations, -np.inf
    for trees in tree_grid(iterations, step):
        score = ndcg_on(frame, model.predict(frame[features], ntree_end=trees))
        print(f"    деревьев={trees:4d}  NDCG@10 дня {SELECT_DAY}={score:.6f}", flush=True)
        if score > best_score:
            best_trees, best_score = trees, score
    return best_trees, best_score


def log_run(row: dict):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = not LOG_PATH.exists()
    pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", header=header, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=BASE_PARAMS["iterations"])
    parser.add_argument("--grid-step", type=int, default=50)
    parser.add_argument("--limit-groups", type=int, default=None,
                        help="Ограничить число выдач на день (для быстрой проверки)")
    args = parser.parse_args()

    splits = load_data(args.limit_groups)

    train, select, valid = splits.pop("train"), splits.pop("select"), splits.pop("valid")
    del splits
    print(f"train: {train.shape}, выдач {train['search_id'].nunique():,}", flush=True)
    print(f"select (день {SELECT_DAY}): {select.shape}, выдач {select['search_id'].nunique():,}", flush=True)
    print(f"valid (день {VALID_DAY}): {valid.shape}, выдач {valid['search_id'].nunique():,}", flush=True)

    pctr_score = ndcg_on(valid, valid["pctr"].to_numpy())
    print(f"pctr — NDCG@10 дня {VALID_DAY}: {pctr_score:.6f}\n", flush=True)

    model = CatBoostRanker(
        loss_function=YETIRANK_LOSS,
        **{**BASE_PARAMS, "iterations": args.iterations},
    )
    pool = ranker_pool(train)
    del train
    model.fit(pool)

    best_trees, select_score = choose_trees(model, select, args.iterations, args.grid_step)
    valid_score = ndcg_on(valid, model.predict(valid[FEATURES], ntree_end=best_trees))
    delta = valid_score - pctr_score
    print(f"yetiRank: деревьев={best_trees}, NDCG@10 дня {SELECT_DAY}={select_score:.6f}, "
          f"NDCG@10 дня {VALID_DAY}={valid_score:.6f}, к pctr {delta:+.6f}\n", flush=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    TREES_PATH.write_text(str(best_trees), encoding="ascii")
    print(f"Модель: {MODEL_PATH} (выбрано {best_trees} деревьев)", flush=True)

    log_run({
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "model": "yetirank",
        "loss": YETIRANK_LOSS,
        "features": "tabular",
        "iterations": args.iterations,
        "selected_trees": best_trees,
        "select_ndcg": round(select_score, 6),
        "valid_ndcg": round(valid_score, 6),
        "pctr_ndcg": round(pctr_score, 6),
        "delta_pctr": round(delta, 6),
    })
    print(f"Журнал: {LOG_PATH}", flush=True)


if __name__ == "__main__":
    main()

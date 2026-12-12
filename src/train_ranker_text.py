"""Шаг 3: YetiRank + token_overlap и символьный TF-IDF cosine."""
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from features import FEATURES, TEXT_FEATURES, add_text_features, fit_vectorizer
from metrics import ndcg_at_10_per_query
from train_ranker import (
    BASE_PARAMS,
    LOG_PATH,
    SELECT_DAY,
    VALID_DAY,
    YETIRANK_LOSS,
    load_data,
    log_run,
    ranker_pool,
    tree_grid,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yetirank_tabular.cbm"
TREES_PATH = ROOT / "models" / "yetirank_tabular_trees.txt"
TEXT_MODEL_PATH = ROOT / "models" / "yetirank_text.cbm"


def per_query_ndcg(frame: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    evaluation = frame[["search_id", "item_id", "target"]].copy()
    evaluation["score"] = scores
    return ndcg_at_10_per_query(evaluation, "score")


def choose_trees(model, frame: pd.DataFrame, iterations: int, step: int) -> tuple[int, float]:
    best_trees, best_score = iterations, -np.inf
    for trees in tree_grid(iterations, step):
        scores = model.predict(frame[TEXT_FEATURES], ntree_end=trees)
        score = per_query_ndcg(frame, scores).mean()
        print(f"  деревьев={trees:4d}  NDCG@10 дня {SELECT_DAY}={score:.6f}", flush=True)
        if score > best_score:
            best_trees, best_score = trees, score
    return best_trees, best_score


def train_and_select(pool, select: pd.DataFrame, iterations: int, step: int):
    model = CatBoostRanker(loss_function=YETIRANK_LOSS, **{**BASE_PARAMS, "iterations": iterations})
    model.fit(pool)
    best_trees, select_score = choose_trees(model, select, iterations, step)
    return model, best_trees, select_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--max-iterations", type=int, default=600)
    parser.add_argument("--grid-step", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--limit-groups", type=int, default=None,
                        help="Ограничить число выдач на день (для быстрой проверки)")
    args = parser.parse_args()

    splits = load_data(args.limit_groups, with_text=True)
    train, select, valid = splits.pop("train"), splits.pop("select"), splits.pop("valid")
    del splits

    print(f"train: {train.shape}, выдач {train['search_id'].nunique():,}", flush=True)
    print(f"select (день {SELECT_DAY}): {select.shape}", flush=True)
    print(f"valid (день {VALID_DAY}): {valid.shape}", flush=True)

    vectorizer = fit_vectorizer(train)
    for name, frame in [("train", train), ("select", select), ("valid", valid)]:
        print(f"=== признаки {name} ===", flush=True)
        add_text_features(frame, vectorizer, args.batch_size)
    del vectorizer
    gc.collect()

    print(valid[["query_title_token_overlap", "query_title_char_tfidf_cos"]].describe().to_string(),
          flush=True)

    # Текст больше не нужен: освобождаем память до обучения.
    for frame in (train, select, valid):
        del frame["query"]
        del frame["title"]

    train_pool = ranker_pool(train, TEXT_FEATURES)
    del train
    gc.collect()

    print("\n=== YetiRank + query/title ===", flush=True)
    model, best_trees, select_score = train_and_select(
        train_pool, select, args.iterations, args.grid_step
    )
    budget = args.iterations
    if best_trees == args.iterations and args.iterations < args.max_iterations:
        print(f"Лучший результат на границе {args.iterations}; продлеваю до {args.max_iterations}",
              flush=True)
        del model
        gc.collect()
        model, best_trees, select_score = train_and_select(
            train_pool, select, args.max_iterations, args.grid_step
        )
        budget = args.max_iterations

    TEXT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(TEXT_MODEL_PATH))
    print(f"Модель сохранена: {TEXT_MODEL_PATH} (использовано {best_trees} деревьев)", flush=True)

    print("\n=== сравнение на выдачах дня 4 ===", flush=True)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Нет {MODEL_PATH}; сначала запустите train_ranker.py")
    baseline = CatBoostRanker()
    baseline.load_model(str(MODEL_PATH))
    baseline_trees = int(TREES_PATH.read_text(encoding="ascii")) if TREES_PATH.exists() else 100

    scores = {
        "pctr": valid["pctr"].to_numpy(),
        "сохранённый YetiRank": baseline.predict(valid[FEATURES], ntree_end=baseline_trees),
        "новый YetiRank + текст": model.predict(valid[TEXT_FEATURES], ntree_end=best_trees),
    }
    per_query = {name: per_query_ndcg(valid, score) for name, score in scores.items()}
    print(f"выдач с действием: {len(per_query['pctr']):,}", flush=True)

    rows = []
    for name, values in per_query.items():
        rows.append({
            "model": name,
            "ndcg_mean": round(values.mean(), 6),
            "ndcg_median": round(values.median(), 6),
            "zero_share": round((values <= 1e-12).mean(), 6),
            "perfect_share": round((values >= 1 - 1e-12).mean(), 6),
        })
    print(pd.DataFrame(rows).to_string(index=False), flush=True)

    saved = per_query["сохранённый YetiRank"]
    new = per_query["новый YetiRank + текст"]
    saved_zero = saved <= 1e-12
    new_zero = new <= 1e-12
    rescued = int((saved_zero & ~new_zero).sum())
    lost = int((~saved_zero & new_zero).sum())
    print("\n=== переходы: сохранённый -> новый ===", flush=True)
    print(f"0 -> >0 : {rescued:,} ({rescued / len(saved):.2%})", flush=True)
    print(f">0 -> 0 : {lost:,} ({lost / len(saved):.2%})", flush=True)
    print(f"net     : {rescued - lost:+,}", flush=True)
    print(f"mean delta: {new.mean() - saved.mean():+.6f}", flush=True)

    log_run({
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "model": "yetirank",
        "loss": YETIRANK_LOSS,
        "features": "tabular+query_title",
        "iterations": budget,
        "selected_trees": best_trees,
        "select_ndcg": round(select_score, 6),
        "valid_ndcg": round(new.mean(), 6),
        "pctr_ndcg": round(per_query["pctr"].mean(), 6),
        "delta_pctr": round(new.mean() - per_query["pctr"].mean(), 6),
    })
    print(f"\nЖурнал: {LOG_PATH}", flush=True)


if __name__ == "__main__":
    main()

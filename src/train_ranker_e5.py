"""Сравнение YetiRank с TF-IDF и YetiRank с TF-IDF + E5."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool
from sentence_transformers import SentenceTransformer

from features import (
    CAT_FEATURES,
    E5_FEATURES,
    FEATURES,
    TEXT_FEATURES,
    add_text_features,
    fit_vectorizer,
    normalize_text,
)
from metrics import ndcg_at_10


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "intfloat/multilingual-e5-small"
TREE_GRID = (50, 100, 150, 200)
LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"


def load_splits(path, limit_groups):
    columns = [*FEATURES, "day", "search_id", "item_id", "query", "title", "target"]
    data = pd.read_csv(
        path,
        usecols=columns,
        dtype={col: "string" for col in ["search_id", "item_id", *CAT_FEATURES]},
    )

    splits = []
    for days in [(0, 1, 2), (3,), (4,)]:
        frame = data.loc[data["day"].isin(days)]
        if limit_groups is not None:
            groups = frame["search_id"].drop_duplicates().head(limit_groups)
            frame = frame.loc[frame["search_id"].isin(groups)]

        # CatBoost требует, чтобы строки одной выдачи шли подряд.
        frame = frame.sort_values("search_id", kind="stable", ignore_index=True)
        for col in CAT_FEATURES:
            frame[col] = frame[col].fillna("__missing__").astype(str)
        splits.append(frame)

    return splits


def encode_column(column, prefix, encoder, batch_size):
    """Вернуть векторы уникальных текстов и номер вектора для каждой строки."""
    # Сначала чистим только уникальные исходные строки.
    raw_codes, raw_texts = pd.factorize(column, sort=False)
    cleaned = pd.Index([normalize_text(text) for text in raw_texts])

    # Например, 'DSC-W310' и 'dsc w310' после очистки получат один вектор.
    clean_codes, unique_texts = pd.factorize(
        cleaned.where(cleaned != ""),
        sort=False,
    )

    row_codes = np.full(len(column), -1, dtype=np.int32)
    present = raw_codes >= 0
    row_codes[present] = clean_codes[raw_codes[present]]

    if len(unique_texts) == 0:
        return row_codes, None

    vectors = encoder.encode(
        [prefix + text for text in unique_texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return row_codes, vectors


def add_e5_batched(frame, encoder, batch_size):
    """Посчитать косинус для каждой пары query/title с сохранением порядка строк."""
    query_ids, query_vectors = encode_column(
        frame["query"], "query: ", encoder, batch_size
    )
    title_ids, title_vectors = encode_column(
        frame["title"], "passage: ", encoder, batch_size
    )

    scores = np.full(len(frame), np.nan, dtype=np.float32)
    if query_vectors is not None and title_vectors is not None:
        valid_rows = np.flatnonzero((query_ids >= 0) & (title_ids >= 0))
        for start in range(0, len(valid_rows), 8192):
            rows = valid_rows[start : start + 8192]
            q = query_vectors[query_ids[rows]]
            t = title_vectors[title_ids[rows]]
            scores[rows] = np.einsum("ij,ij->i", q, t)

    frame["embedding_cosine"] = scores


def evaluate(frame, scores):
    evaluation = frame[["search_id", "item_id", "target"]].copy()
    evaluation["score"] = scores
    return ndcg_at_10(evaluation, "score")


def train_and_evaluate(name, columns, train, select, valid):
    train_pool = Pool(
        train[columns],
        label=train["target"],
        group_id=pd.factorize(train["search_id"], sort=False)[0],
        cat_features=CAT_FEATURES,
    )
    ranker = CatBoostRanker(
        loss_function=LOSS,
        iterations=max(TREE_GRID),
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        task_type="CPU",
        used_ram_limit="12gb",
        verbose=50,
        allow_writing_files=False,
    )
    ranker.fit(train_pool)
    del train_pool

    select_pool = Pool(select[columns], cat_features=CAT_FEATURES)
    select_scores = {}
    for trees in TREE_GRID:
        prediction = ranker.predict(select_pool, ntree_end=trees)
        select_scores[trees] = evaluate(select, prediction)
        print(f"{name} | деревьев {trees} | день 3 {select_scores[trees]:.6f}")

    best_trees = max(select_scores, key=select_scores.get)
    valid_pool = Pool(valid[columns], cat_features=CAT_FEATURES)
    prediction = ranker.predict(valid_pool, ntree_end=best_trees)
    valid_score = evaluate(valid, prediction)
    print(f"{name} | выбрано {best_trees} | день 4 {valid_score:.6f}")
    return valid_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=ROOT / "dataset/train.csv")
    parser.add_argument("--limit-groups", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    train, select, valid = load_splits(args.train_path, args.limit_groups)
    vectorizer = fit_vectorizer(train)
    for frame in (train, select, valid):
        add_text_features(frame, vectorizer)
    del vectorizer

    pctr = evaluate(valid, valid["pctr"].to_numpy())
    baseline = train_and_evaluate("TF-IDF", TEXT_FEATURES, train, select, valid)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"E5 использует {device}", flush=True)
    encoder = SentenceTransformer(MODEL_NAME, device=device)
    for name, frame in [("train", train), ("select", select), ("valid", valid)]:
        print(f"E5 | {name} | {len(frame):,} строк", flush=True)
        add_e5_batched(frame, encoder, args.batch_size)
        print(f"Доля пропусков E5: {frame['embedding_cosine'].isna().mean():.2%}")
    del encoder

    e5_score = train_and_evaluate("TF-IDF + E5", E5_FEATURES, train, select, valid)

    print(f"\nNDCG@10 на дне 4")
    print(f"pctr          {pctr:.6f}")
    print(f"TF-IDF        {baseline:.6f}")
    print(f"TF-IDF + E5   {e5_score:.6f}")
    print(f"Прирост E5    {e5_score - baseline:+.6f}")


if __name__ == "__main__":
    main()
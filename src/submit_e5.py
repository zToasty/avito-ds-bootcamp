"""Собрать сабмит YetiRank с TF-IDF и очищенными E5-эмбеддингами."""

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
    add_text_features,
    fit_vectorizer,
)
from train_ranker_e5 import LOSS, MODEL_NAME, add_e5_batched


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
KEY = ["search_id", "item_id"]


def dataset_path(name):
    for filename in (name, f"{name}.gz"):
        path = DATASET / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"В {DATASET} нет {name} или {name}.gz")


def load_frame(filename, *, training):
    columns = [*KEY, "query", "title", *FEATURES]
    if training:
        columns.append("target")

    frame = pd.read_csv(
        dataset_path(filename),
        usecols=columns,
        dtype={col: "string" for col in [*KEY, *CAT_FEATURES]},
    )
    for col in CAT_FEATURES:
        frame[col] = frame[col].fillna("__missing__").astype(str)

    return frame


def prepare_features(frame, vectorizer, encoder, batch_size):
    add_text_features(frame, vectorizer)
    add_e5_batched(frame, encoder, batch_size)
    missing = frame["embedding_cosine"].isna().mean()
    print(f"Доля пропусков embedding_cosine: {missing:.2%}", flush=True)


def train_model(encoder, trees, batch_size):
    train = load_frame("train.csv", training=True)
    train.sort_values("search_id", kind="stable", inplace=True, ignore_index=True)
    print(f"Train: {len(train):,} строк", flush=True)

    vectorizer = fit_vectorizer(train)
    prepare_features(train, vectorizer, encoder, batch_size)

    groups = pd.factorize(train["search_id"], sort=False)[0]
    train_pool = Pool(
        train[E5_FEATURES],
        label=train["target"],
        group_id=groups,
        cat_features=CAT_FEATURES,
    )
    del train, groups

    ranker = CatBoostRanker(
        loss_function=LOSS,
        iterations=trees,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        task_type="CPU",
        used_ram_limit="12gb",
        verbose=50,
        allow_writing_files=False,
    )
    ranker.fit(train_pool)
    return ranker, vectorizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.trees < 1 or args.batch_size < 1:
        parser.error("--trees и --batch-size должны быть положительными")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"E5 использует {device}", flush=True)
    encoder = SentenceTransformer(MODEL_NAME, device=device)

    ranker, vectorizer = train_model(encoder, args.trees, args.batch_size)

    test = load_frame("test.csv", training=False)
    print(f"Test: {len(test):,} строк", flush=True)
    prepare_features(test, vectorizer, encoder, args.batch_size)
    del encoder, vectorizer

    test_pool = Pool(test[E5_FEATURES], cat_features=CAT_FEATURES)
    predictions = test[KEY].copy()
    predictions["score"] = ranker.predict(test_pool)
    del test_pool, test

    # Восстанавливаем порядок шаблона по паре ключей.
    sample = pd.read_csv(
        dataset_path("sample_submission.csv"),
        usecols=KEY,
        dtype={col: "string" for col in KEY},
    )
    if len(predictions) != len(sample):
        raise ValueError(f"Строк в test: {len(predictions)}, в шаблоне: {len(sample)}")

    submission = sample.merge(
        predictions,
        on=KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if not np.isfinite(submission["score"]).all():
        raise ValueError("Для части пар из шаблона отсутствует конечный score")

    output = ROOT / "submission_e5.csv"
    submission[[*KEY, "score"]].to_csv(output, index=False)
    print(f"Сохранено {len(submission):,} строк в {output}")


if __name__ == "__main__":
    main()
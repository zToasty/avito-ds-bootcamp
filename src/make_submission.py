"""Финальная модель на днях 0-4 и подготовка submission.csv для Stepik."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from features import CAT_FEATURES, FEATURES, TEXT_FEATURES, add_text_features, fit_vectorizer
from train_ranker import BASE_PARAMS, TRAIN_PATH, YETIRANK_LOSS, ranker_pool

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "dataset" / "test.csv"
SAMPLE_PATH = ROOT / "sample_submission.csv"
MODEL_PATH = ROOT / "models" / "yetirank_text_final.cbm"
SUBMISSION_PATH = ROOT / "submission.csv"

TRAIN_COLUMNS = [*FEATURES, "day", "target", "search_id", "item_id", "query", "title"]
TEST_COLUMNS = [*FEATURES, "search_id", "item_id", "query", "title"]
DTYPES = {
    "search_id": "string",
    "item_id": "string",
    "category": "string",
    "location_id": "string",
    "query": "string",
    "title": "string",
}
KEY = ["search_id", "item_id"]


def load_frame(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=columns, dtype=DTYPES)
    for column in CAT_FEATURES:
        frame[column] = frame[column].fillna("__missing__").astype(str)
    return frame


def validate_pairs(submission: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame):
    if submission[KEY].duplicated().any():
        raise ValueError("В submission повторяются пары search_id,item_id")
    if submission[KEY].isna().any().any() or submission[KEY].eq("").any().any():
        raise ValueError("В submission пустые идентификаторы")
    if not np.isfinite(submission["score"].to_numpy()).all():
        raise ValueError("В submission есть NaN/inf в score")

    for name, frame in [("test", test), ("sample_submission", sample)]:
        merged = frame[KEY].merge(submission[KEY], on=KEY, how="outer", indicator=True)
        if len(merged) != len(submission) or not merged["_merge"].eq("both").all():
            raise ValueError(f"Набор пар submission не совпадает с {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    print("Читаю train...", flush=True)
    train = load_frame(TRAIN_PATH, TRAIN_COLUMNS)
    print(f"train: {len(train):,} строк, дни {sorted(train['day'].unique())}", flush=True)

    print("Читаю test...", flush=True)
    test = load_frame(TEST_PATH, TEST_COLUMNS)
    print(f"test: {len(test):,} строк, {test['search_id'].nunique():,} выдач", flush=True)

    vectorizer = fit_vectorizer(train)
    print("=== текстовые признаки: train ===", flush=True)
    add_text_features(train, vectorizer, args.batch_size)
    print("=== текстовые признаки: test ===", flush=True)
    add_text_features(test, vectorizer, args.batch_size)
    del vectorizer

    for frame in (train, test):
        del frame["query"]
        del frame["title"]

    print("=== обучение финального YetiRank ===", flush=True)
    pool = ranker_pool(train, TEXT_FEATURES)
    del train
    model = CatBoostRanker(
        loss_function=YETIRANK_LOSS,
        **{**BASE_PARAMS, "iterations": args.trees},
    )
    model.fit(pool)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"Модель сохранена: {MODEL_PATH} ({args.trees} деревьев)", flush=True)

    print("=== прогноз на test ===", flush=True)
    scores = model.predict(test[TEXT_FEATURES])
    submission = test[KEY].copy()
    submission["score"] = scores

    sample = pd.read_csv(SAMPLE_PATH, usecols=KEY, dtype={key: "string" for key in KEY},
                         keep_default_na=False)
    validate_pairs(submission, test, sample)

    submission.to_csv(SUBMISSION_PATH, index=False, float_format="%.17g")
    print(f"submission: {SUBMISSION_PATH}")
    print(f"пар: {len(submission):,}, выдач: {submission['search_id'].nunique():,}")
    print(f"score: min={submission['score'].min():.6f}, "
          f"max={submission['score'].max():.6f}, "
          f"mean={submission['score'].mean():.6f}")


if __name__ == "__main__":
    main()

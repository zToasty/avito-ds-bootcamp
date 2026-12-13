"""Подготовка и кеширование признаков для экспериментов."""

from pathlib import Path

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.features import (
    CAT_FEATURES,
    FEATURES,
    MODEL_NAME,
    add_e5_batched,
    add_text_features,
    fit_vectorizer,
)


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "dataset" / "train.csv"
OUTPUT_DIR = ROOT / "dataset" / "processed"

TRAIN_DAYS = (0, 1, 2)
SELECT_DAY = 3
VALID_DAY = 4

BATCH_SIZE = 128


def load_data():
    columns = [
        "search_id",
        "item_id",
        "query",
        "title",
        "target",
        "day",
        *FEATURES,
    ]

    data = pd.read_csv(
        TRAIN_PATH,
        usecols=columns,
        dtype={
            "search_id": "string",
            "item_id": "string",
            "category": "string",
            "location_id": "string",
        },
    )

    for column in CAT_FEATURES:
        data[column] = data[column].fillna("__missing__").astype(str)

    return data


def split_data(data):
    splits = {
        "train": data.loc[data["day"].isin(TRAIN_DAYS)],
        "select": data.loc[data["day"].eq(SELECT_DAY)],
        "valid": data.loc[data["day"].eq(VALID_DAY)],
    }

    for name, frame in splits.items():
        splits[name] = frame.sort_values(
            "search_id",
            kind="stable",
            ignore_index=True,
        )

        print(
            f"{name}: {len(frame):,} строк, "
            f"{frame['search_id'].nunique():,} выдач"
        )

    return splits


def prepare_features(frame, vectorizer, encoder):
    print("Расчёт TF-IDF и token overlap")

    add_text_features(frame, vectorizer)

    print("Расчёт E5 cosine")

    add_e5_batched(
        frame,
        encoder,
        batch_size=BATCH_SIZE,
    )

    return frame


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Загрузка данных")
    data = load_data()

    splits = split_data(data)
    del data

    print("\nОбучение TF-IDF")
    vectorizer = fit_vectorizer(splits["train"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nE5 использует {device}")

    encoder = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    for name in ("train", "select", "valid"):
        print(f"\n=== {name} ===")

        frame = splits.pop(name)

        frame = prepare_features(
            frame,
            vectorizer,
            encoder,
        )

        output_path = OUTPUT_DIR / f"{name}.parquet"

        frame.to_parquet(
            output_path,
            index=False,
            compression="zstd",
        )

        size_mb = output_path.stat().st_size / 1024**2

        print(f"Сохранено: {output_path}")
        print(f"Размер: {size_mb:.2f} MB")

        del frame

    print("\nПодготовка признаков завершена")


if __name__ == "__main__":
    main()
"""Stage 4.1, веса 10/50/20/20."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sentence_transformers import SentenceTransformer

from src.experiments.ensemble import LOSS, blend
from src.experiments.group_features import MODEL_FEATURES, add_group_features
from src.experiments.train_classifier import CACHE, KEYS, ROOT, TREE_GRID
from src.features import (
    CAT_FEATURES,
    E5_FEATURES,
    FEATURES,
    MODEL_NAME,
    TEXT_FEATURES,
    add_e5_batched,
    add_text_features,
    fit_vectorizer,
)


DATASET = ROOT / "dataset"
WEIGHTS = {"yetirank_e5": 10, "yeti_group": 50, "classifier_tfidf": 20, "classifier_e5": 20}
PARAMS = dict(
    depth=6,
    learning_rate=0.1,
    random_seed=42,
    task_type="CPU",
    used_ram_limit="12gb",
    verbose=50,
    allow_writing_files=False,
)


def dataset_file(name):
    for path in (DATASET / name, DATASET / f"{name}.gz"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"В {DATASET} нужен файл {name} или {name}.gz")


def prepare_categories(frame):
    for column in CAT_FEATURES:
        frame[column] = frame[column].astype("string").fillna("__missing__").astype(str)


def train_models():
    # E5 предобучен, его косинусы можно взять из кеша всех трёх частей.
    # Для TF-IDF заново считаем словарь и IDF по полному train.
    columns = [*KEYS, "day", "target", "query", "title", *FEATURES, "embedding_cosine"]
    train = pd.concat(
        [
            pd.read_parquet(CACHE / f"{part}.parquet", columns=columns)
            for part in ("train", "select", "valid")
        ],
        ignore_index=True,
    )
    if set(train["day"].unique()) != {0, 1, 2, 3, 4}:
        raise ValueError("Проверь кеш. Для сабмита нужны все дни 0–4.")
    if train[KEYS].isna().any().any() or train.duplicated(KEYS).any():
        raise ValueError("Проверь пропуски и повторяющиеся ключи в кеше.")
    if not train["target"].isin([0, 1, 3]).all():
        raise ValueError("Ожидались метки 0, 1, 3.")
    train = train.sort_values("search_id", kind="stable", ignore_index=True)
    print(f"Train: {len(train):,} строк, {train['search_id'].nunique():,} выдач", flush=True)
    prepare_categories(train)
    vectorizer = fit_vectorizer(train)
    add_text_features(train, vectorizer)
    del train["query"], train["title"], train["item_id"], train["day"]

    add_group_features(train)
    models = {}
    groups = pd.factorize(train["search_id"], sort=False)[0]
    for name, features in (("yetirank_e5", E5_FEATURES), ("yeti_group", MODEL_FEATURES)):
        print(f"{name} | 200 деревьев", flush=True)
        pool = Pool(train[features], label=train["target"], group_id=groups, cat_features=CAT_FEATURES)
        ranker = CatBoostRanker(loss_function=LOSS, iterations=200, **PARAMS)
        ranker.fit(pool)
        models[name] = ranker
        del pool
    del groups
    labels = train["target"].gt(0).astype("int8")
    for name, features in (("classifier_tfidf", TEXT_FEATURES), ("classifier_e5", E5_FEATURES)):
        # Повторяем обучение train_classifier.py и оставляем выбранные на дне 3 деревья.
        print(f"{name} | первые 50 из {max(TREE_GRID)} деревьев", flush=True)
        classifier = CatBoostClassifier(
            loss_function="Logloss", iterations=max(TREE_GRID), **PARAMS
        )
        classifier.fit(train[features], labels, cat_features=CAT_FEATURES)
        classifier.shrink(ntree_end=50)
        models[name] = classifier
    return models, vectorizer


def predict_test(path, models, vectorizer):
    test = pd.read_csv(
        path,
        usecols=[*KEYS, "query", "title", *FEATURES],
        dtype={column: "string" for column in [*KEYS, *CAT_FEATURES]},
    )
    print(f"Test: {len(test):,} строк", flush=True)
    prepare_categories(test)
    add_text_features(test, vectorizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"E5 на тесте использует {device}", flush=True)
    encoder = SentenceTransformer(MODEL_NAME, device=device)
    add_e5_batched(test, encoder, batch_size=128)
    del encoder, test["query"], test["title"]

    add_group_features(test)
    scores = test[KEYS].copy()
    scores["yeti_group"] = models["yeti_group"].predict(test[MODEL_FEATURES])
    scores["yetirank_e5"] = models["yetirank_e5"].predict(test[E5_FEATURES])
    scores["classifier_tfidf"] = models["classifier_tfidf"].predict_proba(test[TEXT_FEATURES])[:, 1]
    scores["classifier_e5"] = models["classifier_e5"].predict_proba(test[E5_FEATURES])[:, 1]
    if not np.isfinite(scores[list(WEIGHTS)].to_numpy()).all():
        raise ValueError("Одна из моделей вернула некорректный скор.")

    # Та же шкала, что в ensemble.py. Лучший скор получает наибольший ранг.
    ranks = scores.groupby("search_id", sort=False)[list(WEIGHTS)].rank(method="average")
    scores["score"] = blend(ranks, WEIGHTS)
    return scores[[*KEYS, "score"]]


def match_template(path, predictions):
    sample = pd.read_csv(path, usecols=KEYS, dtype={key: "string" for key in KEYS})
    if len(predictions) != len(sample) or sample[KEYS].isna().any().any():
        raise ValueError("Проверь число строк и ключи в sample_submission.csv.")
    result = sample.merge(predictions, on=KEYS, how="left", sort=False, validate="one_to_one")
    if not np.isfinite(result["score"]).all():
        raise ValueError("Для части пар из шаблона отсутствует конечный score.")
    return result[[*KEYS, "score"]]


def main():
    test_path = dataset_file("test.csv")
    template = dataset_file("sample_submission.csv")
    packer = ROOT / "pack_submission.py"
    if not packer.is_file():
        raise FileNotFoundError(packer)

    models, vectorizer = train_models()
    predictions = predict_test(test_path, models, vectorizer)
    submission = match_template(template, predictions)
    output = ROOT / "submissions" / "stage41"
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "submission.csv"
    answer = output / "submission-top10.txt"
    with TemporaryDirectory(dir=output) as folder:
        temp = Path(folder)
        csv_temp = temp / csv_path.name
        submission.to_csv(csv_temp, index=False)
        packed = temp / answer.name
        subprocess.run(
            [
                sys.executable, str(packer), str(csv_temp),
                "--candidates", str(test_path), "--output", str(packed),
            ],
            cwd=ROOT,
            check=True,
        )
        if not packed.stat().st_size:
            raise ValueError("Упаковщик создал пустой ответ.")
        csv_temp.replace(csv_path)
        packed.replace(answer)
    print(f"Готово для Stepik: {answer} ({answer.stat().st_size:,} байт)")


if __name__ == "__main__":
    main()

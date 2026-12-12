from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor

from features import CAT_FEATURES, FEATURES
from metrics import ndcg_at_10

TRAIN_PATH = Path(__file__).resolve().parents[1] / "dataset" / "train.csv"
VALID_DAY = 4
EVAL_COLUMNS = ["search_id", "item_id", "target", "pctr"]


def main():
    data = pd.read_csv(
        TRAIN_PATH,
        usecols=[*FEATURES, "day", "target", "search_id", "item_id"],
        dtype={
            "search_id": "string",
            "item_id": "string",
            "category": "string",
            "location_id": "string",
        }
    )

    for column in CAT_FEATURES:
        data[column] = data[column].fillna("__missing__").astype(str)

    train = data.loc[data["day"].lt(VALID_DAY)]
    valid = data.loc[data["day"].eq(VALID_DAY)]

    print(f"Train shape: {train.shape}")
    print(f"Valid shape: {valid.shape}")

    evaluation = valid[EVAL_COLUMNS].copy()
    baseline = ndcg_at_10(evaluation, "pctr")

    print(f"pctr baseline - valid NDCG@10: {baseline:.6f}", flush=True)

    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=600,
        depth=6,
        learning_rate=0.1,
        cat_features=CAT_FEATURES,
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(train[FEATURES], train["target"])

    evaluation["score"] = model.predict(valid[FEATURES])
    model_score = ndcg_at_10(evaluation, "score")
    print(f"CatBoost - valid NDCG@10: {model_score:.6f}")
    print(f"Разница с pctr: {model_score - baseline:+.6f}")


if __name__ == "__main__":
    main()
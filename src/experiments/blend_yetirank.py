"""Смешивание Stage 3 и Stage 4 без обучения."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import ndcg_at_10_per_query


CACHE = Path(__file__).resolve().parents[2] / "dataset" / "processed"
OUTPUT = CACHE / "blend_yetirank"
KEYS = ["search_id", "item_id"]


def load_split(split):
    filename = f"{split}.parquet"
    frame = pd.read_parquet(CACHE / filename, columns=[*KEYS, "target"])
    if frame[KEYS].isna().any().any() or not frame["target"].isin([0, 1, 3]).all():
        raise ValueError(f"Проверь ключи и target в {filename}")

    for folder, column in (("ensemble", "score"), ("group_features", "score_group")):
        path = CACHE / folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"Нет {path}. Нужны сохранённые прогнозы Stage 3 и Stage 4.")
        scores = pd.read_parquet(path, columns=[*KEYS, column])
        if len(scores) != len(frame):
            raise ValueError(f"Число строк в {path} не совпадает с {filename}")
        frame = frame.merge(scores, on=KEYS, how="left", validate="one_to_one")
        if not np.isfinite(frame[column].to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Проверь совпадение ключей и конечность скоров в {path}")
    return frame


def weights(old):
    return {"yetirank_e5": old, "yeti_group": 60 - old, "classifier_tfidf": 20, "classifier_e5": 20}


def mix(frame, old):
    return (old * frame["score"] + (60 - old) * frame["score_group"]) / 60


def evaluate(frame, candidates):
    active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    if not active.any():
        raise ValueError("Нет выдач с действием для расчёта NDCG@10")
    data = frame.loc[active, [*KEYS, "target"]].copy()
    scores = {}
    for old in dict.fromkeys(candidates):
        data["mixed"] = mix(frame, old).loc[active]
        scores[old] = ndcg_at_10_per_query(data, "mixed")
    return pd.DataFrame(scores)


def save_scores(split, frame, old):
    output = frame[KEYS].copy()
    output["score"] = mix(frame, old)
    output.to_parquet(OUTPUT / f"{split}.parquet", index=False)


def bootstrap(delta):
    rng = np.random.default_rng(42)
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    return np.quantile(means, [0.025, 0.975])


def main():
    select = load_split("select")
    scores = evaluate(select, range(0, 61, 10))
    grid = pd.DataFrame([
        {**weights(old), "ndcg": scores[old].mean()} for old in scores
    ]).sort_values("ndcg", ascending=False, kind="stable")
    best = int(grid["yetirank_e5"].iloc[0])
    print("День 3 | веса в процентах и NDCG@10")
    print(grid.to_string(index=False, float_format="{:.6f}".format))
    print("Выбрано на дне 3:", weights(best), flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUTPUT / "weights_day3.csv", index=False)
    (OUTPUT / "weights.json").write_text(json.dumps(weights(best), indent=2), encoding="utf-8")
    save_scores("select", select, best)
    del select

    valid = load_split("valid")
    variants = {"Stage 3": 60, "Stage 4": 0, "30/30/20/20": 30, "Selected": best}
    checks = evaluate(valid, variants.values())
    rows = []
    for name, old in variants.items():
        delta = checks[old] - checks[0]
        low, high = bootstrap(delta.to_numpy())
        rows.append({
            "model": name, "select": scores[old].mean(), "valid": checks[old].mean(),
            "delta_valid": delta.mean(), "ci_low": low, "ci_high": high,
        })
    summary = pd.DataFrame(rows)
    print("\nNDCG@10 | разница с Stage 4 на дне 4 и её 95% интервал")
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    save_scores("valid", valid, best)
    print(f"Веса, метрики и прогнозы выбранной смеси сохранены в {OUTPUT}")


if __name__ == "__main__":
    main()

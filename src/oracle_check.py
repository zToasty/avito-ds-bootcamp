from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ndcg_at_10


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "dataset" / "train.csv"


def main():
    data = pd.read_csv(
        TRAIN_PATH,
        usecols=["search_id", "item_id", "target", "pctr", "day"],
        dtype={
            "search_id": "string",
            "item_id": "string",
        },
    )

    # Оставляем выдачи, участвующие в метрике
    has_action = data.groupby("search_id")["target"].transform("max").gt(0)
    data = data.loc[has_action].copy()

    print(f"Строк: {len(data):,}")
    print(f"Выдач: {data['search_id'].nunique():,}")

    # Исходный порядок по pctr с официальным tie-break
    data.sort_values(
        ["search_id", "pctr", "item_id"],
        ascending=[True, False, True],
        inplace=True,
        ignore_index=True,
    )

    data["pctr_position"] = (
        data.groupby("search_id", sort=False).cumcount() + 1
    )

    # Чем меньше позиция, тем больше score
    base_score = -data["pctr_position"]
    bonus = data["pctr_position"].max() + 1

    # 1. Идеально знаем, где произойдёт контакт
    data["perfect_contacts"] = (
        base_score + bonus * data["target"].eq(3)
    )

    # 2. Идеально знаем, где произойдёт любое действие
    data["perfect_actions"] = (
        base_score + bonus * data["target"].gt(0)
    )

    # 3. Идеально переставляем текущий топ-10
    in_top10 = data["pctr_position"].le(10)

    data["perfect_top10"] = (
        base_score + bonus * data["target"].where(in_top10, 0)
    )

    # 4. Полностью идеальное ранжирование
    data["perfect_ranking"] = data["target"]

    experiments = {
        "pctr": "pctr",
        "Perfect contacts": "perfect_contacts",
        "Perfect actions": "perfect_actions",
        "Perfect top-10": "perfect_top10",
        "Perfect ranking": "perfect_ranking",
    }

    for name, frame in [
        ("Все дни train", data),
        ("Validation — день 4", data.loc[data["day"].eq(4)]),
    ]:
        print(f"\n=== {name} ===")

        baseline = ndcg_at_10(frame, "pctr")
        results = []

        for experiment, column in experiments.items():
            score = ndcg_at_10(frame, column)

            results.append({
                "experiment": experiment,
                "ndcg@10": score,
                "delta": score - baseline,
            })

        results = pd.DataFrame(results)

        print(results.round(6).to_string(index=False))

        assert np.isclose(results.iloc[-1]["ndcg@10"], 1.0)


if __name__ == "__main__":
    main()
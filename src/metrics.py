import numpy as np


def ndcg_at_10_per_query(frame, score_col):
    """NDCG@10 по каждой выдаче; возвращает Series с индексом search_id."""
    def dcg(order_columns, ascending):
        ranked = frame.sort_values(order_columns, ascending=ascending)
        positions = ranked.groupby("search_id", sort=False).cumcount() + 1
        in_top = positions.le(10)

        top = ranked.loc[in_top, ["search_id", "target"]].copy()
        top["gain"] = top["target"] / np.log2(positions.loc[in_top] + 1)
        return top.groupby("search_id", sort=False)["gain"].sum()

    predicted = dcg([score_col, "item_id"], [False, True])
    ideal = dcg(["target"], [False])

    # В расчёт входят только выдачи, где было действие.
    ideal = ideal[ideal.gt(0)]
    assert not ideal.empty, "В валидации нет выдач с действием"

    return predicted.reindex(ideal.index) / ideal


def ndcg_at_10(frame, score_col):
    return ndcg_at_10_per_query(frame, score_col).mean()

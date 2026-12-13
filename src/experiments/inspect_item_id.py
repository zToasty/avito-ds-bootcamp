"""Просмотр объявлений без обучения моделей."""

import argparse
from pathlib import Path

import pandas as pd


DATASET = Path(__file__).resolve().parents[2] / "dataset"
DETAILS = ["day", "search_id", "item_id", "query", "title", "price", "pctr", "target"]


def dataset_path(name):
    for suffix in (".csv", ".csv.gz"):
        path = DATASET / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


def read_rows(path, columns):
    return pd.read_csv(
        path,
        usecols=columns,
        dtype={"item_id": "string", "search_id": "string"},
        keep_default_na=False,
        na_values=[""],
        chunksize=100_000,
    )


def load_ids(path, labeled):
    columns = ["item_id", "day", "target"] if labeled else ["item_id"]
    rows = pd.concat(read_rows(path, columns), ignore_index=True)
    if rows["item_id"].isna().any():
        raise ValueError(f"В {path.name} есть пустые item_id")
    return rows


def summary(name, rows):
    counts = rows["item_id"].value_counts(sort=False)
    print(
        f"{name:<16} {len(rows):>12,} {len(counts):>12,} "
        f"{counts.gt(1).sum():>14,} {int(counts.max()) if len(counts) else 0:>10,}"
    )
    return counts


def fraction(mask):
    return f"{mask.sum():,} / {len(mask):,} ({mask.mean():.2%})" if len(mask) else "нет данных"


def overlap(label, history, sample):
    ids = sample["item_id"]
    unique = ids.drop_duplicates()
    seen = history["item_id"].unique()
    acted = history.loc[history["target"].gt(0), "item_id"].unique()
    known = ids.isin(seen)
    print(f"\n{label}")
    print("  Знакомые ID среди уникальных      ", fraction(unique.isin(seen)))
    print("  Показы знакомых ID                ", fraction(known))
    print("  Показы ID с действием в истории  ", fraction(ids.isin(acted)))
    if "target" in sample:
        print("  Знакомые ID среди открытий       ", fraction(known[sample["target"].eq(1)]))
        print("  Знакомые ID среди контактов      ", fraction(known[sample["target"].eq(3)]))


def overview(train_path, test_path, top):
    train = load_ids(train_path, labeled=True)
    fit = train.loc[train["day"].isin([0, 1, 2])]
    select = train.loc[train["day"].eq(3)]
    valid = train.loc[train["day"].eq(4)]

    print(f"{'Выборка':<16} {'Показы':>12} {'Уник. ID':>12} {'ID с ≥2 показ.':>14} {'Макс.':>10}")
    counts = summary("train (0–4)", train)
    summary("fit (0–2)", fit)
    summary("select (3)", select)
    summary("valid (4)", valid)
    test = load_ids(test_path, labeled=False) if test_path else None
    if test is not None:
        summary("test", test)

    overlap("fit (0–2) → select (3)", fit, select)
    overlap("fit (0–2) → valid (4)", fit, valid)
    if test is not None:
        overlap("train (0–4) → test", train, test)
    else:
        print("\nНет test.csv или test.csv.gz, сравнение с test пропущено.")

    most = counts.nlargest(top).rename("показы").to_frame()
    rows = train.loc[train["item_id"].isin(most.index)]
    groups = rows.groupby("item_id", sort=False)
    most["дней"] = groups["day"].nunique()
    for target, name in [(1, "открытия"), (3, "контакты")]:
        freq = rows.loc[rows["target"].eq(target), "item_id"].value_counts()
        most[name] = freq.reindex(most.index, fill_value=0)
    if test is not None:
        freq = test.loc[test["item_id"].isin(most.index), "item_id"].value_counts()
        most["показы в test"] = freq.reindex(most.index, fill_value=0)
    print("\nСамые частые item_id в train")
    print(most.to_string())


def inspect(item_id, train_path, test_path):
    for name, path in [("train", train_path), ("test", test_path)]:
        if path is None:
            print(f"{name}.csv или {name}.csv.gz не найден")
            continue
        matches = []
        for chunk in read_rows(path, lambda col: col in DETAILS):
            hits = chunk.loc[chunk["item_id"].eq(item_id)]
            if not hits.empty:
                matches.append(hits)
        if not matches:
            print(f"{name}: item_id {item_id} не найден")
            continue
        rows = pd.concat(matches, ignore_index=True).sort_values(["day", "search_id"])
        print(f"\n{name} | item_id {item_id} | показов {len(rows):,}")
        columns = [c for c in DETAILS if c != "item_id" and c in rows]
        print(rows[columns].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Сводка по item_id или история одного объявления")
    parser.add_argument("item_id", nargs="?", help="точный строковый ID объявления")
    parser.add_argument("--top", type=int, default=10, help="сколько частых ID вывести в сводке")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top должен быть положительным")
    train_path = dataset_path("train")
    test_path = dataset_path("test")
    if train_path is None:
        parser.error(f"В {DATASET} нужен train.csv или train.csv.gz")
    if args.item_id is None:
        overview(train_path, test_path, args.top)
    else:
        inspect(args.item_id, train_path, test_path)


if __name__ == "__main__":
    main()

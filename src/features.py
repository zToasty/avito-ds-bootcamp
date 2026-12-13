"""Общие признаки и их подготовка для всех экспериментов."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

CAT_FEATURES = ["category", "location_id"]
FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    *CAT_FEATURES,
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
TEXT_FEATURES = [*FEATURES, "query_title_token_overlap", "query_title_char_tfidf_cos"]

E5_FEATURES = [*TEXT_FEATURES, "embedding_cosine"]

HIDDEN = "[скрыто]"
NON_ALNUM = re.compile(r"[^0-9a-zа-яё]+")
MODEL_NAME = "intfloat/multilingual-e5-small"

def normalize_text(value) -> str:
    if not isinstance(value, str):
        return ""
    text = value.lower().replace(HIDDEN, " ")
    text = NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def fit_vectorizer(train: pd.DataFrame) -> TfidfVectorizer:
    """TF-IDF по уникальным query/title только переданной части данных."""
    texts = pd.concat([train["query"], train["title"]], ignore_index=True).dropna().drop_duplicates()
    texts = texts.map(normalize_text)
    texts = texts[texts.str.len() > 0].drop_duplicates()
    print(f"TF-IDF: {len(texts):,} уникальных текстов", flush=True)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=3,
        max_features=200_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit(texts)
    print(f"TF-IDF: словарь {len(vectorizer.vocabulary_):,}", flush=True)
    return vectorizer


def add_text_features(frame: pd.DataFrame, vectorizer: TfidfVectorizer,
                      batch_size: int = 50_000) -> pd.DataFrame:
    """Добавить token overlap и косинус TF-IDF, считая сходство побатчево."""
    n = len(frame)
    overlap = np.zeros(n, dtype=np.float32)
    cosine = np.empty(n, dtype=np.float32)
    queries = frame["query"].to_numpy()
    titles = frame["title"].to_numpy()

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        q_clean = [normalize_text(value) for value in queries[start:stop]]
        t_clean = [normalize_text(value) for value in titles[start:stop]]

        for offset, (query, title) in enumerate(zip(q_clean, t_clean)):
            query_tokens = set(query.split())
            if query_tokens:
                overlap[start + offset] = len(query_tokens & set(title.split())) / len(query_tokens)

        q_matrix = vectorizer.transform(q_clean)
        t_matrix = vectorizer.transform(t_clean)
        cosine[start:stop] = np.asarray(q_matrix.multiply(t_matrix).sum(axis=1)).ravel()
        print(f"  текст: {stop:,}/{n:,}", flush=True)

    frame["query_title_token_overlap"] = overlap
    frame["query_title_char_tfidf_cos"] = cosine
    return frame


def score_titles(query, titles, model):
    """
    query - запрос
    titles - массив названий товаров
    """

    query_vector = model.encode(
        f"query: {query}",
        normalize_embeddings=True,
    )

    title_vectors = model.encode(
        ["passage: " + title for title in titles],
        normalize_embeddings=True,
    )

    cosine_score = title_vectors @ query_vector

    return cosine_score


def add_embedding_feature(frame: pd.DataFrame, model, *, clean_text=False):
    
    frame["embedding_cosine"] = np.nan

    for _, group in frame.groupby("search_id", sort=False):
        rows = group.dropna(subset=["query", "title"])
        if rows.empty:
            continue
        
        query = rows["query"].iloc[0]
        titles = rows["title"]

        if clean_text:
            query = normalize_text(query)
            titles = titles.map(normalize_text)

        titles = titles[titles.str.strip().ne("")]

        if not query.strip() or titles.empty:
            continue

        frame.loc[titles.index, "embedding_cosine"] = score_titles(query, titles, model)

    return frame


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
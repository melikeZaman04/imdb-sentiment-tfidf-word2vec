#!/usr/bin/env python3
"""imdb_compare.py

Run a comparative experiment on an IMDb-style CSV with columns ['review','sentiment'].

Steps:
 - Load CSV
 - Preprocess text
 - Split train/test
 - TF-IDF (1-2 grams) -> train LogisticRegression
 - Train gensim Word2Vec on tokenized train -> mean-pooled sentence vectors -> train LogisticRegression
 - Concatenate TF-IDF + W2V features -> train LogisticRegression
 - Report accuracy and F1 for each model and save results

Usage:
 python imdb_compare.py --input_csv path/to/imdb.csv --output_dir outputs

"""
import argparse
import os
import re
import string
import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from gensim.models import Word2Vec
from scipy.sparse import csr_matrix, hstack

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # remove digits
    text = re.sub(r"\d+", " ", text)
    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return text.split()


def load_dataset(path: str, text_col: str = "review", label_col: str = "sentiment") -> pd.DataFrame:
    logging.info(f"Loading dataset from %s", path)
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected columns '{text_col}' and '{label_col}' in CSV")
    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: 'text', label_col: 'label'})
    return df


def prepare_labels(y_series: pd.Series) -> (np.ndarray, object):
    # If binary string labels like 'positive'/'negative', map to 1/0
    if y_series.dtype == object:
        le = LabelEncoder()
        y = le.fit_transform(y_series)
        return y, le
    else:
        return y_series.values, None


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    # choose binary f1 if binary labels, else macro
    if len(np.unique(y_true)) == 2:
        f1 = f1_score(y_true, y_pred)
    else:
        f1 = f1_score(y_true, y_pred, average='macro')
    return acc, f1


def mean_pool_sentence(model: Word2Vec, tokens: List[str], vector_size: int):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if len(vecs) == 0:
        return np.zeros(vector_size, dtype=float)
    return np.mean(vecs, axis=0)


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_dataset(args.input_csv, text_col=args.text_col, label_col=args.label_col)

    logging.info("Preprocessing texts...")
    df['text_clean'] = df['text'].astype(str).apply(preprocess_text)
    df['tokens'] = df['text_clean'].apply(tokenize)

    logging.info("Preparing labels...")
    y, label_encoder = prepare_labels(df['label'])

    X_train_idx, X_test_idx, y_train, y_test = train_test_split(
        df.index.values, y, test_size=args.test_size, random_state=42, stratify=y
    )
    train = df.loc[X_train_idx].reset_index(drop=True)
    test = df.loc[X_test_idx].reset_index(drop=True)

    # ----- TF-IDF (N-Gram) -----
    logging.info("Fitting TF-IDF vectorizer (ngram_range=(1,2))...")
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=args.max_features)
    X_train_tfidf = tfidf.fit_transform(train['text_clean'])
    X_test_tfidf = tfidf.transform(test['text_clean'])

    logging.info("Training LogisticRegression on TF-IDF features...")
    clf_tfidf = LogisticRegression(max_iter=1000, solver='saga')
    clf_tfidf.fit(X_train_tfidf, y_train)
    y_pred_tfidf = clf_tfidf.predict(X_test_tfidf)
    acc_tfidf, f1_tfidf = compute_metrics(y_test, y_pred_tfidf)

    # ----- Word2Vec -----
    logging.info("Training Word2Vec on tokenized training data...")
    sentences = train['tokens'].tolist()
    w2v = Word2Vec(sentences, vector_size=args.vector_size, window=args.window, min_count=args.min_count, sg=args.sg, epochs=args.epochs)

    logging.info("Building sentence vectors (mean pooling)...")
    X_train_w2v = np.vstack([mean_pool_sentence(w2v, toks, args.vector_size) for toks in train['tokens']])
    X_test_w2v = np.vstack([mean_pool_sentence(w2v, toks, args.vector_size) for toks in test['tokens']])

    logging.info("Training LogisticRegression on Word2Vec features...")
    clf_w2v = LogisticRegression(max_iter=1000, solver='saga')
    clf_w2v.fit(X_train_w2v, y_train)
    y_pred_w2v = clf_w2v.predict(X_test_w2v)
    acc_w2v, f1_w2v = compute_metrics(y_test, y_pred_w2v)

    # ----- Combined features -----
    logging.info("Combining TF-IDF (sparse) and W2V (dense) features...")
    X_train_w2v_sp = csr_matrix(X_train_w2v)
    X_test_w2v_sp = csr_matrix(X_test_w2v)
    X_train_comb = hstack([X_train_tfidf, X_train_w2v_sp], format='csr')
    X_test_comb = hstack([X_test_tfidf, X_test_w2v_sp], format='csr')

    logging.info("Training LogisticRegression on combined features...")
    clf_comb = LogisticRegression(max_iter=1000, solver='saga')
    clf_comb.fit(X_train_comb, y_train)
    y_pred_comb = clf_comb.predict(X_test_comb)
    acc_comb, f1_comb = compute_metrics(y_test, y_pred_comb)

    # Results
    results = pd.DataFrame([
        {"model": "tfidf_ngram", "accuracy": acc_tfidf, "f1": f1_tfidf},
        {"model": "word2vec_mean", "accuracy": acc_w2v, "f1": f1_w2v},
        {"model": "combined", "accuracy": acc_comb, "f1": f1_comb},
    ])

    out_csv = os.path.join(args.output_dir, "results_summary.csv")
    results.to_csv(out_csv, index=False)
    logging.info("Saved results summary to %s", out_csv)
    print(results)

    # Optionally save models and vectorizer
    if args.save_models:
        import joblib
        joblib.dump(tfidf, os.path.join(args.output_dir, 'tfidf_vectorizer.joblib'))
        joblib.dump(clf_tfidf, os.path.join(args.output_dir, 'clf_tfidf.joblib'))
        joblib.dump(clf_w2v, os.path.join(args.output_dir, 'clf_w2v.joblib'))
        joblib.dump(clf_comb, os.path.join(args.output_dir, 'clf_comb.joblib'))
        w2v.save(os.path.join(args.output_dir, 'word2vec.model'))
        logging.info("Saved models to %s", args.output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare TF-IDF N-Gram, Word2Vec and combined features on IMDb-like CSV')
    parser.add_argument('--input_csv', required=True, help='Path to CSV file with columns [review,sentiment] or custom names via --text_col/--label_col')
    parser.add_argument('--text_col', default='review', help='Column name for raw text (default: review)')
    parser.add_argument('--label_col', default='sentiment', help='Column name for label (default: sentiment)')
    parser.add_argument('--output_dir', default='outputs', help='Directory to save results and models')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--max_features', type=int, default=50000)
    parser.add_argument('--vector_size', type=int, default=100)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--min_count', type=int, default=5)
    parser.add_argument('--sg', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--save_models', action='store_true')
    args = parser.parse_args()
    main(args)

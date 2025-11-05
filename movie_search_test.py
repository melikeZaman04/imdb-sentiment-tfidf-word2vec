import os
import re
import string
import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.sparse import csr_matrix, hstack

BASE = os.path.join(os.path.dirname(__file__), 'outputs')
TFIDF_PATH = os.path.join(BASE, 'tfidf_vectorizer.joblib')
CLF_TFIDF_PATH = os.path.join(BASE, 'clf_tfidf.joblib')
CLF_W2V_PATH = os.path.join(BASE, 'clf_w2v.joblib')
CLF_COMB_PATH = os.path.join(BASE, 'clf_comb.joblib')
W2V_MODEL_PATH = os.path.join(BASE, 'word2vec.model')


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def mean_pool_sentence(model: Word2Vec, tokens, vector_size):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if len(vecs) == 0:
        return np.zeros(vector_size, dtype=float)
    return np.mean(vecs, axis=0)


def predict_all(text: str, artifacts):
    clean = preprocess_text(text)
    tokens = clean.split()

    X_tfidf = artifacts['tfidf'].transform([clean])
    pred_tfidf = artifacts['clf_tfidf'].predict(X_tfidf)[0]
    proba_tfidf = artifacts['clf_tfidf'].predict_proba(X_tfidf)[0]

    vec_w2v = mean_pool_sentence(artifacts['w2v'], tokens, artifacts['w2v'].vector_size)
    X_w2v = vec_w2v.reshape(1, -1)
    pred_w2v = artifacts['clf_w2v'].predict(X_w2v)[0]
    proba_w2v = artifacts['clf_w2v'].predict_proba(X_w2v)[0]

    X_w2v_sp = csr_matrix(X_w2v)
    X_comb = hstack([X_tfidf, X_w2v_sp], format='csr')
    pred_comb = artifacts['clf_comb'].predict(X_comb)[0]
    proba_comb = artifacts['clf_comb'].predict_proba(X_comb)[0]

    return {
        'tfidf': (pred_tfidf, proba_tfidf),
        'w2v': (pred_w2v, proba_w2v),
        'combined': (pred_comb, proba_comb),
    }


def main():
    outputs = os.path.join(os.path.dirname(__file__), 'outputs')
    tfidf = joblib.load(TFIDF_PATH)
    clf_tfidf = joblib.load(CLF_TFIDF_PATH)
    clf_w2v = joblib.load(CLF_W2V_PATH)
    clf_comb = joblib.load(CLF_COMB_PATH)
    w2v = Word2Vec.load(W2V_MODEL_PATH)

    artifacts = {'tfidf': tfidf, 'clf_tfidf': clf_tfidf, 'clf_w2v': clf_w2v, 'clf_comb': clf_comb, 'w2v': w2v}

    csv_path = os.path.join(os.path.dirname(__file__), 'data', 'imdb_50k.csv')
    title = input('Enter movie title to search (e.g. I AM CURIOUS-YELLOW): ').strip()
    if not os.path.exists(csv_path):
        print('Dataset not found at', csv_path)
        return

    df = pd.read_csv(csv_path)
    if 'review' not in df.columns:
        print('CSV does not have a review column')
        return

    mask = df['review'].astype(str).str.contains(title, case=False, na=False)
    matches = df.loc[mask, 'review'].tolist()
    print('Found', len(matches), 'matches')
    if len(matches) == 0:
        return

    # aggregate
    pos_means = {'tfidf': [], 'w2v': [], 'combined': []}
    for r in matches[:500]:
        res = predict_all(r, artifacts)
        pos_means['tfidf'].append(res['tfidf'][1][1])
        pos_means['w2v'].append(res['w2v'][1][1])
        pos_means['combined'].append(res['combined'][1][1])

    print('Aggregate positive probabilities (mean):')
    print({k: float(np.mean(v)) for k, v in pos_means.items()})

    feature_names = tfidf.get_feature_names_out()
    X = tfidf.transform([preprocess_text(x) for x in matches[:500]])
    coef = clf_tfidf.coef_.ravel()
    contribs = np.mean(X.toarray() * coef, axis=0)
    top_pos_idx = np.argsort(-contribs)[:10]
    top_neg_idx = np.argsort(contribs)[:10]

    print('\nTop TF-IDF positive contributing n-grams:')
    for i in top_pos_idx:
        print(f'{feature_names[i]} — {contribs[i]:.4f}')

    print('\nTop TF-IDF negative contributing n-grams:')
    for i in top_neg_idx:
        print(f'{feature_names[i]} — {contribs[i]:.4f}')


if __name__ == '__main__':
    main()

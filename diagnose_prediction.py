import os
import joblib
import numpy as np
from scipy.sparse import csr_matrix

BASE = os.path.join(os.path.dirname(__file__), 'outputs')
TFIDF_PATH = os.path.join(BASE, 'tfidf_vectorizer.joblib')
CLF_TFIDF_PATH = os.path.join(BASE, 'clf_tfidf.joblib')
CLF_W2V_PATH = os.path.join(BASE, 'clf_w2v.joblib')
CLF_COMB_PATH = os.path.join(BASE, 'clf_comb.joblib')
W2V_MODEL_PATH = os.path.join(BASE, 'word2vec.model')

def preprocess(text):
    import re, string
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    tfidf = joblib.load(TFIDF_PATH)
    clf_tfidf = joblib.load(CLF_TFIDF_PATH)
    clf_w2v = joblib.load(CLF_W2V_PATH)
    clf_comb = joblib.load(CLF_COMB_PATH)
    w2v = joblib.load(W2V_MODEL_PATH) if False else None
    # load Word2Vec via gensim
    try:
        from gensim.models import Word2Vec
        w2v = Word2Vec.load(W2V_MODEL_PATH)
    except Exception as e:
        w2v = None

    text = "This movie is very complicated if you want to watch it you have a lot of time is this a boring"
    print('Input:', text)
    clean = preprocess(text)
    print('Clean:', clean)

    X_tfidf = tfidf.transform([clean])
    pred = clf_tfidf.predict(X_tfidf)[0]
    proba = clf_tfidf.predict_proba(X_tfidf)[0]
    print('\nTF-IDF model prediction:', pred, 'proba', proba)

    # feature contributions
    feature_names = tfidf.get_feature_names_out()
    coefs = clf_tfidf.coef_.ravel()
    x = X_tfidf.toarray().ravel()
    contrib = x * coefs
    nz_idx = np.where(x > 0)[0]
    items = [(feature_names[i], x[i], coefs[i], contrib[i]) for i in nz_idx]
    items_sorted = sorted(items, key=lambda t: -t[3])
    print('\nTop positive TF-IDF contributions:')
    for f, val, c, cont in items_sorted[:10]:
        print(f'{f:30s} tfidf:{val:.3f} coef:{c:.4f} contrib:{cont:.4f}')
    print('\nTop negative TF-IDF contributions:')
    for f, val, c, cont in sorted(items, key=lambda t: t[3])[:10]:
        print(f'{f:30s} tfidf:{val:.3f} coef:{c:.4f} contrib:{cont:.4f}')

    # Word2Vec diagnostics: token-wise dot with clf_w2v coef
    toks = clean.split()
    print('\nTokens:', toks)
    if w2v is not None:
        vecs = []
        for t in toks:
            if t in w2v.wv:
                vec = w2v.wv[t]
                vecs.append((t, vec))
        if len(vecs) == 0:
            print('No tokens found in Word2Vec vocab')
        else:
            coef = clf_w2v.coef_.ravel()
            scores = []
            for t, vec in vecs:
                score = float(np.dot(coef, vec))
                scores.append((t, score))
            print('\nWord contributions (higher -> towards positive):')
            for t, s in sorted(scores, key=lambda x: -x[1]):
                print(f'{t:15s} score:{s:.4f}')
            # nearest neighbors for 'boring'
            if 'boring' in w2v.wv:
                print('\nNearest to "boring":', w2v.wv.most_similar('boring', topn=8))
    else:
        print('Word2Vec model not available for diagnostics')

    # Combined: show TF-IDF part contributions
    print('\nCombined model decision breakdown (TF-IDF part)')
    comb_coef = clf_comb.coef_.ravel()
    n_tf = X_tfidf.shape[1]
    comb_tfidf_coef = comb_coef[:n_tf]
    comb_contrib = x * comb_tfidf_coef
    items_c = [(feature_names[i], x[i], comb_tfidf_coef[i], comb_contrib[i]) for i in nz_idx]
    print('\nTop combined TF-IDF positive contributions:')
    for f, val, c, cont in sorted(items_c, key=lambda t: -t[3])[:10]:
        print(f'{f:30s} tfidf:{val:.3f} coef:{c:.4f} contrib:{cont:.4f}')


if __name__ == '__main__':
    main()

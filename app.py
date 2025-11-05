import os
import joblib
import streamlit as st
import numpy as np
import re
import string
import pandas as pd
from gensim.models import Word2Vec
from scipy.sparse import csr_matrix, hstack

BASE = os.path.join(os.path.dirname(__file__), 'outputs')
TFIDF_PATH = os.path.join(BASE, 'tfidf_vectorizer.joblib')
CLF_TFIDF_PATH = os.path.join(BASE, 'clf_tfidf.joblib')
CLF_W2V_PATH = os.path.join(BASE, 'clf_w2v.joblib')
CLF_COMB_PATH = os.path.join(BASE, 'clf_comb.joblib')
W2V_MODEL_PATH = os.path.join(BASE, 'word2vec.model')


@st.cache_resource
def load_artifacts():
    artifacts = {}
    artifacts['tfidf'] = joblib.load(TFIDF_PATH)
    artifacts['clf_tfidf'] = joblib.load(CLF_TFIDF_PATH)
    artifacts['clf_w2v'] = joblib.load(CLF_W2V_PATH)
    artifacts['clf_comb'] = joblib.load(CLF_COMB_PATH)
    artifacts['w2v'] = Word2Vec.load(W2V_MODEL_PATH)
    return artifacts


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str):
    if not text:
        return []
    return text.split()


def mean_pool_sentence(model: Word2Vec, tokens, vector_size):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if len(vecs) == 0:
        return np.zeros(vector_size, dtype=float)
    return np.mean(vecs, axis=0)


def predict_all(text: str, artifacts):
    clean = preprocess_text(text)
    tokens = tokenize(clean)

    # TF-IDF
    X_tfidf = artifacts['tfidf'].transform([clean])
    pred_tfidf = artifacts['clf_tfidf'].predict(X_tfidf)[0]
    proba_tfidf = artifacts['clf_tfidf'].predict_proba(X_tfidf)[0]

    # Word2Vec mean
    vec_w2v = mean_pool_sentence(artifacts['w2v'], tokens, artifacts['w2v'].vector_size)
    X_w2v = vec_w2v.reshape(1, -1)
    pred_w2v = artifacts['clf_w2v'].predict(X_w2v)[0]
    proba_w2v = artifacts['clf_w2v'].predict_proba(X_w2v)[0]

    # Combined
    X_w2v_sp = csr_matrix(X_w2v)
    X_comb = hstack([X_tfidf, X_w2v_sp], format='csr')
    pred_comb = artifacts['clf_comb'].predict(X_comb)[0]
    proba_comb = artifacts['clf_comb'].predict_proba(X_comb)[0]

    # Map numeric labels to strings (assume 0: negative, 1: positive)
    label_map = {0: 'negative', 1: 'positive'}

    return {
        'tfidf': (label_map.get(int(pred_tfidf), str(pred_tfidf)), proba_tfidf),
        'w2v': (label_map.get(int(pred_w2v), str(pred_w2v)), proba_w2v),
        'combined': (label_map.get(int(pred_comb), str(pred_comb)), proba_comb),
    }


def format_proba(p):
    # expects array [prob_neg, prob_pos]
    if len(p) >= 2:
        return f"neg: {p[0]:.3f}, pos: {p[1]:.3f}"
    return str(p)


def main():
    # Page config and theme-like CSS (soft pastel, more white space, card UI)
    st.set_page_config(page_title='IMDb Sentiment — TF‑IDF vs Word2Vec', layout='wide')

    # Inject custom CSS to create a clean, professional pastel theme
    st.markdown(
        """
        <style>
        /* Page background */
        .stApp { background: linear-gradient(180deg, #fbfdff 0%, #f7fbfc 100%); }
        /* Container spacing */
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        /* Card style for result panels */
        .card { background: #ffffff; border-radius: 14px; padding: 18px; box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06); }
        .title { font-family: 'Inter', sans-serif; color: #0f172a; font-weight:700; font-size:28px; }
        .subtitle { color: #334155; margin-bottom: 1rem; }
        .stButton>button { background: linear-gradient(90deg,#bae6fd,#c7f9d9); color: #042; border: none; padding: 8px 14px; border-radius: 10px; }
        .model-name { font-weight: 700; color: #0f172a; margin-bottom: 6px; }
        .prob-text { color: #475569; font-size: 0.95rem; }
        .positive { color: #065f46; font-weight:700; }
        .negative { color: #7f1d1d; font-weight:700; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.markdown('<div class="title">IMDb Sentiment — TF‑IDF vs Word2Vec</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtitle">Compare three lightweight models (TF‑IDF, Word2Vec mean pooling, and their combination).</div>', unsafe_allow_html=True)
    with header_col2:
        st.markdown('<div style="text-align:right"><img src="https://raw.githubusercontent.com/github/explore/main/topics/nlp/nlp.png" width="64" alt="nlp"/></div>', unsafe_allow_html=True)

    artifacts = load_artifacts()

    # Movie search area (search dataset for reviews mentioning a movie title)
    st.markdown('### Search a movie from the dataset')
    movie_title = st.text_input('Which movie shall we inspect?', value='I AM CURIOUS-YELLOW')
    if st.button('Search movie') and movie_title.strip():
        csv_path = os.path.join(os.path.dirname(__file__), 'data', 'imdb_50k.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if 'review' in df.columns:
                mask = df['review'].astype(str).str.contains(movie_title, case=False, na=False)
                matches = df.loc[mask, 'review'].tolist()
            else:
                matches = []

            if len(matches) == 0:
                st.warning('No reviews found for that movie in the local dataset. You can paste a review below to analyze it.')
            else:
                st.success(f'Found {len(matches)} matching reviews (showing up to 5 examples)')
                # show examples
                for i, r in enumerate(matches[:5]):
                    st.markdown(f'**Example {i+1}:**')
                    st.write(r[:800] + ('...' if len(r) > 800 else ''))

                # aggregate predictions
                pos_means = {'tfidf': [], 'w2v': [], 'combined': []}
                for r in matches[:500]:
                    res = predict_all(r, artifacts)
                    pos_means['tfidf'].append(res['tfidf'][1][1])
                    pos_means['w2v'].append(res['w2v'][1][1])
                    pos_means['combined'].append(res['combined'][1][1])

                st.markdown('**Aggregate positive probabilities (mean)**')
                st.write({k: float(np.mean(v)) for k, v in pos_means.items()})

                # TF-IDF aggregated contributions
                tfidf = artifacts['tfidf']
                clf_tfidf = artifacts['clf_tfidf']
                feature_names = tfidf.get_feature_names_out()
                X = tfidf.transform([re.sub(r"\s+", ' ', preprocess_text(x)) for x in matches[:500]])
                coef = clf_tfidf.coef_.ravel()
                # per-feature average contribution across matched reviews
                contribs = np.mean(X.toarray() * coef, axis=0)
                top_pos_idx = np.argsort(-contribs)[:10]
                top_neg_idx = np.argsort(contribs)[:10]

                st.markdown('**Top TF‑IDF positive contributing n‑grams**')
                for i in top_pos_idx:
                    st.write(f'{feature_names[i]} — contrib: {contribs[i]:.4f}')

                st.markdown('**Top TF‑IDF negative contributing n‑grams**')
                for i in top_neg_idx:
                    st.write(f'{feature_names[i]} — contrib: {contribs[i]:.4f}')

                # Show aggregate bar chart
                chart_df = pd.DataFrame({
                    'model': ['tfidf', 'w2v', 'combined'],
                    'pos_prob_mean': [float(np.mean(pos_means['tfidf'])), float(np.mean(pos_means['w2v'])), float(np.mean(pos_means['combined']))]
                }).set_index('model')
                st.markdown('**Aggregate positive probability (mean) — chart**')
                st.bar_chart(chart_df)

                # Per-example explanations toggle
                if st.checkbox('Show explanations for up to 3 sample reviews'):
                    for i, r in enumerate(matches[:3]):
                        st.markdown(f'---\n**Sample {i+1}**')
                        st.write(r[:1000] + ('...' if len(r) > 1000 else ''))
                        # TF-IDF contributions for this example
                        X_i = tfidf.transform([preprocess_text(r)])
                        x = X_i.toarray().ravel()
                        nz = np.where(x > 0)[0]
                        items = [(feature_names[j], x[j], coef[j], x[j] * coef[j]) for j in nz]
                        items_pos = sorted(items, key=lambda t: -t[3])[:8]
                        items_neg = sorted(items, key=lambda t: t[3])[:8]
                        st.markdown('Top TF‑IDF positive contributions:')
                        for f, val, c, cont in items_pos:
                            st.write(f'{f} — tfidf:{val:.3f}, coef:{c:.4f}, contrib:{cont:.4f}')
                        st.markdown('Top TF‑IDF negative contributions:')
                        for f, val, c, cont in items_neg:
                            st.write(f'{f} — tfidf:{val:.3f}, coef:{c:.4f}, contrib:{cont:.4f}')

                        # Word2Vec token scores
                        toks = tokenize(preprocess_text(r))
                        w2v = artifacts['w2v']
                        clf_w2v = artifacts['clf_w2v']
                        wcoef = clf_w2v.coef_.ravel()
                        token_scores = []
                        for tkn in toks:
                            if tkn in w2v.wv:
                                token_scores.append((tkn, float(np.dot(wcoef, w2v.wv[tkn]))))
                        if token_scores:
                            st.markdown('Word2Vec token scores (higher => contributes to POSITIVE)')
                            for tkn, sc in sorted(token_scores, key=lambda x: -x[1])[:12]:
                                st.write(f'{tkn} — {sc:.4f}')
                            # show nearest for the most negative token if available
                            neg_token = sorted(token_scores, key=lambda x: x[1])[0][0]
                            if neg_token in w2v.wv:
                                nns = w2v.wv.most_similar(neg_token, topn=6)
                                st.markdown(f'Nearest words to `{neg_token}`:')
                                st.write(nns)
                        else:
                            st.write('No tokens from this review are in the Word2Vec vocabulary.')

    # Input area
    st.markdown('### Enter a movie review')
    # provide an accessible label but keep it visually collapsed
    review = st.text_area('Review input', value='This movie was fantastic! Great acting and story.', height=160, label_visibility='collapsed')

    # Action
    if st.button('Predict'):
        with st.spinner('Predicting...'):
            results = predict_all(review, artifacts)

        # Display results in 3 cards
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-name">TF‑IDF (N‑Gram)</div>', unsafe_allow_html=True)
            pred_label, proba = results['tfidf']
            label_cls = 'positive' if pred_label == 'positive' else 'negative'
            st.markdown(f'<div style="font-size:20px;">Prediction: <span class="{label_cls}">{pred_label.upper()}</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prob-text">Probabilities: {format_proba(proba)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-name">Word2Vec (Mean Pool)</div>', unsafe_allow_html=True)
            pred_label, proba = results['w2v']
            label_cls = 'positive' if pred_label == 'positive' else 'negative'
            st.markdown(f'<div style="font-size:20px;">Prediction: <span class="{label_cls}">{pred_label.upper()}</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prob-text">Probabilities: {format_proba(proba)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c3:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-name">Combined (TF‑IDF + W2V)</div>', unsafe_allow_html=True)
            pred_label, proba = results['combined']
            label_cls = 'positive' if pred_label == 'positive' else 'negative'
            st.markdown(f'<div style="font-size:20px;">Prediction: <span class="{label_cls}">{pred_label.upper()}</span></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prob-text">Probabilities: {format_proba(proba)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)



if __name__ == '__main__':
    main()

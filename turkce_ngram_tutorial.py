# Türkçe N-Gram öğretici script
# Bu script Jupyter hücresinde yaptığımız işlemlerin eşdeğerini çalıştırır ve
# görselleri images/ klasörüne kaydeder.
import os
import re
import string
from collections import Counter
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sns.set(style="whitegrid")

# Paths
BASE_DIR = r"c:\Users\zaman\OneDrive\Desktop\linkedIn"
IMAGES_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

# Küçük Türkçe korpus
corpus = [
    "Filmi gerçekten çok beğendim, oyunculuklar mükemmeldi.",
    "Hikaye güzeldi ama tempo biraz yavaştı.",
    "Senaryoda boşluklar vardı, beklentimi karşılamadı.",
    "Görsellik müthiş; sahneler çok etkileyiciydi.",
    "Müzikler filmi güçlendiriyordu, tavsiye ederim.",
    "Aksiyon sahneleri iyiydi fakat karakter gelişimi zayıftı.",
    "Sürükleyici bir yapım; kesinlikle izlemeye değer.",
    "Dialoglar doğal ve akıcı değildi, bazı yerler yapay hissettirdi.",
    "Beni eğlendirdi, keyifli vakit geçirmek için ideal.",
    "Kurgu daha iyi olabilirdi; bazı bölümler kopuktu."
]

# Basit ön işleme
turkish_stopwords = { 've', 'ile', 'da', 'de', 'ki', 'bu', 'o', 'bir', 'bazı', 'için', 'çok', 'ama' }

def preprocess(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[\r\n]+", " ", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in turkish_stopwords]
    return tokens

tokenized = [preprocess(s) for s in corpus]
df = pd.DataFrame({'text': corpus, 'tokens': tokenized})
print(df.head())

# Manuel n-gram fonksiyonları

def generate_ngrams(tokens: List[str], n: int) -> List[tuple]:
    if n <= 0:
        return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def ngram_frequencies(token_lists: List[List[str]], n: int, top_k: int = 20):
    cnt = Counter()
    for tokens in token_lists:
        for ng in generate_ngrams(tokens, n):
            cnt[' '.join(ng)] += 1
    return cnt.most_common(top_k)

print('\nManual top unigrams:', ngram_frequencies(tokenized, 1, top_k=10))
print('Manual top bigrams:', ngram_frequencies(tokenized, 2, top_k=10))

# scikit-learn ile top n-gram'lar

def top_ngrams_with_vectorizer(texts, ngram_range=(1,1), top_k=15, use_tfidf=False, stop_words=None):
    if use_tfidf:
        vect = TfidfVectorizer(ngram_range=ngram_range, tokenizer=lambda s: preprocess(s), token_pattern=None, stop_words=stop_words)
    else:
        vect = CountVectorizer(ngram_range=ngram_range, tokenizer=lambda s: preprocess(s), token_pattern=None, stop_words=stop_words)
    X = vect.fit_transform(texts)
    sums = np.asarray(X.sum(axis=0)).ravel()
    features = np.array(vect.get_feature_names_out())
    indices = np.argsort(sums)[::-1][:top_k]
    top_features = features[indices]
    top_counts = sums[indices]
    return pd.DataFrame({'ngram': top_features, 'score': top_counts})

# Hesapla
top_uni = top_ngrams_with_vectorizer(corpus, ngram_range=(1,1), top_k=10, use_tfidf=False)
top_bi = top_ngrams_with_vectorizer(corpus, ngram_range=(2,2), top_k=10, use_tfidf=False)
top_tri = top_ngrams_with_vectorizer(corpus, ngram_range=(3,3), top_k=10, use_tfidf=False)

print('\nTop unigrams (Count):')
print(top_uni)

# Plot ve kaydetme fonksiyonu

def plot_and_save(df_ngrams: pd.DataFrame, title: str, fname: str, figsize=(8,4)):
    plt.figure(figsize=figsize)
    sns.barplot(data=df_ngrams, x='score', y='ngram', palette='viridis')
    plt.title(title)
    plt.xlabel('Count / TF-IDF score')
    plt.ylabel('N-gram')
    out_path = os.path.join(IMAGES_DIR, fname)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print('Saved:', out_path)

plot_and_save(top_uni, 'Top Unigrams (Count)', 'top_unigrams.png')
plot_and_save(top_bi, 'Top Bigrams (Count)', 'top_bigrams.png')
plot_and_save(top_tri, 'Top Trigrams (Count)', 'top_trigrams.png')

# TF-IDF örneği
top_uni_tfidf = top_ngrams_with_vectorizer(corpus, ngram_range=(1,1), top_k=10, use_tfidf=True)
print('\nTop unigrams (TF-IDF):')
print(top_uni_tfidf)
plot_and_save(top_uni_tfidf, 'Top Unigrams (TF-IDF)', 'top_unigrams_tfidf.png')

print('\nİşlem tamamlandı. Görseller images/ klasörüne kaydedildi.')

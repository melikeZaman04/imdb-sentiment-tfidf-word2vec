# run_word2vec.py
# Trains a Word2Vec model on a small sample corpus, saves model and visualizations to images/
import os
import re
import string
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec

sns.set(style='whitegrid')

BASE_DIR = r"c:\Users\zaman\OneDrive\Desktop\linkedIn"
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
os.makedirs(IMAGES_DIR, exist_ok=True)

# Sample English corpus (from the notebook)
sentences = [
    'I absolutely loved this movie, the acting was superb and the story was touching.',
    'The plot was predictable and boring, I expected more from the director.',
    'An outstanding performance by the lead actor, highly recommended!',
    'Not my cup of tea: slow pacing and weak dialogue.',
    'A delightful film with stunning visuals and a great soundtrack.',
    'Poor script and underdeveloped characters made it hard to follow.',
    'A heartfelt story that moved me to tears, wonderful direction.',
    'Mediocre at best; some moments are good but the film lacks cohesion.',
    'Fantastic cinematography but the narrative felt rushed.',
    'A charming and witty film with memorable lines and characters.'
]

# Simple preprocessing
import re
import string

def simple_preprocess(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[\r\n]+", " ", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    return tokens

sent_token_lists = [simple_preprocess(s) for s in sentences]

# Train Word2Vec
w2v_params = dict(vector_size=100, window=5, min_count=1, sg=1, epochs=100)
print('Training Word2Vec with params:', w2v_params)
model = Word2Vec(sent_token_lists, **w2v_params)

# Save model
model_path = os.path.join(IMAGES_DIR, 'word2vec.model')
model.save(model_path)
print('Saved model to', model_path)

# Show most similar examples
queries = ['film', 'story', 'acting', 'boring', 'fantastic']
for q in queries:
    if q in model.wv:
        print('\nMost similar to', q, ':', model.wv.most_similar(q, topn=5))
    else:
        print('\nQuery OOV:', q)

# Visualize embeddings for top frequent words
from collections import Counter
all_tokens = [t for tokens in sent_token_lists for t in tokens]
freq = Counter(all_tokens)
top_words = [w for w, _ in freq.most_common(40) if w in model.wv]
word_vecs = np.array([model.wv[w] for w in top_words])

pca = PCA(n_components=min(30, word_vecs.shape[1]))
vecs_pca = pca.fit_transform(word_vecs)
tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
vecs_2d = tsne.fit_transform(vecs_pca)

plt.figure(figsize=(10,8))
plt.scatter(vecs_2d[:,0], vecs_2d[:,1], s=60, alpha=0.8)
for i, w in enumerate(top_words):
    plt.text(vecs_2d[i,0]+0.01, vecs_2d[i,1]+0.01, w, fontsize=9)
plt.title('Word2Vec embeddings (PCA -> t-SNE)')
plt.xlabel('TSNE-1')
plt.ylabel('TSNE-2')
out_tsne = os.path.join(IMAGES_DIR, 'word2vec_tsne.png')
plt.tight_layout(); plt.savefig(out_tsne); plt.close()
print('Saved TSNE plot to', out_tsne)

# Sentence vectors (mean of word vectors) and similarity matrix
sent_vectors = []
for toks in sent_token_lists:
    vecs = [model.wv[t] for t in toks if t in model.wv]
    if len(vecs)==0:
        sent_vectors.append(np.zeros(model.vector_size))
    else:
        sent_vectors.append(np.mean(vecs, axis=0))
sent_vectors = np.vstack(sent_vectors)
sim_matrix = cosine_similarity(sent_vectors)

# Save heatmap
plt.figure(figsize=(8,6))
sns.heatmap(sim_matrix, annot=True, fmt='.2f', cmap='coolwarm', xticklabels=False, yticklabels=False)
plt.title('Sentence cosine similarity')
out_sim = os.path.join(IMAGES_DIR, 'sentence_similarity.png')
plt.tight_layout(); plt.savefig(out_sim); plt.close()
print('Saved sentence similarity heatmap to', out_sim)

print('\nDone.')

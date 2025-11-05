 # N‑Gram ve Word2Vec — Öğrenme ve Deney Projesi

 Bu depo, N‑Gram (Count / TF‑IDF) gösterimleri ile Word2Vec gömme (embedding) modellerini karşılaştırmak ve birlikte kullanarak cümle benzerlikleri, görselleştirmeler ve basit çıkarımlar yapmak için hazırlanmış öğretici bir çalışma içerir.

 Özeti kısa: küçük bir offline örnek veri kümesi üzerinde Türkçe ve İngilizce örnekler kullandık, N‑Gram frekans/TF‑IDF tabloları çıkardık, görseller ürettik ve Word2Vec ile kelime/cümle gömmeleri oluşturarak t‑SNE görselleştirmesi ve cümle benzerlikleri hesapladık.

 ## Depodaki önemli dosyalar
 - `ngram_word2vec_notebook.ipynb` — Ana Jupyter not defteri (öğretici). Bazı hücreler üzerinde onarım yapıldı; papermill ile otomatik çalıştırma sırasında eski bozuk hücrelerden kaynaklı bir hata görülebilir. Not: repository içinde çalıştırılabilir script'ler mevcut (aşağıya bakın).
 - `turkce_ngram_tutorial.py` — Notebook'taki Türkçe N‑Gram hücresinin birebir çalışan script hâli. `images/` klasörüne `top_unigrams.png`, `top_bigrams.png`, `top_trigrams.png`, `top_unigrams_tfidf.png` gibi görseller kaydeder.
 - `run_word2vec.py` — İngilizce örnek cümleler üzerinde Word2Vec eğitir, modeli kaydeder ve `word2vec_tsne.png` ile `sentence_similarity.png` dosyalarını üretir.
 - `temp_cell1.py` — Notebook'un ilk hücresinden alınmış doğrulanmış bir kopya (debug / hızlı test amaçlı).
 - `images/` — Üretilmiş tüm görseller bu dizinde saklanır.

 ## Gereksinimler
 - Python 3.8+ (test ortamı: venv)
 - Gerekli paketler: `numpy pandas scikit-learn gensim matplotlib seaborn` (notebook içinde eksik paketler için koşullu yükleme de var)

 ## Hızlı başlat (Windows / PowerShell)
 1) Sanal ortam oluşturup aktifleştirme (opsiyonel ama önerilir):

 ```powershell
 python -m venv .venv; .\.venv\Scripts\Activate.ps1
 python -m pip install --upgrade pip
 ```

 2) Gerekli paketleri yükleyin:

 ```powershell
 pip install numpy pandas scikit-learn gensim matplotlib seaborn
 ```

 3) Türkçe N‑Gram görsellerini oluştur (hızlı):

 ```powershell
 python .\turkce_ngram_tutorial.py
 ```

 4) Word2Vec modelini eğitip görselleri oluştur:

 ```powershell
 python .\run_word2vec.py
 ```

 5) (İsteğe bağlı) Notebooks'u çalıştırma: Jupyter Lab/Notebook açıp `ngram_word2vec_notebook.ipynb` dosyasını çalıştırabilirsiniz. Not: otomatik çalıştırma araçları (papermill) ile eski bozuk hücrelerden ötürü daha önce bir SyntaxError raporlandı; eğer papermill ile otomatik çalıştırma isterseniz önce kernel ve notebook içeriğinin güncellendiğinden emin olun veya scriptleri doğrudan çalıştırın.

 ## Çıktılar (images/)
 - top_unigrams.png
 - top_bigrams.png
 - top_trigrams.png
 - top_unigrams_tfidf.png
 - word2vec_tsne.png
 - sentence_similarity.png

 ## Kısa bulgular ve notlar
 - N‑Gram'lar (Count / TF‑IDF) metindeki sık tekrar eden kelime ve ifadeleri hızlıca ortaya çıkarır — sınıflandırma ve özellik mühendisliği için değerlidir.
 - Word2Vec, kelimelerin bağlamsal benzerliğini yakalar; t‑SNE görselleştirmesi, bağlamsal kümeleri görsel olarak sergilemeye yardımcı olur.
 - Basit yöntem olarak kelime vektörlerinin ortalaması cümle vektörü elde etmek için işe yarar; küçük veri setlerinde makul sonuçlar verir.

 ## Geliştirme & İyileştirme önerileri
 - Daha büyük veri: IMDb veya haber verisiyle eğitin.
 - Denetimli karşılaştırma: N‑Gram özellikleriyle klasik ML modelleri (Logistic Regression, SVM) ve embedding tabanlı modelleri karşılaştırın.
 - İyileştirmeler: TF‑IDF ağırlıklı vektör ortalaması, Sentence-BERT veya benzeri daha güçlü cümle gömme yöntemleri.

 ## Lisans
 Bu proje MIT lisansı ile paylaşılabilir. Kişisel kullanım ve eğitim amaçlı özgürce kullanabilirsiniz.

 ---
 Created automatically from project scripts and notebook — Türkçe README.
# N-Gram & Word2Vec: Exploring Text Meaning

Unlock the hidden patterns in text — a hands-on, educational notebook that explores N-Gram representations and Word2Vec embeddings, their differences, complementarities, and how to combine them to analyze sentence meaning.

## Abstract / Introduction

This repository contains a Kaggle-style Jupyter notebook, `ngram_word2vec_notebook.ipynb`, that walks through classic and distributional text representations. It demonstrates how Count/TF-IDF N-Gram features and Word2Vec embeddings capture complementary aspects of text: surface-level frequency and deeper contextual semantics. The notebook is designed to be approachable for learners and reproducible on Kaggle or locally.

## Features

- 🔥 Compute and visualize 1- to 3-grams using scikit-learn's `CountVectorizer` and `TfidfVectorizer`.
- 📊 Display top n-grams as frequency tables and bar plots.
- 💡 Train `gensim.models.Word2Vec` with clear explanations of `vector_size`, `window`, `min_count`, and `sg`.
- 📉 Reduce embeddings (PCA → t-SNE) and visualize word vectors in 2D.
- 🧠 Build sentence vectors by averaging Word2Vec vectors and compute cosine similarity matrices.
- 🧭 Bonus semantic cluster plots (e.g., positive vs negative words).

## Technical Stack

- Python 3.x
- numpy, pandas
- scikit-learn
- gensim
- matplotlib, seaborn

Most packages are available in Kaggle environments by default.

## Quickstart

Run locally (Windows / PowerShell):

```powershell
# (optional) create a venv
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pandas scikit-learn gensim matplotlib seaborn
jupyter lab  # or jupyter notebook
```

Open `ngram_word2vec_notebook.ipynb` in Jupyter or upload the notebook to a Kaggle Kernel and run. The notebook uses a small offline example dataset but is ready to be replaced with larger corpora (IMDb, news headlines) for experiments.

## Example Visuals

(Placeholders — generated by the notebook)

- ![Top Unigrams](images/top_unigrams.png)
- ![Top Bigrams](images/top_bigrams.png)
- ![Word2Vec t-SNE](images/word2vec_tsne.png)
- ![Sentence Similarity Heatmap](images/sentence_similarity.png)

## Results Summary & Insights

- N-Gram features reveal frequently used words and multi-word phrases that can be strong surface-level predictors for classification tasks.
- Word2Vec captures contextual similarity: words used in similar contexts have nearby vectors.
- Averaged word embeddings provide a quick way to get sentence-level representations; cosine similarity between these vectors gives reasonable sentence similarity estimates for small datasets.
- Combining N-Gram counts and embeddings often yields stronger downstream models by blending surface patterns and semantics.

## Future Work

- Replace the toy dataset with the full IMDb dataset or other larger corpora.
- Compare classical ML classifiers on N-Gram features vs embedding-based features vs combined features.
- Experiment with TF-IDF-weighted averaging of embeddings and advanced sentence encoders (e.g., Sentence-BERT).

## Author

Created by a data scientist — feel free to adapt and extend.

## License

This project is provided under the MIT License. See `LICENSE` for details.
# ------------------------------
# 1) GEREKLİ KÜTÜPHANELER
# ------------------------------

import nltk  # NLTK: tokenization, stopwords, stemming gibi temel NLP işlemleri
from nltk.tokenize import word_tokenize  # metni kelimelere bölmek için
from nltk.corpus import stopwords  # durdurma kelimeleri (gereksiz kelimeler)
from nltk.stem import SnowballStemmer  # kelimeleri köklerine indirmek için (stemming)
import spacy  # SpaCy: lemmatization ve gelişmiş NLP özellikleri için

# ------------------------------
# 2) NLTK İNDİRMELERİ (ilk çalıştırmada gerekir)
# ------------------------------

nltk.download('punkt')        # tokenization için gerekli
nltk.download('stopwords')    # durdurma kelimeleri için gerekli

# ------------------------------
# 3) SPACY MODELİNİ YÜKLEME
# ------------------------------

nlp = spacy.load("en_core_web_sm")  # İngilizce küçük model (lemmatization, NER vs.)

# ------------------------------
# 4) ÖRNEK METİN
# ------------------------------

text = "Merhaba! NLP öğreniyoruz ve bu gerçekten çok eğlenceli."

# ------------------------------
# 5) TOKENIZATION
# ------------------------------
# Metni kelimelere ayırır (ör: "NLP öğreniyoruz" -> ["NLP", "öğreniyoruz"])

tokens = word_tokenize(text)
print("1) Tokens:", tokens)

# ------------------------------
# 6) STOPWORDS (gereksiz kelimeleri kaldırma)
# ------------------------------

stop_words = stopwords.words("turkish")  # Türkçe durdurma kelimeleri listesi
filtered_tokens = [w for w in tokens if w.lower() not in stop_words]
print("2) Stopwords Removed:", filtered_tokens)

# ------------------------------
# 7) STEMMING (kök bulma)
# ------------------------------

stemmer = SnowballStemmer("turkish")  # Türkçe stemmer
stemmed_tokens = [stemmer.stem(w) for w in filtered_tokens]
print("3) Stems:", stemmed_tokens)

# ------------------------------
# 8) LEMMATIZATION (İngilizce örnek)
# ------------------------------
# SpaCy Türkçe desteklemez, bu yüzden İngilizce örnek kullanıyoruz.

english_text = "I was learning NLP techniques and these methods were very useful."
doc = nlp(english_text)

lemmas = [token.lemma_ for token in doc]
print("4) Lemmas:", lemmas)

# ------------------------------
# 9) TÜM SONUÇLAR
# ------------------------------

print("\n--- Özet ---")
print("Tokens:", tokens)
print("Filtred:", filtered_tokens)
print("Stems:", stemmed_tokens)
print("Lemmas:", lemmas)

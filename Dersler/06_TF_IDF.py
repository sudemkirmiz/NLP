import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
#Bir kelime bir cümlede çok geçiyorsa (TF) puan ver. AMA... Eğer bu kelime diğer tüm cümlelerde de geçiyorsa (IDF) puanını düşür (çünkü sıradandır)
corpus = [
    "Bu elma kırmızıdır.",         # Cümle 1
    "Bu elma çok tatlıdır.",       # Cümle 2
    "Kırmızı araba çok hızlıdır."  # Cümle 3
]

# TfidfVectorizer: Hem sayar hem de istatistiksel önem hesaplar
tfidf_vectorizer = TfidfVectorizer()

# Matematiğe dök
X = tfidf_vectorizer.fit_transform(corpus)

# Tabloyu güzelleştir (Virgülden sonra 4 hane göster)
pd.set_option('display.float_format', lambda x: '%.4f' % x)
df_tfidf = pd.DataFrame(X.toarray(), columns=tfidf_vectorizer.get_feature_names_out())

print("--- TF-IDF MATRİSİ (ÖNEM PUANLARI) ---")
print(df_tfidf)
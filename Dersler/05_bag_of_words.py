import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
#Grameri,sırayı umursamaz. Sadece hangi kelime kaç kere geçmiş ona bakar. Kusuru sırayı kaybetmesi.
# 1. Veri Setimiz (Corpus)
corpus = [
    "Yapay zeka bugün çok popüler.",              # Cümle 1
    "Yapay zeka mühendisleri Python kullanır.",   # Cümle 2
    "Python çok güçlü bir dildir."                # Cümle 3
]

# 2. Motoru Çalıştır: CountVectorizer (Sayma Motoru)
vectorizer = CountVectorizer()

# 3. Öğren ve Çevir (Fit & Transform)
# fit: Tüm kelimeleri öğrenir (Sözlük oluşturur)
# transform: Cümleleri sayısal matrise çevirir
X = vectorizer.fit_transform(corpus)

# 4. Sonucu İnsan Gözüyle Görelim (Pandas Tablosu)
df_bow = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())

print("--- BAG OF WORDS MATRİSİ ---")
print(df_bow)

print("\n--- N-GRAM (Bigram: İkili Gruplar) ---")

# ngram_range=(2, 2): Sadece ikili grupları al (Örn: "Yapay zeka")
ngram_vectorizer = CountVectorizer(ngram_range=(2, 2))
X_ngram = ngram_vectorizer.fit_transform(corpus)

df_ngram = pd.DataFrame(X_ngram.toarray(), columns=ngram_vectorizer.get_feature_names_out())
print(df_ngram)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. VERİ SETİ (EĞİTİM VERİSİ)
# X: Cümleler
X_train = [
    "Futbol maçı çok heyecanlıydı.",       # SPOR
    "Kaleci topu son anda kurtardı.",      # SPOR
    "Hakem penaltı düdüğü çaldı.",         # SPOR
    "Yapay zeka modelleri gelişiyor.",     # TEKNOLOJİ
    "Yeni bilgisayar işlemcisi tanıtıldı.",# TEKNOLOJİ
    "Python ile kodlama yapıyoruz."        # TEKNOLOJİ
]

# y: Etiketler (Kategoriler)
y_train = ["SPOR", "SPOR", "SPOR", "TEKNOLOJİ", "TEKNOLOJİ", "TEKNOLOJİ"]

# 2. MODEL KURULUMU (BORU HATTI / PIPELINE)
# Teknofest'te kod karmaşasını önlemek için "Pipeline" kullanılır.
# Sırayla: Önce TF-IDF yap -> Sonra Naive Bayes ile öğren.
model = make_pipeline(TfidfVectorizer(), MultinomialNB())

# 3. EĞİTİM (FİT)
# Modele veriyi ve cevap anahtarını veriyoruz.
print("Model eğitiliyor...")
model.fit(X_train, y_train)

# 4. TEST ZAMANI (PREDICTION)
# Modelin daha önce HİÇ görmediği cümleler soralım.
yeni_haberler = [
    "Defans oyuncusu kırmızı kart gördü.",  # Beklenen: SPOR
    "Yazılımcılar yeni bir algoritma buldu.", # Beklenen: TEKNOLOJİ
    "Top ağlarla buluştu."                 # Beklenen: SPOR
]

tahminler = model.predict(yeni_haberler)

# 5. SONUÇLARI YAZDIR
print("-" * 40)
for haber, kategori in zip(yeni_haberler, tahminler):
    print(f"HABER: {haber}")
    print(f"TAHMİN: {kategori}")
    print("-" * 40)
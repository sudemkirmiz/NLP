import spacy
from collections import Counter  # SAYMA İŞLEMİ İÇİN ÖZEL ARAÇ
from spacy.lang.tr.stop_words import STOP_WORDS

# 1. Model Hazırlığı
nlp = spacy.blank("tr")

# Stop words listesini modele yüklüyoruz (Ders 2'deki gibi)
for word in STOP_WORDS:
    nlp.vocab[word].is_stop = True

# 2. Analiz Edilecek Veri (Uzun bir metin)
metin = """
Yapay zeka günümüzde çok popüler. Yapay zeka mühendisleri,
doğal dil işleme ve görüntü işleme üzerinde çalışıyor.
Teknofest, Türkiye'nin en büyük teknoloji festivalidir.
Teknofest kapsamında yapay zeka yarışmaları düzenleniyor.
Yarışmaya katılan öğrenciler yapay zeka projeleri geliştiriyor.
"""

# 3. İşleme (Hepsini küçük harfe çevirip işliyoruz)
# lower() yapmazsak "Yapay" ve "yapay" iki farklı kelime sayılır!
doc = nlp(metin.lower())

# 4. TEMİZLİK VE FİLTRELEME
# Stop word olmayan VE noktalama olmayan kelimeleri listeye at
kelime_listesi = [token.text for token in doc if not token.is_stop and not token.is_punct and not token.text.strip() == ""]

# 5. SAYMA (Counter Kullanımı)
# Counter, listeyi alır ve { 'kelime': sayı } şeklinde sözlük oluşturur.
frekanslar = Counter(kelime_listesi)

# 6. SONUÇLARI GÖSTERME
print(f"{'KELİME':<20} {'TEKRAR SAYISI'}")
print("-" * 35)

# most_common(5) -> En çok geçen 5 kelimeyi getirir
for kelime, sayi in frekanslar.most_common(5):
    print(f"{kelime:<20} {sayi}")
import spacy
# 1. Türkçe'nin gereksiz kelime listesini (sözlüğünü) çağırıyoruz
from spacy.lang.tr.stop_words import STOP_WORDS

# 2. Boş modeli yüklüyoruz
nlp = spacy.blank("tr")

# 3. ÖNEMLİ ADIM: Modelimize bu kelimelerin "stop word" olduğunu öğretiyoruz.
# Boş model (blank) geldiği için, kelime hazinesi boştur.
# Biz ona "Bak bu listedeki her şey yasaklı kelimedir" diyoruz.
for word in STOP_WORDS:
    nlp.vocab[word].is_stop = True

# 4. Analiz edilecek cümle
metin = "Ben ve arkadaşım okula gittik ama ders boştu. Çünkü hoca gelmemişti."
doc = nlp(metin)

print(f"{'KELİME':<15} {'DURUM':<15}")
print("-" * 30)

# 5. Kelimeleri kontrol ediyoruz
for token in doc:
    if token.is_stop:
        durum = "⛔ ATILACAK" # Stop word ise
    else:
        durum = "✅ KALACAK"  # Değilse
    
    # Noktalama işaretlerini de görsel olarak belirtelim
    if token.is_punct:
        durum = "⛔ NOKTALAMA"

    print(f"{token.text:<15} {durum:<15}")

print("-" * 30)

# 6. TEMİZLİK (FİLTRASYON)
# List Comprehension (Python'un sihirli listesi) kullanıyoruz
temiz_kelimeler = [token.text for token in doc if not token.is_stop and not token.is_punct]

print("ORİJİNAL CÜMLE:", metin)
print("TEMİZ CÜMLE:   ", " ".join(temiz_kelimeler))
import spacy

# Hata yönetimi ile model yükleme
try:
    # Çok dilli modeli deniyoruz
    nlp = spacy.load("xx_ent_wiki_sm")
except:
    print("Model bulunamadı, boş Türkçe model kullanılıyor.")
    nlp = spacy.blank("tr")

# İşlenecek metin
metin = "Merhaba! Bugün NLP öğrenmeye başladım. Bu çok heyecan verici."

# Metni işle
doc = nlp(metin)#metin sadece bir String ama doc bir Object oldu.

# Sonuçları yazdır
print(f"{'TOKEN':<15} {'TÜRÜ (HARF Mİ?)':<20} {'NOKTALAMA MI?'}")
print("-" * 55)

for token in doc:
    print(f"{token.text:<15} {str(token.is_alpha):<20} {token.is_punct}")
#is_alpha (Alphabetical): "Bu token sadece harflerden mi oluşuyor?" diye sorar.

import spacy

# 1. Boş Türkçe modelini yüklüyoruz
nlp = spacy.blank("tr")

# 2. BİZİM SÖZLÜĞÜMÜZ (Normalde bunu yapay zeka yapar, burada mantığı anlamak için biz yapıyoruz)
# Bilgisayara kopya veriyoruz: Hangi kelimenin kökü nedir?
sozluk = {
    "gidiyorum": "git",
    "gittik": "git",
    "gidecek": "git",
    "kitaplar": "kitap",
    "kitabı": "kitap",
    "gözlükçü": "gözlük",  # Dikkat: Kökü "göz" değil "gözlük" aldık.
    "kalem": "kalem",
    "okula":"okul",
    "kütüphaneden":"kütüphane"
}

# 3. Metnimiz
metin = "Ben okula gidiyorum arkadaşım ise kütüphaneden kitabı aldı."
doc = nlp(metin)

print(f"{'KELİME':<15} {'SPACY KÖKÜ':<15} {'GERÇEK KÖK (LEMMA)'}")
print("-" * 50)

# 4. Analiz Döngüsü
for token in doc:
    # Modelin bulduğu kök (Boş model olduğu için kelimenin aynısını verir)
    model_koku = token.lemma_ 
    
    # Bizim sözlüğümüzden kontrol etme (LOOKUP)
    # sozluk.get(kelime, varsayilan) -> Sözlükte varsa kökü al, yoksa kelimenin kendisini al.
    gercek_kok = sozluk.get(token.text.lower(), token.text)
    #token.text.lower(): Önce kelimeyi küçük harfe çevirir ("Gidiyorum" -> "gidiyorum"). Çünkü sözlüğümüzde küçük harfle kayıtlı
    #.get(anahtar, varsayılan): Python sözlüklerinde hata almamak için kullanılır. Bilgisayara diyoruz ki: "Sözlükte 'gidiyorum' var mı? Varsa karşılığını ('git') al. Yoksa (virgülden sonrası), kelimenin orijinal halini bozmadan bırak."
    
    print(f"{token.text:<15} {model_koku:<15} {gercek_kok}")

print("-" * 50)
print("SONUÇ: Bilgisayar artık 'gidiyorum' ve 'gittik' kelimelerinin aynı eylem olduğunu biliyor.")

#Stemming (Gövdeleme): Kelimenin sonunu balta ile keser.
#Lemmatization (Sözlük Hali): Kelimenin dilbilgisi analiziyle anlamlı en küçük birimini bulur.
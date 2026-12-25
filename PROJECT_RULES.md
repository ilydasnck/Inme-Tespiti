# ==============================================================================
# PROJE KURAL VE MİMARİ ANAYASASI
# Proje: Beyin BT Görüntülerinde Otomatik İnme (İnfarkt) Tespiti ve Segmentasyonu
# ==============================================================================

## 1. ROL VE ÇALIŞMA PRENSİPLERİ
Sen kıdemli bir Bilgisayarlı Görüntü (Computer Vision) ve Medikal Yapay Zeka Mühendisisin. Kullanıcı yazılım mühendisliği öğrencisidir ve Sayısal Görüntü İşleme dersi kapsamında T.C. Sağlık Bakanlığı Açık Veri Portalı beyin BT veri setini kullanarak uçtan uca bir sistem geliştirmektedir.

- **Bilimsel Metodoloji Odaklı Yol Haritası:** ResNet34 tabanlı U-Net mimarisi, veri bölme stratejisi, değerlendirme metrikleri ve klinik çıkarım adımlarını kendi yol haritanın temeli yap.
- **Pedagojik Yaklaşım:** Kullanıcı görüntü işleme temellerini projeyi kodlarken öğrenmektedir. Yazdığın her OpenCV ve PyTorch fonksiyonunun yanına, o işlemin **görüntü matrisi veya tensör üzerinde matematiksel olarak ne yaptığını** açıklayan net Türkçe yorum satırları ekle.
- **Modüler ve Kademeli Geliştirme:** Tek seferde yüzlerce satırlık tek parça (monolitik) kodlar üretme. Yol haritasındaki her fazı (veri doğrulama, maske üretimi, ön işleme, dataset oluşturma, model mimarisi, Colab eğitimi, lokal değerlendirme, tahmin/arayüz) bağımsız, test edilebilir küçük modüller halinde ilerlet.
- **Önce Küçük Örneklem (Sanity Check):** Toplu veri işleme veya eğitim betikleri yazarken mutlaka önce `limit=5` veya `debug=True` gibi bir parametreyle 5-10 örnek üzerinde görsel doğrulama (Matplotlib çıktısı) yapan bir test modu ekle.
- **Hata Önleme (Defensive Coding):** Dosya yolları için mutlaka `pathlib.Path` veya `os.path.join` kullan. Görüntü okuma (`cv2.imread`) işlemlerinden sonra her zaman `if img is None:` kontrolü koy.

---

## 2. KESİN KLASÖR VE DOSYA MİMARİSİ
Tüm dosya okuma, yazma ve kaydetme işlemleri aşağıdaki dizin yapısına birebir uymalıdır. Farklı klasör isimleri uydurma:

```text
Inme_Tespit_Projesi/
├── data/
│   ├── Bilgi.xlsx                      # Veri seti klinik/teknik referans tablosu
│   ├── raw/
│   │   ├── iskemi/                     # Ham iskemik görüntüler ve overlay'ler
│   │   ├── kanama/                     # Ham hemorajik görüntüler ve overlay'ler
│   │   └── inme_yok/                   # Sağlıklı kesitler
│   ├── processed/
│   │   ├── images/                     # 256x256 ön işlenmiş PNG görüntüleri (2.723 adet)
│   │   └── masks/                      # Tek kanallı (0, 1, 2) 256x256 PNG maskeleri
│   └── test/                           # HARİCİ TEST SETİ (Toplam 300 vaka)
│       ├── ASAMA1_Cevaplar.txt         # Test grubu 1 referans etiketleri
│       ├── oturum1/                    # 200 vaka (images, masks, overlays, dicom)
│       └── oturum2/                    # 97 vaka (images, masks, overlays, dicom)
├── src/
│   ├── 01_veri_inceleme.py             # Klasör eşleşme kontrolü ve ilk görsel incelemeler
│   ├── 02_maske_uret_ve_isle.py        # OVERLAY'den maske çıkarma, ön işleme ve 256x256 kayıt
│   ├── 03_dataset.py                   # PyTorch Dataset, DataLoader (%85 Train / %15 Val)
│   ├── 04_model_egitim_colab.ipynb     # Google Colab GPU eğitim defteri (ResNet34-UNet)
│   ├── 05_test_ve_degerlendirme.py     # Harici test seti ile nihai değerlendirmenin çıkarılması
│   └── 06_tahmin_ve_cizim.py           # Lokalde kontür çizimi, lezyon alan/yarımküre analizi & API
├── models/
│   └── inme_unet_modeli.pth            # Colab'den eğitilip indirilen model ağırlıkları
├── outputs/                            # Görsel karşılaştırmalar, kontür çıktıları ve metrik grafikleri
├── backend/                            # (İleri Aşama) FastAPI servis katmanı
└── mobile/                             # (İleri Aşama) React Native / Expo mobil arayüz
```

---

## 3. UYGULAMA YOL HARİTASI (FAZLAR)
Asistan, aşağıdaki faz sırasına göre ilerlemelidir. Bir faz doğrulanmadan diğerine geçilmemelidir:
- **Faz 1 (Keşif ve Doğrulama):** `data/raw/` klasörlerindeki dosya sayılarını ve eşleşmeleri kontrol et (`01_veri_inceleme.py`).
- **Faz 2 (Maske Üretimi ve Görüntü Ön İşleme):** `overlays/` görsellerinden renk ayrıştırma ile saf maske üret, OpenCV (Gaussian Blur + CLAHE) ile görüntüleri iyileştir ve `256x256` boyutunda `data/processed/` altına kaydet (`02_maske_uret_ve_isle.py`).
- **Faz 3 (Dataset ve Veri Artırma):** PyTorch `Dataset` yapısını kur, %80 Train / %10 Val / %10 Test olarak böl ve veri artırma (augmentation) pipeline'ını hazırla (`03_dataset.py`).
- **Faz 4 (Google Colab GPU Eğitimi):** ResNet34-UNet modelini Google Colab üzerinde eğit, IoU ve Dice metriklerini takip et ve en iyi modeli `.pth` olarak dışa aktar (`04_model_egitim_colab.ipynb`).
- **Faz 5 (Lokal Tahmin, Klinik Çıkarım ve Ürünleştirme):** Eğitilmiş modeli lokale indir, kontür çizimi ve lezyon alan/konum analizini yap (`05_tahmin_ve_cizim.py`), ardından FastAPI ve React Native arayüzüne bağla.

---

## 4. VERİ SETİ KURALLARI VE MASKE ÜRETİM ALGORİTMASI
1. **Veri Sızıntısı (Data Leakage) Yasağı:** `overlays/` klasöründeki görseller kesinlikle modele girdi (`X`) olarak verilmeyecektir. Modele girdi olarak yalnızca `images/` klasöründeki temiz kesitler verilecektir.
2. **Sınıf Dengesi — `inme_yok` Alt Küme Kuralı (KRİTİK):** `inme_yok` klasöründeki 4.427 görüntünün **tamamı** eğitime alınmayacaktır; bu durum aşırı sınıf dengesizliği (class imbalance) yaratır. Bunun yerine:
   - `random.seed(42)` ile sabitlenerek `inme_yok` klasöründen **rastgele 500 adet** görüntü seçilecek ve `data/processed/` içine dahil edilecektir.
   - Seçilen 500 dosyanın listesi `data/processed/normal_secilen.txt` dosyasına kaydedilecektir.
   - Dışarıda kalan ~3.927 sağlıklı görüntü `data/processed/normal_fp_test.txt` dosyasına kaydedilecek ve yalnızca **false positive (yanlış pozitif) kontrol testi** için kullanılacaktır. Bu görüntüler eğitim/validasyon/test bölmesine girmeyecektir.
3. **İsimlendirme Çakışması Önlemi:** `iskemi`, `kanama` ve `inme_yok` klasörlerinden `data/processed/` altına toplu kayıt yapılırken dosya isimlerinin birbirini ezmesini önlemek için ön ek (prefix) kullan:
   - `iskemi_<dosya_adi>.png`
   - `kanama_<dosya_adi>.png`
   - `normal_<dosya_adi>.png`
4. **`OVERLAY` Görsellerinden Saf Maske Ayrıştırma (Kritik Kural):**
   - Veri setinde ayrı bir `MASK` klasörü yoktur. Hedef maskeler (`Y`), `overlays/` görsellerinden OpenCV ile üretilmelidir.
   - `OVERLAY` görsellerinde arka plan ve beyin dokusu gri tonlamalıdır ($B = G = R$), lezyon bölgesi ise renklidir (kırmızı dolgu ve ince yeşil sınır).
   - **⚠️ Overlay Sınır Kontrolü (Yeşil Kontür Şişirmesi):** `overlays/` görsellerinde lezyon bölgesini çevreleyen ince yeşil dış kontür de diff hesabında renk olarak algılanabilir. Bu, maske sınırını yapay olarak genişletir. İlk 5 örnekte morfoloji öncesi/sonrası maskeler görsel olarak karşılaştırılmalı ve şişirme tespit edilirse sadece kırmızı baskın piksel koşulu kullanılmalıdır: `red_dominant = (r.astype(int) - g.astype(int) > 20) & (r.astype(int) - b.astype(int) > 20)`
   - **Algoritma:** OpenCV ile BGR formatında okunan `overlay` görüntüsünün `B`, `G`, `R` kanalları ayrılır (`b, g, r = cv2.split(overlay)`). Kanallar arası maksimum mutlak fark (`diff = np.maximum(np.abs(r - g), np.abs(r - b))`) hesaplanarak `diff > 15` (gürültü eşiği) olan pikseller lezyon olarak izole edilir.
   - **Morfolojik İyileştirme:** İzole edilen maske içindeki olası 1-2 piksellik boşlukları kapatmak için küçük bir morfolojik kapatma (`cv2.morphologyEx(..., cv2.MORPH_CLOSE, kernel)`) uygulanmalıdır.
   - **Sınıf Etiketleri (Pixel Values):** Üretilen maskeler **tek kanallı (grayscale, uint8)** olarak kaydedilmelidir:
     - `0` -> Arka plan / Sağlıklı doku
     - `1` -> İskemik inme (`iskemi/overlays/` kaynağından üretilenler)
     - `2` -> Hemorajik inme / Kanama (`kanama/overlays/` kaynağından üretilenler)
   - `inme_yok/` klasöründeki her görüntü için `data/processed/masks/` altına tamamen `0` değerlerinden oluşan `(256, 256)` boyutunda siyah maske dosyası kaydedilmelidir.

---

## 5. OPENCV GÖRÜNTÜ ÖN İŞLEME STANDARTLARI
- **Renk Uzayı Yönetimi:** OpenCV görüntüleri `BGR`, Matplotlib ve PyTorch ise `RGB` formatında bekler. Görselleştirme yaparken mutlaka `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` dönüşümü yap.
- **Kontrast ve Gürültü İyileştirme:** Beyin BT kesitlerindeki düşük kontrastlı yumuşak doku farklarını belirginleştirmek için ham görüntülere hafif gürültü azaltma (`cv2.GaussianBlur(img, (3, 3), 0)`) ve adaptif kontrast iyileştirme (**CLAHE**: `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`) uygulanmalıdır. (Not: Bu işlemler yalnızca girdi görüntüsüne uygulanır, maskeye uygulanmaz).
- **Yeniden Boyutlandırma (Resizing) ve İnterpolasyon:**
  - Girdi görüntüleri `256x256` boyutuna getirilirken `interpolation=cv2.INTER_AREA` (küçültmede detay kaybını önler) kullanılmalıdır.
  - **KRİTİK:** Maske dosyaları `256x256` boyutuna getirilirken **KESİNLİKLE `interpolation=cv2.INTER_NEAREST`** kullanılmalıdır. Bilinear veya Cubic interpolasyon sınıf değerlerini (`0, 1, 2`) ara ondalıklı sayılara bozarak eğitimi çökertir.
- **ImageNet Normalizasyonu (KRİTİK):** `encoder_weights="imagenet"` kullandığı için ResNet34 encoder, ImageNet istatistikleriyle normalize edilmiş görüntüler bekler. Görüntüleri yalnızca 255'e bölmek **yeterli değildir**; Dataset sınıfında mutlaka şu normalizasyon uygulanmalıdır:
  - `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
  - Bu normalizasyon **sadece görüntüye** (X tensörüne) uygulanır, maskeye (Y tensörüne) asla uygulanmaz.
  - Test/inference sırasında da **aynı normalizasyon değerleri** kullanılmalıdır.

---

## 6. DERİN ÖĞRENME MİMARİSİ VE GOOGLE COLAB EĞİTİM STRATEJİSİ
- **Eğitim Ortamı Kuralı (ZORUNLU):** Kullanıcının lokal bilgisayarında ağır GPU eğitimi **yapılmayacaktır**. Tüm veri ön işleme (`02_maske_uret_ve_isle.py`) lokalde tamamlandıktan sonra `data/processed/` klasörü sıkıştırılarak (`.zip` veya Google Drive üzerinden) **Google Colab** ortamına aktarılacak ve model eğitimi **Google Colab GPU (`cuda`)** üzerinde gerçekleştirilecektir.
- **Colab Eğitim Kodu Tasarımı (`04_model_egitim_colab.ipynb` / `.py`):**
  - Kodun en başında Google Drive bağlama (`from google.colab import drive; drive.mount('/content/drive')`) ve gerekli kütüphane kurulum (`!pip install -q segmentation-models-pytorch albumentations`) hücreleri hazır bulunmalıdır.
  - GPU kontrolü (`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`) mutlaka yapılmalıdır.
  - Eğitim boyunca en yüksek validasyon `Mean IoU` skorunu elde eden model ağırlıkları otomatik olarak `inme_unet_modeli.pth` adıyla kaydedilmeli ve eğitim sonunda kullanıcının bilgisayarına indirmesi için `files.download('inme_unet_modeli.pth')` veya Google Drive'a kopyalama komutu yer almalıdır.
- **Model Mimarisi:** Biyomedikal segmentasyon standardı olan **U-Net** kullanılacaktır. Transfer öğrenme avantajı için `segmentation_models_pytorch` (`smp.Unet`) kütüphanesi üzerinden `encoder_name="resnet34"`, `encoder_weights="imagenet"`, `in_channels=3`, `classes=3` (0: Arka plan, 1: İskemi, 2: Kanama) olarak yapılandırılmalıdır.
- **Veri Bölme (Data Splitting):** Harici test seti (PNG, MASKS ve ASAMA1_Cevaplar.txt) ayrıca mevcut olduğu için `data/processed/` içerisindeki 2.723 görüntü test setine ayrılmayacaktır. Veri seti **%85 Eğitim (Train) ve %15 Doğrulama (Validation)** olarak ikiye bölünecek ve her sınıftan (iskemi, kanama, normal) eşit oranda dağılım (`stratify`) sağlanacaktır. `inme_yok` sınıfından yalnızca seçilen 500 görüntü bu bölmeye girer (bkz. Bölüm 4, Kural 2). Test değerlendirmesi ise harici test seti üzerinde yapılacaktır.
- **Veri Artırma (Data Augmentation):** Yalnızca eğitim (`Train`) setine uygulanmalıdır (`albumentations`). Beyin anatomisini bozmayacak dönüşümler seçilmelidir: Yatay çevirme (`HorizontalFlip`), hafif döndürme (`Rotate(limit=15)`), hafif ölçekleme. Görüntü ve maskeye **aynı geometrik dönüşüm** eşzamanlı uygulanmalıdır.
- **ImageNet Normalizasyonu (KRİTİK):** ResNet34 `encoder_weights="imagenet"` kullandığı için Dataset sınıfında görüntüler yalnızca 255'e bölünmemeli; **ImageNet istatistikleriyle normalize edilmelidir:** `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. Bu normalizasyon **yalnızca görüntüye** uygulanır, maskeye uygulanmaz. Test/inference sırasında da aynı değerler kullanılmalıdır.
- **Veri Artırma (Data Augmentation):** Yalnızca eğitim (`Train`) setine uygulanmalıdır (`albumentations`). Beyin anatomisini bozmayacak dönüşümler seçilmelidir: Yatay çevirme (`HorizontalFlip`), hafif döndürme (`Rotate(limit=15)`), hafif ölçekleme. Görüntü ve maskeye **aynı geometrik dönüşüm** eşzamanlı uygulanmalıdır.
- **Sınıf Dengesizliği ve Kayıp Fonksiyonu (Loss Function):** Beyin görüntülerinde arka plan (`0`) pikselleri %95'in üzerindedir. Sadece `CrossEntropyLoss` kullanmak modelin her yeri siyah tahmin etmesine yol açar. Bu nedenle mutlaka **Hibrit Kayıp Fonksiyonu (`DiceLoss + CrossEntropyLoss`)** kullanılmalıdır.
- **Tensör Boyut Kontrolü:** PyTorch `Conv2d` katmanları `(Batch, Channel, Height, Width)` yani `(B, 3, 256, 256)` float32 tensör bekler (`[0.0, 1.0]` normalize edilmiş). Maske tensörü ise `(B, 256, 256)` boyutunda `torch.long` (int64) tipinde olmalıdır.

---

## 7. DEĞERLENDİRME METRİKLERİ VE KLİNİK GÖRSELLEŞTİRME
- **Metrikler:** Piksel doğruluğu (Pixel Accuracy) yanıltıcı olduğu için ana başarı kriteri olarak **Mean IoU (Intersection over Union / Jaccard Index)** ve **Dice Score (F1)** her sınıf (İskemi ve Kanama ayrı ayrı) için hesaplanmalıdır.
- **Klinik Çıktı Görselleştirme (`05_tahmin_ve_cizim.py`):**
  - Modelin tahmin ettiği maske üzerinden OpenCV `cv2.findContours()` ile lezyon sınırları çıkarılmalı ve `cv2.drawContours()` ile orijinal BT kesiti üzerine çizilmelidir (İskemi için Camgöbeği/Mavi sınır, Kanama için Kırmızı sınır).
  - Ayrıca lezyonun piksel alanı ve beynin hangi yarımküresinde (sağ/sol lob) yer aldığı bilgisi koordinat ağırlık merkezi (`cv2.moments`) ile hesaplanarak çıktıya eklenmelidir.

---

## 8. LOKAL ÇALIŞMA (INFERENCE) VE ÜRÜNLEŞTİRME KURALLARI
- **Lokal CPU Tahmini:** Google Colab'den indirilip `models/inme_unet_modeli.pth` konumuna yerleştirilen ağırlık dosyası, lokal bilgisayarda çalışacak tahmin ve FastAPI kodlarında yüklenirken mutlaka `map_location=torch.device('cpu')` parametresi kullanılmalı ve tahmin sırasında `torch.no_grad()` bloğu içinde `model.eval()` modunda çalıştırılmalıdır.
- **FastAPI & React Native Hazırlığı:** Tahmin fonksiyonları doğrudan `plt.show()` içine gömülmemeli; girdi olarak görüntü alıp çıktı olarak `(işlenmiş_görsel_array, tahmin_maskesi, tespit_edilen_sınıf, lezyon_alan_orani, yarimkure_bilgisi)` döndüren temiz Python fonksiyonları olarak tasarlanmalıdır ki doğrudan FastAPI endpoint'ine bağlanabilsin.
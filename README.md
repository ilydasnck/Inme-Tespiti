# Beyin BT Görüntülerinde Otomatik İnme Tespiti ve Segmentasyonu

Kontrastsız aksiyel beyin BT (Bilgisayarlı Tomografi) kesitlerinde **normal**, **iskemik inme** (tıkanıklık) ve **hemorajik inme** (kanama) vakalarını tespit eden, lezyon sınırlarını segmentasyonla haritalayan ve sonuçları etkileşimli web arayüzü ile PDF radyoloji raporuna dönüştüren **iki aşamalı kaskad hibrit derin öğrenme** sistemi.

---

## Öne Çıkan Özellikler

- **İki Aşamalı Kaskad Triyaj:** İlk aşama sınıflandırıcı kesiti `Normal` olarak belirlerse segmentasyon adımı baypas edilir; bu sayede sağlıklı beyin kesitlerinde yanlış pozitif (hayali lezyon) çizimi engellenir.
- **Heterojen Ensemble + 5x TTA:** İki farklı mimari ailesini (`DenseNet-121` V1, Focal Loss + Mixup ile eğitilmiş `DenseNet-121` V2 ve 300×300 çözünürlüklü `EfficientNet-B3` V3) **Test-Time Augmentation (5x)** ve **soft voting** ile birleştirir.
- **Klinik Ön İşleme ve DICOM Desteği:** `GaussianBlur(3×3)` + LAB renk uzayında L kanalına **CLAHE** kontrast iyileştirmesi uygular. `.dcm` (DICOM) yüklemelerinde beyin pencereleme (`WL=40`, `WW=80`) yapılır ve hasta meta verileri (`PatientID`, `PatientAge`, `PatientSex`) başlıktan otomatik okunur.
- **Kantitatif Lezyon Analizi:** `ResNet34-UNet` çıktısı üzerinden OpenCV `cv2.findContours()` ile lezyon konturları çizilir; beyin parankim alanına göre lezyon yüzdesi (%) ve `cv2.moments()` ağırlık merkeziyle radyolojik hemisfer konumu (`Sağ Lob` / `Sol Lob` / `Santral`) hesaplanır.
- **Streamlit Klinik Karar Destek Arayüzü:**
  - **Doktor Görünümü:** Triyaj kodu (Yeşil / Sarı / Kırmızı), sınıf olasılık grafiği, ayarlanabilir maske dolgusu/konturu/saydamlığı ve çıkarım modu seçimi (Maksimum Doğruluk / Hızlı Mod).
  - **Geliştirici Modu:** Harici test vakalarında referans maske (Ground Truth) karşılaştırması, sınıf filtresi, anlık IoU/Dice ölçümü, rastgele hatalı tahmin getirici ve model metrik panelleri.
  - **Türkçe PDF Raporu:** `fpdf2` ile A4 formatında hasta bilgileri, triyaj kartı, görsel karşılaştırma ve kantitatif bulguları içeren indirilebilir epikriz raporu.

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A["Ham BT / DICOM (.png, .jpg, .dcm)"] --> B["Ön İşleme\nGaussianBlur + CLAHE\n(DICOM: WL=40, WW=80)"]
    B --> C["Aşama 1: Heterojen Ensemble\nDenseNet-121 (V1/V2, 224x224)\nEfficientNet-B3 (V3, 300x300)\n+ 5x TTA (Soft Voting)"]
    C --> D{"P(İskemi) + P(Kanama)\n>= Karar Eşiği"}
    D -- Hayır --> E["Yeşil Kod · Normal\n(Segmentasyon Baypas)"]
    D -- Evet --> F["Sarı Kod (İskemi) /\nKırmızı Kod (Kanama)"]
    F --> G["Aşama 2: ResNet34-UNet\n(256x256 Segmentasyon)"]
    G --> H["Kontur, Alan (%) ve\nRadyolojik Hemisfer Analizi"]
    E --> I["Streamlit Arayüz &\nTürkçe A4 PDF Raporu"]
    H --> I
```

---

## Deneysel Sonuçlar (300 Vakalık Harici Test Seti)

Test seti 200 (Test Grubu 1) ve 100 (Test Grubu 2) kesit olmak üzere toplam **300** harici vakadan oluşmaktadır: **137 Normal**, **81 İskemik İnme**, **82 Hemorajik İnme (Kanama)**.

### Aşama 1 — Sınıflandırma Performansı

| Model / Strateji | 3-Sınıf Doğruluk | Macro F1 | Normal F1 | İskemi F1 | Kanama F1 (Recall) | İkili (Binary) F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V1 DenseNet-121 (Tekil) | %88.33 | %87.59 | %90.18 | %78.95 | %93.64 (%98.78) | %91.69 |
| V1 + 5x TTA | %89.67 | %89.22 | %90.77 | %81.53 | %95.35 (%100.00) | %92.40 |
| V1 + V2 (Focal+Mixup) + 5x TTA | %90.00 | %89.53 | %91.18 | %82.05 | %95.35 (%100.00) | %92.68 |
| **V1 + V2 + V3 (EffNet-B3) + 5x TTA** | **%90.00** | **%89.61** | **%90.84** | **%81.53** | **%96.47 (%100.00)** | **%92.35** |

*Doğrulama (Validation) Macro F1 skorları: V1 `%96.73`, V2 `%95.58`, V3 `%96.95`.*

### Aşama 2 — Segmentasyon ve Kaskad Performansı (`ResNet34-UNet`)

| Test Bölümü | Vaka | İskemi IoU / Dice | Kanama IoU / Dice | Lezyon Mean IoU | İkili Doğruluk | Duyarlılık | Özgüllük | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test Grubu 1 | 200 | %85.22 / %86.28 | %90.76 / %92.22 | %77.21 | %85.50 | %84.13 | %86.13 | %78.52 |
| Test Grubu 2 | 100 | %66.52 / %70.40 | %88.25 / %91.79 | %57.89 | %84.00 | %84.00 | %0.00* | %91.30 |
| **Birleşik** | **300** | **%78.99 / %80.99** | **%89.92 / %92.08** | **%70.77** | **%85.00** | **%84.05** | **%86.13** | **%85.89** |

*\* Test Grubu 2 raporunda `TN=0` ve `FP=0` olduğu için (negatif sınıf örneği bulunmadığından) özgüllük `%0.00` olarak görünmektedir.*

---

## Veri Seti ve Ön İşleme

- **Kaynak:** [T.C. Sağlık Bakanlığı Açık Veri Portalı — İnme Veri Seti](https://acikveri.saglik.gov.tr/Home/DataSetDetail/1) (`https://acikveri.saglik.gov.tr/Home/DataSetDetail/1`).
- **Sınıf Dengesi:**
  - Segmentasyon veri seti: Tüm `iskemi` ve `kanama` kesitleri ile `random.seed(42)` kullanılarak seçilen **500** `inme_yok` kesiti (%85 Eğitim / %15 Doğrulama, stratified bölme).
  - Sınıflandırma veri seti: Tüm `iskemi` (~1.130) ve `kanama` (~1.093) kesitleri ile rastgele seçilen **1.200** `inme_yok` kesiti (%85 Eğitim / %15 Doğrulama, stratified bölme).
- **Maske Üretimi:** `overlays/` görsellerinden renk kanalı farkı (`diff > 15`), yeşil dış kontür şişmesini önlemek için kırmızı baskın piksel filtresi (`R - G > 20` ve `R - B > 20`) ve morfolojik kapatma (`MORPH_CLOSE`, 3×3) ile tek kanallı (`0`: Arka plan, `1`: İskemi, `2`: Kanama) maskeler üretilir.
- **Yeniden Boyutlandırma ve Normalizasyon:**
  - Girdi görüntüleri `cv2.INTER_AREA`, maskeler kesinlikle `cv2.INTER_NEAREST` ile boyutlandırılır.
  - Tüm modellerde ImageNet normalizasyonu uygulanır: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **Veri Artırma (Yalnızca Eğitim):** Yatay çevirme (`HorizontalFlip`), hafif döndürme (±15°), ölçekleme ve parlaklık/kontrast değişimi (V2/V3'te ek olarak `FocalLoss`, `Mixup`, `GridDistortion`, `GaussNoise`, `CoarseDropout`).

---

## Proje Yapısı

```text
Inme-Tespiti/
├── app.py                                        # Streamlit klinik karar destek arayüzü
├── requirements.txt                              # Python bağımlılıkları
├── PROJECT_RULES.md                              # Mimari ve geliştirme kuralları
├── LICENSE                                       # Apache License 2.0
├── src/
│   ├── 01_veri_inceleme.py                       # Klasör eşleşme ve boyut kontrolü
│   ├── 02_maske_uret_ve_isle.py                  # Overlay'den maske üretimi ve CLAHE ön işleme
│   ├── 03_dataset.py                             # Segmentasyon PyTorch Dataset & DataLoader
│   ├── 04_model_egitim_colab.ipynb               # ResNet34-UNet Colab GPU eğitim defteri
│   ├── 05_test_ve_degerlendirme.py               # Segmentasyon harici test değerlendirmesi
│   ├── 06_tahmin_ve_cizim.py                     # Tekil kesit kontur, alan ve hemisfer analizi
│   ├── 07_siniflandirma_dataset.py               # Sınıflandırma PyTorch Dataset & DataLoader
│   ├── 08_siniflandirma_egitim_colab.ipynb       # DenseNet-121 V1 Colab eğitim defteri
│   ├── 09_siniflandirma_test.py                  # Sınıflandırma test, TTA ve ensemble değerlendirmesi
│   ├── 10_hibrit_karar_sistemi.py                # İki aşamalı hibrit karar motoru
│   ├── 11_pdf_rapor_olusturucu.py                # ReportLab PDF rapor modülü
│   ├── 12_siniflandirma_gelismis_colab.ipynb     # DenseNet-121 V2 (Focal + Mixup) Colab defteri
│   ├── 13_siniflandirma_efficientnet_colab.ipynb # EfficientNet-B3 V3 Colab eğitim defteri
│   └── fpdf_rapor.py                             # fpdf2 Türkçe A4 PDF rapor modülü (app.py)
├── models/                                       # Eğitilmiş .pth ağırlık dosyaları (Git'te tutulmaz)
├── data/                                         # Ham, işlenmiş ve harici test verileri (görüntüler Git'te tutulmaz)
└── outputs/                                      # Test raporları (.txt) ve görsel çıktılar (.png)
```

---

## Kurulum ve Kullanım

### 1. Ortam Kurulumu

```bash
git clone https://github.com/ilydasnck/Inme-Tespiti.git
cd Inme-Tespiti
python -m venv .venv
```

Sanal ortamı etkinleştirip bağımlılıkları yükleyin:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Model Ağırlıkları

`.pth` model ağırlık dosyaları boyut nedeniyle depoda tutulmaz. İlgili Colab eğitim defterleriyle (`src/04_model_egitim_colab.ipynb`, `src/08_siniflandirma_egitim_colab.ipynb`, `src/12_siniflandirma_gelismis_colab.ipynb`, `src/13_siniflandirma_efficientnet_colab.ipynb`) eğittikten veya kendi ağırlıklarınızı indirdikten sonra `models/` klasörüne yerleştirin:

- `models/inme_unet_modeli.pth` (ResNet34-UNet segmentasyon)
- `models/inme_siniflandirma_modeli.pth` (DenseNet-121 V1)
- `models/inme_siniflandirma_v2_focal.pth` (DenseNet-121 V2 — Focal + Mixup)
- `models/inme_siniflandirma_v3_effnetb3.pth` (EfficientNet-B3 V3)

### 3. Web Arayüzünü Başlatma

```bash
streamlit run app.py
```

### 4. Komut Satırı Modülleri

```bash
# Veri keşfi ve eşleşme kontrolü
python src/01_veri_inceleme.py --debug

# Maske doğrulama ve toplu ön işleme
python src/02_maske_uret_ve_isle.py --mod dogrula
python src/02_maske_uret_ve_isle.py --mod isle

# Segmentasyon Dataset doğrulama
python src/03_dataset.py

# Segmentasyon harici test değerlendirmesi
python src/05_test_ve_degerlendirme.py

# Tekil kesit tahmini ve kontur çizimi
python src/06_tahmin_ve_cizim.py --input "data/test/oturum1/images/10007.png"

# Sınıflandırma testi (tekil veya ensemble + 5x TTA)
python src/09_siniflandirma_test.py --tta
python src/09_siniflandirma_test.py --tta --model "models/inme_siniflandirma_modeli.pth,models/inme_siniflandirma_v2_focal.pth,models/inme_siniflandirma_v3_effnetb3.pth" --tag _V1V2V3_ENSEMBLE

# İki aşamalı hibrit karar sistemi doğrulama paneli
python src/10_hibrit_karar_sistemi.py
```

---

## Klinik Sorumluluk Reddi

Bu yazılım **akademik araştırma ve ön değerlendirme desteği** amacıyla geliştirilmiştir; tıbbi cihaz niteliği taşımaz. Üretilen sınıflandırma olasılıkları, segmentasyon maskeleri ve PDF raporları tek başına tanı veya tedavi kararı olarak kullanılamaz. Nihai klinik değerlendirme ve karar sorumluluğu uzman hekime aittir.

---

## Lisans

Bu proje [Apache License 2.0](LICENSE) kapsamında lisanslanmıştır.

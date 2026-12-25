"""
==============================================================================
FAZ 3 — PyTorch Dataset, Veri Bölme ve Data Augmentation
Dosya   : src/03_dataset.py
Referans: PROJECT_RULES.md §6
==============================================================================

GÜNCELLEME VE MİMARİ KARARI:
  Harici test seti (PNG, MASKS ve ASAMA1_Cevaplar.txt) ayrıca
  mevcut olduğu için, data/processed/ klasöründeki 2.723 görüntünün TAMAMI
  eğitimi ve doğrulamayı güçlendirmek amacıyla kullanılır:
    • Train Seti      : %85 (yaklaşık 2.314 örnek) — Veri artırma (augmentation) uygulanır
    • Validation Seti : %15 (yaklaşık 409 örnek)   — Yalnızca normalizasyon ve tensör dönüşümü
    • Stratify        : Sınıf dağılımı (iskemi, kanama, normal) her iki kümeye eşit oranda paylaştırılır.
    • Test Seti       : Harici test seti değerlendirmede kullanılacaktır.

BU MODÜLÜN SUNDUKLARI:
  1. InmeDataset     — PyTorch Dataset alt sınıfı (Görüntü + Maske tensör eşleşmesi)
  2. veri_bol()      — %85 Train / %15 Validation Stratified bölme fonksiyonu
  3. train_transform() / val_transform() — albumentations tabanlı dönüşüm boru hatları
  4. get_loaders()   — Hazır PyTorch DataLoader ikilisi (train_loader, val_loader)
  5. sanity_check()  — Tensör boyutları, dtipleri, maske etiketleri ve görsel denormalizasyon testi

ÇALIŞTIRMA:
  python src/03_dataset.py              # Sanity check + görsel doğrulama (outputs/faz3_sanity_check.png)
  python src/03_dataset.py --debug      # Yalnızca metin raporu ve tensör doğrulaması
"""

import argparse
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # Sürüm kontrolü internet beklemesini engeller
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")  # Arayüzsüz arka uç ile diske doğrudan kaydetme
import matplotlib.pyplot as plt
import numpy as np

# Derin öğrenme ve veri işleme kütüphaneleri
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ---------------------------------------------------------------------------
# 0. Sabitler ve Dizin Yapısı (PROJECT_RULES.md §2)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_IMAGES  = PROJECT_ROOT / "data" / "processed" / "images"
PROC_MASKS   = PROJECT_ROOT / "data" / "processed" / "masks"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ResNet34 Encoder için ImageNet Normalizasyon Değerleri (PROJECT_RULES.md §5 & §6)
# x_norm = (x - mean) / std formülüyle normalize edilir.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Veri Bölme Oranları (Test seti harici olduğu için %85 Train / %15 Val)
TRAIN_RATIO = 0.85
VAL_RATIO   = 0.15

RANDOM_SEED = 42
NUM_CLASSES = 3   # 0: Arka Plan, 1: İskemi, 2: Kanama
BATCH_SIZE  = 8
NUM_WORKERS = 0   # Windows üzerinde çoklu işlem (multiprocessing) takılmalarını önlemek için 0


# ===========================================================================
# 1. VERİ ARTIRMA (DATA AUGMENTATION) PİPELINE'LARI
# ===========================================================================

def train_transform() -> A.Compose:
    """
    Eğitim (Train) seti için veri artırma boru hattı.

    Matematiksel ve Anatomik Prensip:
      Beyin BT kesitlerinde anatomik simetri (sağ/sol hemisfer) korunduğu için
      HorizontalFlip (yatay çevirme) medikal geçerliliğe sahiptir.
      Ancak VerticalFlip (dikey çevirme) beynin ön/arka (anterior/posterior) oryantasyonunu
      tersine çevireceğinden kullanılmaz.

    A.Compose mekanizması:
      Görüntü ve maske tensörlerine AYNI rastgele dönüşümü eşzamanlı uygular.
      Örneğin görüntü 10 derece döndürülürse, hedef lezyon maskesi de tam 10 derece döndürülür.
    """
    return A.Compose(
        [
            # 1. Geometrik Dönüşümler (Görüntü ve Maskeye eşzamanlı uygulanır)
            # Yatay simetri: Pikseller x ekseni etrafında yansıtılır (x' = W - 1 - x)
            A.HorizontalFlip(p=0.5),

            # Hafif döndürme: ±15 derece aralığında döndürme matrisi uygulanır.
            # Dışarıda kalan pikseller siyah (0) ile doldurulur (border_mode=BORDER_CONSTANT).
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),

            # Hafif ölçekleme: %90 ile %110 aralığında zoom-in / zoom-out (lezyon boyut çeşitliliği)
            A.RandomScale(scale_limit=0.10, p=0.3),

            # Boyut güvencesi: Ölçekleme sonrası matrisi tekrar 256x256 piksele sabitler
            A.Resize(256, 256),

            # 2. Fotometrik / İstatistiksel Normalizasyon (YALNIZCA GÖRÜNTÜYE)
            # Görüntü piksellerini [0, 255] -> [0.0, 1.0] yapar ve ImageNet istatistiğini çıkarır:
            # piksel_yeni = ( (piksel / 255.0) - mean ) / std
            # DİKKAT: albumentations kütüphanesi 'mask' verisine Normalize uygulamaz;
            # sınıf etiketleri (0, 1, 2) kesinlikle bozulmaz.
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),

            # 3. Tensör Dönüşümü:
            # Görüntü matrisi: (H, W, C) uint8 -> (C, H, W) float32 PyTorch tensörü
            # Maske matrisi  : (H, W) uint8 -> (H, W) tensörü
            ToTensorV2(),
        ]
    )


def val_transform() -> A.Compose:
    """
    Doğrulama (Validation) seti için veri hazırlama boru hattı.

    Prensip:
      Modelin gerçek genelleştirme başarısını ölçmek için doğrulama setinde
      hiçbir rastgele geometrik bozulma (flip, rotasyon, ölçekleme) uygulanmaz.
      Sadece 256x256 boyut güvencesi, ImageNet normalizasyonu ve tensör dönüşümü yapılır.
    """
    return A.Compose(
        [
            A.Resize(256, 256),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )


# ===========================================================================
# 2. VERİ BÖLME (STRATIFIED SPLIT: %85 TRAIN / %15 VAL)
# ===========================================================================

def sinif_kategorisi_bul(dosya_adi: str) -> str:
    """
    Dosya adındaki ön ekten sınıf adını izole eder.
      'iskemi_10003.png' -> 'iskemi'
      'kanama_10002.png' -> 'kanama'
      'normal_10000.png' -> 'normal'
    """
    for prefix in ("iskemi", "kanama", "normal"):
        if dosya_adi.startswith(prefix):
            return prefix
    return "diger"


def veri_bol(
    img_dir: Path = PROC_IMAGES,
    mask_dir: Path = PROC_MASKS,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """
    data/processed/images/ altındaki tüm veriyi %85 Train ve %15 Validation olarak böler.

    Stratified Bölmenin Önemi:
      İskemi (~1130), Kanama (~1093) ve Normal (500) sınıflarının her iki veri kümesine
      tam olarak %85 ve %15 oranında dağılmasını sağlar. Böylece doğrulama kümesinde
      bir sınıfın eksik veya fazla temsil edilmesi engellenir.

    Dönüş:
      (train_ciftleri, val_ciftleri) -> Her liste [(img_path, mask_path), ...] elemanlarından oluşur.
    """
    tum_resimler = sorted(img_dir.glob("*.png"))
    if not tum_resimler:
        raise FileNotFoundError(f"İşlenmiş görüntü klasörü boş veya bulunamadı: {img_dir}")

    # Her dosyanın sınıf etiketini belirle
    kategoriler = [sinif_kategorisi_bul(f.name) for f in tum_resimler]

    # sklearn train_test_split ile katmanlı (stratified) bölme
    train_resimler, val_resimler = train_test_split(
        tum_resimler,
        test_size=val_ratio,
        stratify=kategoriler,
        random_state=seed,
        shuffle=True,
    )

    # (Görüntü Yolu, Maske Yolu) çiftlerini oluştur
    train_ciftleri = [(p, mask_dir / p.name) for p in train_resimler]
    val_ciftleri   = [(p, mask_dir / p.name) for p in val_resimler]

    return train_ciftleri, val_ciftleri


# ===========================================================================
# 3. PYTORCH DATASET SINIFI
# ===========================================================================

class InmeDataset(Dataset):
    """
    Beyin BT İnme ve Kanama Segmentasyonu için Özelleştirilmiş PyTorch Dataset Sınıfı.

    PyTorch Standartları:
      • __len__(): Veri kümesindeki toplam çift sayısını döner.
      • __getitem__(idx): İstenen indeksteki görüntüyü ve maskeyi okur,
        pipeline'dan geçirir ve Tensör formatında döndürür.

    Tensör Sözleşmesi:
      • Girdi (X): (3, 256, 256) boyutunda, torch.float32 tipinde, ImageNet normalize tensör.
      • Hedef (Y): (256, 256) boyutunda, torch.long (int64) tipinde tek kanallı sınıf tensörü.
        (Değerler: 0: Arka Plan, 1: İskemi, 2: Kanama).
    """

    def __init__(
        self,
        ciftler: list[tuple[Path, Path]],
        transform: A.Compose | None = None,
    ):
        self.ciftler = ciftler
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ciftler)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_yol, mask_yol = self.ciftler[idx]

        # 1. Görüntüyü Disktan Oku (cv2 BGR okur)
        img = cv2.imread(str(img_yol))
        if img is None:
            raise ValueError(f"Görüntü okunamadı: {img_yol}")

        # OpenCV BGR formatını PyTorch/Matplotlib için RGB formatına çevir
        # Matematiksel işlem: Kanalların sırası [B, G, R] -> [R, G, B] olarak değiştirilir.
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 2. Maskeyi Disktan Oku (Tek kanallı gri tonlamalı olarak)
        # IMREAD_GRAYSCALE: Matris boyutu doğrudan (H, W) olur; kanal boyutu eklenmez.
        mask = cv2.imread(str(mask_yol), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Maske okunamadı: {mask_yol}")

        # 3. Augmentation / Transform Boru Hattını Çalıştır
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img_tensor  = augmented["image"]   # (3, 256, 256) torch.float32
            mask_tensor = augmented["mask"]    # (256, 256) tensör
        else:
            # Dönüşüm belirtilmemişse manuel tensör oluşturma
            img_tensor  = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            mask_tensor = torch.from_numpy(mask)

        # 4. Maske Veri Tipi Ayarlaması (Kritik Derin Öğrenme Kuralı):
        # PyTorch CrossEntropyLoss fonksiyonu hedef sınıf indekslerini torch.long (int64) bekler.
        # uint8 veya float verilirse RuntimeError: "expected scalar type Long but found Byte" hatası alınır.
        mask_tensor = mask_tensor.long()

        return img_tensor, mask_tensor


# ===========================================================================
# 4. DATALOADER FABRİKASI
# ===========================================================================

def get_loaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader]:
    """
    Eğitim ve Doğrulama DataLoader nesnelerini oluşturur.

    Dönüş:
      (train_loader, val_loader)
    """
    train_ciftleri, val_ciftleri = veri_bol()

    train_dataset = InmeDataset(train_ciftleri, transform=train_transform())
    val_dataset   = InmeDataset(val_ciftleri,   transform=val_transform())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # Her epoch başında eğitim verisini karıştır
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,      # Doğrulama verisinde sıralama sabit kalmalıdır
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader


# ===========================================================================
# 5. GÖRSELLEŞTİRME VE SANITY CHECK YARDIMCILARI
# ===========================================================================

def denormalize_gorsel(tensor: torch.Tensor) -> np.ndarray:
    """
    ImageNet ile normalize edilmiş (C, H, W) tensörünü,
    görselleştirilebilir (H, W, C) uint8 RGB numpy matrisine geri döndürür.

    Ters Matematiksel Formül:
      x_orijinal = (x_normalize * std + mean) * 255.0
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    t = tensor.detach().cpu().clone()
    t = t * std + mean          # Standart sapma ile çarpıp ortalamayı ekle
    t = t.clamp(0.0, 1.0)       # Sayısal taşmaları [0.0, 1.0] aralığına kırp
    t = (t * 255.0).byte()      # [0, 255] uint8 formatına çek
    arr = t.permute(1, 2, 0).numpy()  # (3, 256, 256) -> (256, 256, 3)
    return arr


def sanity_check(limit: int = 5, save_fig: bool = True) -> None:
    """
    Veri kümesini %85/%15 böler, tensör boyutlarını ve sınıf dağılımlarını doğrular,
    ve 5 örnek görüntüyü görselleştirerek diske kaydeder.
    """
    print("\n" + "=" * 65)
    print("FAZ 3 SANITY CHECK — %85 TRAIN / %15 VALIDATION DOĞRULAMASI")
    print("=" * 65)

    train_ciftler, val_ciftler = veri_bol()
    toplam = len(train_ciftler) + len(val_ciftler)

    print(f"\n  📊 Toplam İşlenmiş Çift Sayısı: {toplam}")
    print(f"     Train Kümesi (%85)      : {len(train_ciftler)} örnek ({100*len(train_ciftler)/toplam:.2f}%)")
    print(f"     Validation Kümesi (%15) : {len(val_ciftler)} örnek ({100*len(val_ciftler)/toplam:.2f}%)")

    # Sınıf bazında dağılım analizi
    print("\n  📈 Sınıf Bazında Katmanlı (Stratified) Dağılım:")
    for ad, liste in [("Train", train_ciftler), ("Validation", val_ciftler)]:
        sayac = {"iskemi": 0, "kanama": 0, "normal": 0}
        for img_p, _ in liste:
            k = sinif_kategorisi_bul(img_p.name)
            sayac[k] = sayac.get(k, 0) + 1
        oranlar = [f"{k}: {v} (%{100*v/len(liste):.1f})" for k, v in sayac.items()]
        print(f"     • {ad:<10} -> " + " | ".join(oranlar))

    # Dataset ve Tensör Testi
    train_ds = InmeDataset(train_ciftler[:limit], transform=train_transform())
    print(f"\n  🔬 İlk {limit} Eğitim Örneğinin Tensör İncelemesi:")

    tum_etiketler = set()
    for i in range(len(train_ds)):
        x, y = train_ds[i]
        benzersiz = set(y.unique().tolist())
        tum_etiketler.update(benzersiz)

        # Doğrulama iddiaları (Assertions)
        assert x.shape == (3, 256, 256), f"Görüntü boyutu hatalı: {x.shape}"
        assert y.shape == (256, 256), f"Maske boyutu hatalı: {y.shape}"
        assert x.dtype == torch.float32, f"Görüntü tipi hatalı: {x.dtype}"
        assert y.dtype == torch.int64, f"Maske tipi hatalı (long olmalı): {y.dtype}"

        lezyon_orani = float((y > 0).float().mean() * 100.0)
        print(f"     Örnek {i+1}: X={tuple(x.shape)} {x.dtype} [{x.min():.2f}, {x.max():.2f}] | "
              f"Y={tuple(y.shape)} {y.dtype} etiketler={benzersiz} | lezyon_pikselleri=%{lezyon_orani:.2f}")

    assert tum_etiketler.issubset({0, 1, 2}), f"Bilinmeyen maske etiketi tespit edildi: {tum_etiketler}"
    print(f"  ✅ Tüm maske etiketleri geçerli küme içinde: {tum_etiketler} ⊆ {{0, 1, 2}}")

    # DataLoader Testi
    train_loader, val_loader = get_loaders(batch_size=BATCH_SIZE)
    batch_x, batch_y = next(iter(train_loader))
    print(f"\n  📦 DataLoader Batch Testi (Batch Size = {BATCH_SIZE}):")
    print(f"     • Batch X (Görüntü): {tuple(batch_x.shape)} | {batch_x.dtype}")
    print(f"     • Batch Y (Maske)  : {tuple(batch_y.shape)} | {batch_y.dtype}")
    print(f"     • Toplam Train Batch Sayısı: {len(train_loader)}")
    print(f"     • Toplam Val Batch Sayısı  : {len(val_loader)}")

    # Görsel Doğrulama Dosyası Üretimi
    if save_fig:
        fig, eksenler = plt.subplots(limit, 3, figsize=(12, 3.5 * limit))
        if limit == 1:
            eksenler = [eksenler]

        fig.suptitle(
            "FAZ 3: PyTorch Dataset & Augmentation Doğrulaması\n(Denormalize BT | Orijinal Ham BT | Augment Edilmiş Maske)",
            fontsize=12, fontweight="bold", y=0.995
        )

        for i in range(limit):
            x_tensor, y_tensor = train_ds[i]
            img_yol, _ = train_ds.ciftler[i]

            # Denormalize görüntü (RGB)
            denorm_img = denormalize_gorsel(x_tensor)

            # Ham orijinal görüntü
            ham_img = cv2.imread(str(img_yol))
            ham_img = cv2.cvtColor(ham_img, cv2.COLOR_BGR2RGB)

            # Maske görselleştirmesi (0: Siyah, 1: Gri, 2: Beyaz)
            mask_gorsel = (y_tensor.numpy() * 127).astype(np.uint8)

            eksenler[i][0].imshow(denorm_img)
            eksenler[i][0].set_title(f"Augmented & Denorm\n{img_yol.name}", fontsize=8)
            eksenler[i][0].axis("off")

            eksenler[i][1].imshow(ham_img)
            eksenler[i][1].set_title(f"Ham Orijinal\n{img_yol.name}", fontsize=8)
            eksenler[i][1].axis("off")

            eksenler[i][2].imshow(mask_gorsel, cmap="gray", vmin=0, vmax=255)
            eksenler[i][2].set_title("Hedef Maske Tensörü\n(0:Arka Plan, 1:İskemi, 2:Kanama)", fontsize=8)
            eksenler[i][2].axis("off")

        plt.tight_layout()
        cikis_yolu = OUTPUT_DIR / "faz3_sanity_check.png"
        plt.savefig(str(cikis_yolu), dpi=100, bbox_inches="tight")
        print(f"\n  💾 Doğrulama görseli kaydedildi: {cikis_yolu}")

    print("\n" + "=" * 65)
    print("🟢 FAZ 3 BAŞARIYLA TAMAMLANDI")
    print("   Tüm veri seti %85 Train ve %15 Validation olarak hazırlandı.")
    print("=" * 65)


# ===========================================================================
# ANA ÇALIŞTIRMA BLOĞU
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Faz 3 — Dataset ve Veri Bölme")
    parser.add_argument("--debug", action="store_true", help="Görsel çizmeden sadece metin kontrolü yap")
    parser.add_argument("--limit", type=int, default=5, help="Test edilecek örnek sayısı (varsayılan: 5)")
    args = parser.parse_args()

    print("\n🧠 Beyin BT İnme Tespiti — FAZ 3: PyTorch Dataset & DataLoader")
    sanity_check(limit=args.limit, save_fig=not args.debug)


if __name__ == "__main__":
    main()

"""
==============================================================================
İKİ AŞAMALI HİBRİT MİMARİ — AŞAMA 1: SINIFLANDIRMA VERİ SETİ
Dosya   : src/07_siniflandirma_dataset.py
Referans: PROJECT_RULES.md (İki Aşamalı Hibrit Mimari)
==============================================================================

Bu modül, beyin BT görüntülerinde inme türünü (Normal, İskemi, Kanama)
yüksek doğruluk ve F1 skoruyla sınıflandırmak üzere PyTorch Dataset ve
DataLoader boru hatlarını oluşturur:
  • Sınıf 0: Normal / İnme Yok (data/raw/inme_yok/ klasöründen dengeli 1.200 örnek)
  • Sınıf 1: İskemik İnme       (data/raw/iskemi/images/ — 1.130 örnek)
  • Sınıf 2: Hemorajik İnme    (data/raw/kanama/images/ — 1.093 örnek)
  • Toplam : ~3.423 Dengeli Vaka

Ön İşleme ve Veri Artırma:
  1. GaussianBlur(3,3) + CLAHE kontrast iyileştirme (Segmentasyonla birebir uyumlu)
  2. 224x224 Standart Pre-trained CNN Boyutu
  3. ImageNet Normalizasyonu: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
  4. Katmanlı (%85 Train / %15 Validation) Stratified Bölme

ÇALIŞTIRMA:
  python src/07_siniflandirma_dataset.py
"""

import argparse
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ---------------------------------------------------------------------------
# 0. Sabitler ve Dizinler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR      = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ISKEMI_DIR = RAW_DIR / "iskemi" / "images"
KANAMA_DIR = RAW_DIR / "kanama" / "images"
NORMAL_DIR = RAW_DIR / "inme_yok"

# ImageNet İstatistikleri (Pretrained CNN Omurgaları İçin)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TARGET_SIZE = (224, 224)  # DenseNet / ResNet için standart girdi boyutu
RANDOM_SEED = 42
NORMAL_ORNEK_SAYISI = 1200  # Sınıf dengesi için 4.427 vaka arasından seçilir


# ===========================================================================
# 1. GÖRÜNTÜ ÖN İŞLEME: GAUSSIAN BLUR + CLAHE
# ===========================================================================

def clahe_on_isleme(img_bgr: np.ndarray) -> np.ndarray:
    """
    Kullanıcının özel isteği doğrultusunda, segmentasyondaki ile birebir aynı
    kontrast ve gürültü iyileştirme pipeline'ı uygulanır:
      1. cv2.GaussianBlur((3, 3), 0): Yüksek frekanslı sensör gürültüsünü giderir.
      2. LAB renk uzayında L (Luminance) kanalına CLAHE uygular:
         clipLimit=2.0, tileGridSize=(8, 8)
      3. Yumuşak beyin dokusu sınırlarını ve kanama/ödem kontrastını netleştirir.
    """
    blur = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    enhanced_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return enhanced_bgr


# ===========================================================================
# 2. ALBUMENTATIONS DÖNÜŞÜM BORU HATLARI (TRAIN & VAL)
# ===========================================================================

def train_transform() -> A.Compose:
    """
    Sınıflandırma Eğitimi İçin Veri Artırma Boru Hattı:
      • HorizontalFlip (Yatay ayna simetrisi)
      • Rotate (±15 derece hafif anatomik rotasyon)
      • RandomBrightnessContrast (Hafif ışık/kontrast dalgalanmaları simülasyonu)
      • Resize (224x224)
      • ImageNet Normalizasyonu
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.Resize(TARGET_SIZE[0], TARGET_SIZE[1]),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )


def val_transform() -> A.Compose:
    """Doğrulama boru hattı (Yalnızca 224x224 boyutlandırma ve ImageNet normalizasyonu)."""
    return A.Compose(
        [
            A.Resize(TARGET_SIZE[0], TARGET_SIZE[1]),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )


# ===========================================================================
# 3. VERİ KÜMESİNİ TOPLAMA VE KATMANLI BÖLME (%85 TRAIN / %15 VAL)
# ===========================================================================

def dengeli_veri_listesi_olustur() -> list[tuple[Path, int]]:
    """
    Ham veri klasörlerinden dengeli bir sınıflandırma veri havuzu toplar:
      • İskemi  (Sınıf 1): ~1.130 görüntü
      • Kanama  (Sınıf 2): ~1.093 görüntü
      • Normal  (Sınıf 0): 1.200 görüntü (seed=42 ile rastgele seçilmiş)
    Dönüş: [(dosya_yolu, sinif_id), ...]
    """
    iskemi_dosyalar = sorted(ISKEMI_DIR.glob("*.png"))
    kanama_dosyalar = sorted(KANAMA_DIR.glob("*.png"))
    tum_normal      = sorted(NORMAL_DIR.glob("*.png"))

    # Sınıf dengesi için normal vakalardan sabit tohumla 1.200 vaka seç
    rng = random.Random(RANDOM_SEED)
    secilen_normal = sorted(rng.sample(tum_normal, min(NORMAL_ORNEK_SAYISI, len(tum_normal))))

    veri_listesi = []
    for f in secilen_normal:
        veri_listesi.append((f, 0))  # Sınıf 0: Normal
    for f in iskemi_dosyalar:
        veri_listesi.append((f, 1))  # Sınıf 1: İskemi
    for f in kanama_dosyalar:
        veri_listesi.append((f, 2))  # Sınıf 2: Kanama

    return veri_listesi


def siniflandirma_verisini_bol(
    val_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """
    Veri kümesini katmanlı (stratified) olarak %85 Train ve %15 Validation olarak böler.
    Her iki kümede Normal, İskemi ve Kanama oranları eşit kalır.
    """
    tum_veri = dengeli_veri_listesi_olustur()
    etiketler = [item[1] for item in tum_veri]

    train_veri, val_veri = train_test_split(
        tum_veri,
        test_size=val_ratio,
        stratify=etiketler,
        random_state=seed,
        shuffle=True,
    )

    return train_veri, val_veri


# ===========================================================================
# 4. PYTORCH DATASET SINIFI
# ===========================================================================

class InmeSiniflandirmaDataset(Dataset):
    """
    Beyin BT Çok Sınıflı Sınıflandırma Dataset Sınıfı.
    Girdi: (3, 224, 224) float32 ImageNet normalize tensör
    Hedef: torch.long skaler değer ({0: Normal, 1: İskemi, 2: Kanama})
    """
    def __init__(self, veri_listesi: list[tuple[Path, int]], transform: A.Compose | None = None):
        self.veri_listesi = veri_listesi
        self.transform    = transform

    def __len__(self) -> int:
        return len(self.veri_listesi)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.veri_listesi[idx]

        # 1. Görüntüyü Disktan Oku
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise ValueError(f"Görüntü okunamadı: {img_path}")

        # 2. GaussianBlur + CLAHE Ön İşleme
        enhanced_bgr = clahe_on_isleme(img_bgr)

        # 3. BGR -> RGB
        img_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

        # 4. Albumentations Veri Artırma ve Normalizasyon
        if self.transform is not None:
            augmented = self.transform(image=img_rgb)
            img_tensor = augmented["image"]
        else:
            img_resized = cv2.resize(img_rgb, TARGET_SIZE)
            img_norm = (img_resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()

        # Etiket tipi CrossEntropyLoss için torch.long (int64) olmalıdır
        label_tensor = torch.tensor(label, dtype=torch.long)
        return img_tensor, label_tensor


# ===========================================================================
# 5. DATALOADER FABRİKASI
# ===========================================================================

def get_siniflandirma_loaders(
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Train ve Val DataLoader nesnelerini oluşturur."""
    train_veri, val_veri = siniflandirma_verisini_bol()

    train_ds = InmeSiniflandirmaDataset(train_veri, transform=train_transform())
    val_ds   = InmeSiniflandirmaDataset(val_veri,   transform=val_transform())

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader


# ===========================================================================
# 6. SANITY CHECK VE GÖRSEL DOĞRULAMA
# ===========================================================================

def sanity_check(limit: int = 6, save_fig: bool = True) -> None:
    """
    Veri kümesini %85/%15 böler, tensör boyutlarını ve sınıf dağılımlarını doğrular,
    görsel örnekleri outputs/faz_siniflandirma_sanity_check.png olarak kaydeder.
    """
    print("\n" + "=" * 65)
    print("SANITY CHECK — İKİ AŞAMALI MİMARİ: SINIFLANDIRMA VERİ SETİ")
    print("=" * 65)

    train_veri, val_veri = siniflandirma_verisini_bol()
    toplam = len(train_veri) + len(val_veri)

    print(f"\n📊 Toplam Dengeli Görüntü Sayısı: {toplam}")
    print(f"   • Train Kümesi (%85)      : {len(train_veri)} örnek ({100*len(train_veri)/toplam:.2f}%)")
    print(f"   • Validation Kümesi (%15) : {len(val_veri)} örnek ({100*len(val_veri)/toplam:.2f}%)")

    sinif_isimleri = {0: "Normal", 1: "İskemi", 2: "Kanama"}

    for ad, liste in [("Train", train_veri), ("Validation", val_veri)]:
        sayac = {0: 0, 1: 0, 2: 0}
        for _, etiket in liste:
            sayac[etiket] += 1
        oran_str = " | ".join([f"{sinif_isimleri[k]}: {v} (%{100*v/len(liste):.1f})" for k, v in sayac.items()])
        print(f"   • {ad:<10} Dağılımı -> {oran_str}")

    # Dataset & DataLoader Testi
    train_loader, val_loader = get_siniflandirma_loaders(batch_size=16)
    batch_x, batch_y = next(iter(train_loader))

    print(f"\n📦 DataLoader Batch Testi (Batch Size = 16):")
    print(f"   • Batch X (Görüntü): {tuple(batch_x.shape)} | Tip: {batch_x.dtype}")
    print(f"   • Batch Y (Etiket) : {tuple(batch_y.shape)} | Tip: {batch_y.dtype}")
    print(f"   • Batch Değerleri  : {batch_y.tolist()}")
    print(f"   • Toplam Train Batch: {len(train_loader)} | Val Batch: {len(val_loader)}")

    assert batch_x.shape[1:] == (3, 224, 224), f"Boyut hatalı: {batch_x.shape}"
    assert batch_y.dtype == torch.int64, f"Etiket tipi hatalı: {batch_y.dtype}"
    print("✅ Tensör boyut ve tip kontrolleri BAŞARILI.")

    # Görsel Doğrulama (Denormalize Edilmiş)
    if save_fig:
        train_ds = train_loader.dataset
        fig, eksenler = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle("SINIFLANDIRMA VERİ SETİ ÖRNEKLERİ (GaussianBlur + CLAHE + Augmentation)", fontsize=13, fontweight="bold")

        mean_t = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std_t  = torch.tensor(IMAGENET_STD).view(3, 1, 1)

        # Her sınıftan 2 örnek seç
        ornekler = []
        for s_id in [0, 1, 2]:
            bulunanlar = [i for i in range(len(train_ds)) if train_ds.veri_listesi[i][1] == s_id][:2]
            ornekler.extend(bulunanlar)

        for idx, ds_idx in enumerate(ornekler[:6]):
            x_tensor, y_tensor = train_ds[ds_idx]
            dosya_yolu, etiket = train_ds.veri_listesi[ds_idx]

            denorm = (x_tensor * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()

            r, c = idx // 3, idx % 3
            eksenler[r][c].imshow(denorm)
            eksenler[r][c].set_title(f"Sınıf: {sinif_isimleri[etiket]}\n{dosya_yolu.name}", fontsize=9, fontweight="bold")
            eksenler[r][c].axis("off")

        plt.tight_layout()
        cikti_yol = OUTPUT_DIR / "faz_siniflandirma_sanity_check.png"
        plt.savefig(str(cikti_yol), dpi=110, bbox_inches="tight")
        print(f"\n💾 Sınıflandırma sanity check görseli kaydedildi: {cikti_yol}")

    print("\n🟢 ADIM 1 BAŞARIYLA TAMAMLANDI: Sınıflandırma veri kümesi ve ön işleme boru hattı hazır!")


if __name__ == "__main__":
    sanity_check()

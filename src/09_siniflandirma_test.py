"""
==============================================================================
İKİ AŞAMALI HİBRİT MİMARİ — AŞAMA 1: SINIFLANDIRMA TEST DEĞERLENDİRMESİ
Dosya   : src/09_siniflandirma_test.py
Referans: PROJECT_RULES.md (Test Değerlendirme Protokolü)
==============================================================================

Bu modül, Google Colab'de eğitilen DenseNet-121 sınıflandırma modelini
(models/inme_siniflandirma_modeli.pth) yerel CPU ortamında yükler ve harici
300 test vakası üzerinde (Test Grubu 1: 200, Test Grubu 2: 100) kapsamlı olarak test eder.

TEST-TIME AUGMENTATION (TTA) DESTEĞİ:
  Modeli yeniden eğitmeden, test zamanında her görüntünün birden fazla
  augmentasyonlu versiyonunu modele besleyip softmax olasılıklarının
  ortalamasını alarak tahmin kararlılığını artırır.
  TTA Stratejileri:
    1. Orijinal görüntü
    2. Yatay ayna (Horizontal Flip)
    3. +10° rotasyon
    4. -10° rotasyon
    5. Hafif kontrast artırımı (brightness +15%)

ÇIKTILAR:
  --tta ile çalıştırıldığında:
    • outputs/faz_siniflandirma_test_karnesi_TTA.txt
    • outputs/faz_siniflandirma_resmi_test_sonuclari_TTA.png
  TTA'sız (eski davranış):
    • outputs/faz_siniflandirma_test_karnesi.txt
    • outputs/faz_siniflandirma_resmi_test_sonuclari.png

ÇALIŞTIRMA:
  python src/09_siniflandirma_test.py          # TTA'sız (orijinal)
  python src/09_siniflandirma_test.py --tta     # TTA ile (iyileştirilmiş)
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import argparse
from pathlib import Path
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------------------------
# 0. Sabitler ve Dizinler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "inme_siniflandirma_modeli.pth"
TEST_ROOT    = PROJECT_ROOT / "data" / "test"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OTURUM1_DIR  = TEST_ROOT / "oturum1"
OTURUM2_DIR  = TEST_ROOT / "oturum2"

TARGET_SIZE   = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES   = ["Normal (İnme Yok)", "İskemik İnme", "Hemorajik İnme (Kanama)"]
SHORT_NAMES   = ["Normal", "İskemi", "Kanama"]


# ===========================================================================
# 1. MODEL YÜKLEME (CPU)
# ===========================================================================

def modeli_yukle(model_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """
    Eğitilmiş sınıflandırıcı ağırlıklarını yükler.
    DenseNet-121 (V1/V2, 224x224) ve EfficientNet-B3 (V3, 300x300) mimarilerini otomatik tanır.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"❌ Model dosyası bulunamadı: {model_path}\n"
            f"Lütfen Google Drive'ınızdan indirip 'models/' klasörüne kaydedin."
        )

    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    arch = checkpoint.get("architecture", "densenet121") if isinstance(checkpoint, dict) else "densenet121"

    if "efficientnet_b3" in str(arch) or "effnetb3" in model_path.name.lower():
        model = models.efficientnet_b3(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, 3)
        )
        input_size = int(checkpoint.get("input_size", 300)) if isinstance(checkpoint, dict) else 300
    else:
        dropout_p = 0.4 if "v2" in str(arch) or "v2" in model_path.name.lower() else 0.3
        model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 3)
        )
        input_size = 224

    model._input_size = (input_size, input_size)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        info = {
            "epoch": checkpoint.get("epoch", "N/A"),
            "val_macro_f1": checkpoint.get("val_macro_f1", 0.0),
            "val_accuracy": checkpoint.get("val_accuracy", 0.0),
            "val_iskemi_sens": checkpoint.get("val_iskemi_sens", 0.0),
            "val_kanama_sens": checkpoint.get("val_kanama_sens", 0.0),
            "architecture": arch,
            "input_size": input_size,
        }
    else:
        model.load_state_dict(checkpoint)
        info = {"epoch": "N/A", "val_macro_f1": 0.0, "architecture": arch, "input_size": input_size}

    model.to(device)
    model.eval()
    return model, info


# ===========================================================================
# 2. GÖRÜNTÜ ÖN İŞLEME VE REFERANS MASKE ÇÖZÜMLEME
# ===========================================================================

def clahe_on_isleme(img_bgr: np.ndarray) -> np.ndarray:
    """Eğitimdeki gibi GaussianBlur + CLAHE kontrast iyileştirmesi uygular."""
    blur = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    enhanced_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return enhanced_bgr


def goruntu_hazirla(img_bgr: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> tuple[torch.Tensor, np.ndarray]:
    """
    BT görüntüsünü model girdisi için (1, 3, H, W) tensörüne çevirir.
    """
    enhanced_bgr = clahe_on_isleme(img_bgr)
    img_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)

    norm_rgb = (img_res.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor, img_res


def numpy_to_tensor(img_rgb: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> torch.Tensor:
    """RGB uint8 numpy (H, W, 3) görüntüyü ImageNet normalize (1, 3, H, W) tensöre çevirir."""
    img_res = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
    norm_rgb = (img_res.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


# ===========================================================================
# 2b. TEST-TIME AUGMENTATION (TTA) MODÜLÜ
# ===========================================================================

def tta_augmentasyonlari_uygula(img_bgr: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> list[torch.Tensor]:
    """
    Tek bir BT görüntüsünden 5 farklı augmentasyonlu versiyon üretir.
    """
    enhanced_bgr = clahe_on_isleme(img_bgr)
    img_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

    h, w = img_rgb.shape[:2]
    center = (w // 2, h // 2)

    tensorler = []

    # 1. Orijinal
    tensorler.append(numpy_to_tensor(img_rgb, target_size))

    # 2. Yatay Ayna (Horizontal Flip)
    flipped = cv2.flip(img_rgb, 1)
    tensorler.append(numpy_to_tensor(flipped, target_size))

    # 3. Saat Yönünde +10° Rotasyon
    M_pos = cv2.getRotationMatrix2D(center, -10, 1.0)
    rotated_pos = cv2.warpAffine(img_rgb, M_pos, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    tensorler.append(numpy_to_tensor(rotated_pos, target_size))

    # 4. Saat Yönünün Tersine -10° Rotasyon
    M_neg = cv2.getRotationMatrix2D(center, 10, 1.0)
    rotated_neg = cv2.warpAffine(img_rgb, M_neg, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    tensorler.append(numpy_to_tensor(rotated_neg, target_size))

    # 5. Kontrast Artırımı (Brightness +15%)
    bright = cv2.convertScaleAbs(img_rgb, alpha=1.15, beta=10)
    tensorler.append(numpy_to_tensor(bright, target_size))

    return tensorler


def tta_tahmin(model_or_models, img_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    """
    TTA ile softmax olasılıklarının ortalamasını alarak nihai tahmin üretir.
    Farklı giriş çözünürlüğüne sahip modelleri (224x224 DenseNet + 300x300 EffNet)
    tek bir heterojen Ensemble içinde destekler!
    """
    modeller = model_or_models if isinstance(model_or_models, list) else [model_or_models]
    onbellek = {}
    tum_olasiliklar = []

    with torch.no_grad():
        for m in modeller:
            tsize = getattr(m, "_input_size", TARGET_SIZE)
            if tsize not in onbellek:
                onbellek[tsize] = tta_augmentasyonlari_uygula(img_bgr, tsize)
            for tensor in onbellek[tsize]:
                tensor = tensor.to(device)
                logits = m(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                tum_olasiliklar.append(probs)

    # Olasılık Ortalaması (Soft Voting)
    ortalama_probs = np.mean(tum_olasiliklar, axis=0)
    return ortalama_probs


def referans_maskeden_etiket_belirle(mask_bgr: np.ndarray) -> int:
    """
    Referans maskedeki renkleri analiz ederek vakanın gerçek sınıfını döner:
      • Mavi baskın pikseller varsa -> 1: İskemi
      • Yeşil baskın pikseller varsa -> 2: Kanama
      • Piksel yoksa (siyahsa) -> 0: Normal
    """
    b, g, r = cv2.split(mask_bgr)
    iskemi_sayisi = np.sum((b > 100) & (b.astype(int) - g.astype(int) > 20) & (b.astype(int) - r.astype(int) > 20))
    kanama_sayisi = np.sum((g > 100) & (g.astype(int) - b.astype(int) > 20) & (g.astype(int) - r.astype(int) > 20))

    if kanama_sayisi >= 10 and kanama_sayisi >= iskemi_sayisi:
        return 2
    elif iskemi_sayisi >= 10:
        return 1
    else:
        return 0


# ===========================================================================
# 3. TEST DEĞERLENDİRME DÖNGÜSÜ
# ===========================================================================

def oturum_degerlendir(
    model: nn.Module,
    oturum_adi: str,
    oturum_dir: Path,
    device: torch.device,
    tta_aktif: bool = False
) -> list[dict]:
    """
    Tek bir test oturumundaki (Test Grubu 1 veya 2) tüm vakaları sınıflandırır.
    tta_aktif=True olduğunda her vaka için 5 augmentasyonlu TTA kullanılır.
    """
    images_dir = oturum_dir / "images"
    masks_dir  = oturum_dir / "masks"

    img_files = sorted(images_dir.glob("*.png"))
    sonuclar = []

    mod_str = "TTA (5x augmentasyon)" if tta_aktif else "Standart"
    print(f"\n[{oturum_adi}] {len(img_files)} vaka değerlendiriliyor... (Mod: {mod_str})")
    baslangic = time.time()

    for idx, img_path in enumerate(img_files, 1):
        case_id = img_path.stem
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # Gerçek etiketi maskeden belirle
        mask_path = masks_dir / f"{case_id}.png"
        if mask_path.exists():
            mask_bgr = cv2.imread(str(mask_path))
            true_label = referans_maskeden_etiket_belirle(mask_bgr)
        else:
            true_label = 0

        # Model tahmini (TTA veya Standart, Tekil veya Ensemble)
        if tta_aktif:
            probs = tta_tahmin(model, img_bgr, device)
            pred_label = int(np.argmax(probs))
            _, vis_rgb = goruntu_hazirla(img_bgr)
        else:
            modeller = model if isinstance(model, list) else [model]
            _, vis_rgb = goruntu_hazirla(img_bgr, TARGET_SIZE)
            onbellek = {}
            probs_list = []
            with torch.no_grad():
                for m in modeller:
                    tsize = getattr(m, "_input_size", TARGET_SIZE)
                    if tsize not in onbellek:
                        t, _ = goruntu_hazirla(img_bgr, tsize)
                        onbellek[tsize] = t.to(device)
                    logits = m(onbellek[tsize])
                    probs_list.append(F.softmax(logits, dim=1).squeeze(0).cpu().numpy())
            probs = np.mean(probs_list, axis=0)
            pred_label = int(np.argmax(probs))

        sonuclar.append({
            "case_id": case_id,
            "oturum": oturum_adi,
            "true_label": true_label,
            "pred_label": pred_label,
            "probs": probs,
            "vis_rgb": vis_rgb,
            "is_correct": (true_label == pred_label),
        })

    sure = time.time() - baslangic
    vaka_basi_ms = (sure / len(img_files)) * 1000 if img_files else 0
    print(f"[{oturum_adi}] Tamamlandı: {len(sonuclar)} vaka | Süre: {sure:.2f}s ({vaka_basi_ms:.1f} ms/kesit)")
    return sonuclar


# ===========================================================================
# 4. RAPORLAMA VE METRİK TABLOSU
# ===========================================================================

def metrikleri_yazdir_ve_kaydet(
    sonuclar: list[dict],
    rapor_yolu: Path,
    model_bilgi: dict,
    tta_aktif: bool = False
) -> tuple[dict, np.ndarray]:
    """
    Detaylı sınıflandırma karnesini terminale basar ve metin dosyası olarak kaydeder.
    """
    y_true = np.array([r["true_label"] for r in sonuclar])
    y_pred = np.array([r["pred_label"] for r in sonuclar])

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    macro_f1 = np.mean(f1)
    weighted_f1 = np.average(f1, weights=support) if np.sum(support) > 0 else 0

    # İkili (Binary) Değerlendirme
    bin_true = (y_true > 0).astype(int)
    bin_pred = (y_pred > 0).astype(int)
    bin_acc  = accuracy_score(bin_true, bin_pred)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        bin_true, bin_pred, average="binary", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    tta_etiketi = " + TTA (5x Augmentasyon Ortalaması)" if tta_aktif else ""

    satirlar = []
    satirlar.append("=" * 78)
    satirlar.append("BEYIN BT INME TESPITI — SINIFLANDIRMA TEST RAPORU")
    satirlar.append("=" * 78)
    satirlar.append(f"Model Mimarisi   : DenseNet-121 (Asama 1 Siniflandirici){tta_etiketi}")
    satirlar.append(f"En Iyi Val Skoru : Macro F1: %{model_bilgi.get('val_macro_f1', 0)*100:.2f} | Acc: %{model_bilgi.get('val_accuracy', 0)*100:.2f}")
    satirlar.append(f"Test Edilen Vaka : Toplam {len(sonuclar)} Kesit (Test Grubu 1: 200, Test Grubu 2: 100)")
    if tta_aktif:
        satirlar.append(f"TTA Stratejisi   : Orijinal + Yatay Ayna + +-10 Rotasyon + Kontrast (5x Soft Voting)")
    satirlar.append("-" * 78)
    satirlar.append(f"{'SINIF':<26} | {'ORNEK':<6} | {'PRECISION':<10} | {'RECALL (SENS)':<14} | {'F1-SKOR':<10}")
    satirlar.append("-" * 78)

    for i in range(3):
        satirlar.append(
            f"{CLASS_NAMES[i]:<26} | {support[i]:<6} | %{prec[i]*100:<9.2f} | %{rec[i]*100:<13.2f} | %{f1[i]*100:<9.2f}"
        )

    satirlar.append("-" * 78)
    satirlar.append(f"{'GENEL MACRO ORTALAMA':<26} | {len(y_true):<6} | %{np.mean(prec)*100:<9.2f} | %{np.mean(rec)*100:<13.2f} | %{macro_f1*100:<9.2f}")
    satirlar.append(f"{'GENEL 3-SINIF DOGRULUK':<26} | {len(y_true):<6} | %{acc*100:<9.2f} (3 Sinifli Accuracy)")
    satirlar.append("=" * 78)
    satirlar.append("IKILI (BINARY) INME TESPIT PERFORMANSI (Normal vs Inme Var)")
    satirlar.append("-" * 78)
    satirlar.append(f"  * Ikili Dogruluk (Binary Accuracy)    : %{bin_acc*100:.2f}")
    satirlar.append(f"  * Inme Duyarliligi (Sensitivity/Recall): %{bin_r*100:.2f}")
    satirlar.append(f"  * Inme Kesinligi (Precision)          : %{bin_p*100:.2f}")
    satirlar.append(f"  * Ikili F1-Skoru                      : %{bin_f1*100:.2f}")
    if tta_aktif:
        satirlar.append("-" * 78)
        satirlar.append(f"  * TTA Etkisi: Bu sonuclar 5x Test-Time Augmentation ile elde edilmistir.")
    satirlar.append("=" * 78)

    metin = "\n".join(satirlar)
    print("\n" + metin)

    with open(rapor_yolu, "w", encoding="utf-8") as f:
        f.write(metin)
    print(f"\n💾 Test karnesi kaydedildi: {rapor_yolu}")

    ozet = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "bin_acc": bin_acc,
        "bin_f1": bin_f1,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "support": support,
        "cm": cm
    }
    return ozet, cm


# ===========================================================================
# 5. GÖRSELLEŞTİRME: KARMAŞIKLIK MATRİSİ VE TEST ÖRNEKLERİ
# ===========================================================================

def sonuclari_gorsellestir(
    sonuclar: list[dict],
    ozet: dict,
    cm: np.ndarray,
    cikis_yolu: Path
):
    """
    Karmaşıklık matrisini ve temsili doğru/yanlış test tahminlerini görselleştirir.
    """
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0])

    # 1. Karmaşıklık Matrisi (Confusion Matrix)
    ax_cm = fig.add_subplot(gs[0, 0])
    cax = ax_cm.matshow(cm, cmap=plt.cm.Blues, alpha=0.85)
    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            color = "white" if val > np.max(cm)/2 else "black"
            ax_cm.text(j, i, f"{val}", va="center", ha="center", fontsize=14, weight="bold", color=color)

    ax_cm.set_xticks([0, 1, 2])
    ax_cm.set_yticks([0, 1, 2])
    ax_cm.set_xticklabels(SHORT_NAMES, fontsize=10, fontweight="bold")
    ax_cm.set_yticklabels(SHORT_NAMES, fontsize=10, fontweight="bold")
    ax_cm.set_title("Test Seti Karmaşıklık Matrisi\n(300 Vaka)", fontsize=12, fontweight="bold", pad=15)
    ax_cm.set_xlabel("Model Tahmini", fontsize=10, fontweight="bold")
    ax_cm.set_ylabel("Gerçek Sınıf", fontsize=10, fontweight="bold")

    # 2. Sınıf Bazında Metrik Barları
    ax_bar = fig.add_subplot(gs[0, 1:])
    x = np.arange(3)
    width = 0.25

    ax_bar.bar(x - width, ozet["prec"] * 100, width, label="Precision", color="#0284c7")
    ax_bar.bar(x, ozet["rec"] * 100, width, label="Recall / Duyarlılık", color="#16a34a")
    ax_bar.bar(x + width, ozet["f1"] * 100, width, label="F1-Skor", color="#9333ea")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"{name}\n(N={ozet['support'][i]})" for i, name in enumerate(SHORT_NAMES)],
                           fontsize=10, fontweight="bold")
    ax_bar.set_ylim(0, 115)
    ax_bar.set_ylabel("Başarı Oranı (%)", fontsize=10, fontweight="bold")
    ax_bar.set_title("Sınıf Bazında Başarı Dağılımı (Precision, Recall, F1)", fontsize=12, fontweight="bold")
    ax_bar.grid(axis="y", alpha=0.3, linestyle="--")
    ax_bar.legend(loc="upper right", fontsize=10)

    for i in range(3):
        for j, val in enumerate([ozet["prec"][i], ozet["rec"][i], ozet["f1"][i]]):
            offset = (j - 1) * width
            ax_bar.text(i + offset, val*100 + 2, f"%{val*100:.1f}", ha="center", fontsize=9, fontweight="bold")

    # 3. Örnek Test Tahminleri (Doğru ve Yanlış Vakalar)
    ornek_vakalar = []
    # 1 Normal doğru, 1 İskemi doğru, 1 Kanama doğru
    for cls in [0, 1, 2]:
        for r in sonuclar:
            if r["true_label"] == cls and r["pred_label"] == cls and r not in ornek_vakalar:
                ornek_vakalar.append(r)
                break

    for idx, r in enumerate(ornek_vakalar[:3]):
        ax_ex = fig.add_subplot(gs[1, idx])
        ax_ex.imshow(r["vis_rgb"])
        p_max = r["probs"][r["pred_label"]] * 100
        durum = "✅ Doğru" if r["is_correct"] else "❌ Yanlış"
        renk = "green" if r["is_correct"] else "red"
        ax_ex.set_title(
            f"Vaka: {r['case_id']} ({r['oturum']})\n"
            f"Gerçek: {SHORT_NAMES[r['true_label']]} | Tahmin: {SHORT_NAMES[r['pred_label']]} (%{p_max:.1f})\n{durum}",
            fontsize=9, fontweight="bold", color=renk
        )
        ax_ex.axis("off")

    plt.suptitle("🧠 DENSENET-121 TEST SETİ PERFORMANS ANALİZİ (300 VAKA)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(cikis_yolu, dpi=150)
    plt.close()
    print(f"📊 Görsel grafikler kaydedildi: {cikis_yolu}")


# ===========================================================================
# 6. ANA AKIŞ
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="DenseNet-121 Test Değerlendirmesi")
    parser.add_argument("--tta", action="store_true", help="Test-Time Augmentation (5x) etkinleştir")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH), help="Test edilecek .pth model dosyası (virgülle ayırarak Ensemble yapılabilir)")
    parser.add_argument("--tag", type=str, default="", help="Çıktı dosya adı için ek etiket (ör. _V2)")
    args = parser.parse_args()

    tta_aktif = args.tta
    model_yollari = []
    for raw_p in args.model.split(","):
        p = Path(raw_p.strip())
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        model_yollari.append(p)

    tta_str = " + TTA (5x Augmentasyon)" if tta_aktif else ""
    ens_str = f" + ENSEMBLE ({len(model_yollari)} Model)" if len(model_yollari) > 1 else ""

    print("=" * 78)
    print(f"SINIFLANDIRMA MODELI TEST DEGERLENDIRMESI{ens_str}{tta_str}")
    print("=" * 78)

    device = torch.device("cpu")
    print(f"Calisma Cihazi : {device}")
    modeller = []
    bilgiler = []
    for p in model_yollari:
        print(f"Model Dosyasi  : {p}")
        m, info = modeli_yukle(p, device)
        modeller.append(m)
        bilgiler.append(info)
        print(f"  -> Yuklendi (Val F1: %{info.get('val_macro_f1', 0)*100:.2f})")

    if tta_aktif:
        print(f"TTA Stratejisi : Orijinal + Yatay Ayna + +-10 Rotasyon + Kontrast (5x Soft Voting)")

    model_girdi = modeller if len(modeller) > 1 else modeller[0]
    model_bilgi = bilgiler[0]

    # 1. Test Grubu 1 Değerlendirmesi (200 vaka)
    sonuclar_oturum1 = oturum_degerlendir(model_girdi, "Test Grubu 1", OTURUM1_DIR, device, tta_aktif=tta_aktif)

    # 2. Test Grubu 2 Değerlendirmesi (100 vaka)
    sonuclar_oturum2 = oturum_degerlendir(model_girdi, "Test Grubu 2", OTURUM2_DIR, device, tta_aktif=tta_aktif)

    tum_sonuclar = sonuclar_oturum1 + sonuclar_oturum2
    assert len(tum_sonuclar) == 300, f"Beklenen 300 test vakası, bulunan: {len(tum_sonuclar)}"

    # 3. Metrik Karnesini Çıkar ve Kaydet
    sonek = f"{args.tag}{'_TTA' if tta_aktif else ''}"
    rapor_yolu = OUTPUT_DIR / f"faz_siniflandirma_test_karnesi{sonek}.txt"
    ozet, cm = metrikleri_yazdir_ve_kaydet(tum_sonuclar, rapor_yolu, model_bilgi, tta_aktif=tta_aktif)

    # 4. Görselleri Çiz
    gorsel_yolu = OUTPUT_DIR / f"faz_siniflandirma_resmi_test_sonuclari{sonek}.png"
    sonuclari_gorsellestir(tum_sonuclar, ozet, cm, gorsel_yolu)

    print(f"\nSINIFLANDIRMA TESTI BASARIYLA TAMAMLANDI!{tta_str}")


if __name__ == "__main__":
    main()

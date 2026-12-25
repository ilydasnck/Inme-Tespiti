"""
==============================================================================
FAZ 5 — Harici Test Seti ile Model Değerlendirmesi
Dosya   : src/05_test_ve_degerlendirme.py
Referans: PROJECT_RULES.md §7 & §8
==============================================================================

Bu modül, eğitilmiş ResNet34-UNet modelini (models/inme_unet_modeli.pth)
yerel CPU ortamında yükler ve harici 300 test vakası üzerinde sınar:
  • Test Grubu 1: 200 vaka (ASAMA1_Cevaplar.txt eşleştirmesi ile)
  • Test Grubu 2: 100 vaka
  • Toplam      : 300 tam eşleşen test kesiti

Hesaplanan Metrikler:
  1. İskemi IoU & Dice Skoru
  2. Kanama IoU & Dice Skoru
  3. Lezyon Mean IoU (Jaccard İndeksi)
  4. Binary Sınıflandırma Başarısı (Accuracy, Sensitivity, Specificity, F1)
  5. outputs/faz5_test_karnesi.txt ve outputs/faz5_resmi_test_sonuclari.png çıktısı

ÇALIŞTIRMA:
  python src/05_test_ve_degerlendirme.py
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
from pathlib import Path
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import segmentation_models_pytorch as smp

# ---------------------------------------------------------------------------
# 0. Sabitler ve Dizinler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "inme_unet_modeli.pth"
TEST_ROOT    = PROJECT_ROOT / "data" / "test"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OTURUM1_DIR  = TEST_ROOT / "oturum1"
OTURUM2_DIR  = TEST_ROOT / "oturum2"

# ImageNet Normalizasyonu
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ===========================================================================
# 1. MODEL YÜKLEME (CPU)
# ===========================================================================

def modeli_yukle(model_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """
    Eğitilmiş model ağırlıklarını CPU üzerinde yükler.
    weights_only=False ile checkpoint sözlüğü (epoch, val_mean_iou vb.) tam okunur.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=3,
        activation=None,
    )

    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        info = {
            "epoch": checkpoint.get("epoch", "N/A"),
            "val_mean_iou": checkpoint.get("val_mean_iou", 0.0),
            "val_iskemi_iou": checkpoint.get("val_iskemi_iou", 0.0),
            "val_kanama_iou": checkpoint.get("val_kanama_iou", 0.0),
        }
    else:
        model.load_state_dict(checkpoint)
        info = {"epoch": "N/A", "val_mean_iou": 0.0}

    model.to(device)
    model.eval()
    return model, info


# ===========================================================================
# 2. GÖRÜNTÜ ÖN İŞLEME VE REFERANS MASKE DÖNÜŞTÜRÜCÜ
# ===========================================================================

def goruntu_hazirla(img_bgr: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """
    Ham BT kesitini modelin beklediği (1, 3, 256, 256) float32 ImageNet normalize tensörüne çevirir.
    Eğitimdeki ön işleme adımlarıyla (GaussianBlur + CLAHE) birebir aynıdır.
    """
    # 1. Gauss gürültü azaltma
    blur = cv2.GaussianBlur(img_bgr, (3, 3), 0)

    # 2. CLAHE (Luminance kanalına kontrast iyileştirme)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    enhanced_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # 3. 256x256 Resize (INTER_AREA)
    resized_bgr = cv2.resize(enhanced_bgr, (256, 256), interpolation=cv2.INTER_AREA)

    # 4. BGR -> RGB ve ImageNet Normalizasyonu
    rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm_rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD

    # 5. Tensör Boyutu: (H, W, C) -> (1, C, H, W)
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor, resized_bgr


def referans_maskeyi_cozumle(mask_bgr: np.ndarray) -> np.ndarray:
    """
    Renkli referans maskeyi (RGB) {0, 1, 2} sınıf indeksine dönüştürür.
      • Mavi  (B=255) -> Sınıf 1: İskemi
      • Yeşil (G=255) -> Sınıf 2: Kanama
      • Siyah (0,0,0) -> Sınıf 0: Arka Plan / Normal
    Maske 256x256 boyutuna INTER_NEAREST ile küçültülür.
    """
    # 256x256'ya NEAREST ile boyutlandır (sınıf renklerini bozmaz)
    mask_res = cv2.resize(mask_bgr, (256, 256), interpolation=cv2.INTER_NEAREST)
    b, g, r = cv2.split(mask_res)

    target = np.zeros((256, 256), dtype=np.int64)

    # İskemi: Mavi baskın pikseller
    iskemi_mask = (b > 100) & (b.astype(int) - g.astype(int) > 20) & (b.astype(int) - r.astype(int) > 20)
    target[iskemi_mask] = 1

    # Kanama: Yeşil baskın pikseller
    kanama_mask = (g > 100) & (g.astype(int) - b.astype(int) > 20) & (g.astype(int) - r.astype(int) > 20)
    target[kanama_mask] = 2

    return target


# ===========================================================================
# 3. METRİK HESAPLAMA FONKSİYONLARI (IoU & Dice)
# ===========================================================================

def sinif_iou_ve_dice(pred: np.ndarray, target: np.ndarray, sinif_id: int, eps: float = 1e-7) -> tuple[float, float]:
    """
    Belirli bir sınıf için IoU (Jaccard) ve Dice (F1) skorunu hesaplar.
    """
    p = (pred == sinif_id)
    t = (target == sinif_id)

    tp = np.logical_and(p, t).sum()
    fp = np.logical_and(p, np.logical_not(t)).sum()
    fn = np.logical_and(np.logical_not(p), t).sum()

    birlesim = tp + fp + fn
    if birlesim == 0:
        # Ne hedefte var ne de model uydurdu -> Kusursuz Negatiflik (1.0)
        return 1.0, 1.0

    iou = (tp + eps) / (birlesim + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return float(iou), float(dice)


# ===========================================================================
# 4. TEK BİR OTURUMU DEĞERLENDİRME
# ===========================================================================

def oturum_degerlendir(
    model: torch.nn.Module,
    oturum_adi: str,
    oturum_dir: Path,
    device: torch.device,
) -> dict:
    """
    Verilen oturum klasöründeki tüm test çiftlerini değerlendirir.
    """
    images_dir = oturum_dir / "images"
    masks_dir  = oturum_dir / "masks"

    img_files = sorted(images_dir.glob("*.png"))
    print(f"\n🔬 {oturum_adi.upper()} Değerlendiriliyor ({len(img_files)} vaka)...")

    sonuclar = {
        "vaka_sayisi": len(img_files),
        "iskemi_ious": [],
        "iskemi_dices": [],
        "kanama_ious": [],
        "kanama_dices": [],
        "lezyon_mean_ious": [],
        # Binary Sınıflandırma (İnme Var / Yok)
        "tp_bin": 0, "tn_bin": 0, "fp_bin": 0, "fn_bin": 0,
        "vakalar": []
    }

    with torch.no_grad():
        for f in img_files:
            mask_file = masks_dir / f.name
            if not mask_file.exists():
                continue

            img_bgr  = cv2.imread(str(f))
            mask_bgr = cv2.imread(str(mask_file))
            if img_bgr is None or mask_bgr is None:
                continue

            # Model Tahmini
            x_tensor, enhanced_bgr = goruntu_hazirla(img_bgr)
            x_tensor = x_tensor.to(device)
            logits   = model(x_tensor)
            pred     = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

            # Referans Maske (Ground Truth)
            target = referans_maskeyi_cozumle(mask_bgr)

            # Metrikler
            i_iou, i_dice = sinif_iou_ve_dice(pred, target, sinif_id=1)
            k_iou, k_dice = sinif_iou_ve_dice(pred, target, sinif_id=2)

            # Yalnızca hedefte ilgili lezyon varsa lezyon ortalamasına dahil et
            # (veya model tahmin ettiyse)
            has_iskemi = (target == 1).any() or (pred == 1).any()
            has_kanama = (target == 2).any() or (pred == 2).any()

            aktif_ious = []
            if has_iskemi: aktif_ious.append(i_iou)
            if has_kanama: aktif_ious.append(k_iou)
            
            # Eğer ikisi de yoksa (normal vaka) ve model de temiz bildiyse 1.0
            l_miou = np.mean(aktif_ious) if aktif_ious else 1.0

            sonuclar["iskemi_ious"].append(i_iou)
            sonuclar["iskemi_dices"].append(i_dice)
            sonuclar["kanama_ious"].append(k_iou)
            sonuclar["kanama_dices"].append(k_dice)
            sonuclar["lezyon_mean_ious"].append(l_miou)

            # Binary Sınıflandırma Tespiti (İnme Var mı?)
            gercek_var = bool((target > 0).any())
            tahmin_var = bool((pred > 0).any())

            if gercek_var and tahmin_var:
                sonuclar["tp_bin"] += 1
            elif not gercek_var and not tahmin_var:
                sonuclar["tn_bin"] += 1
            elif not gercek_var and tahmin_var:
                sonuclar["fp_bin"] += 1
            elif gercek_var and not tahmin_var:
                sonuclar["fn_bin"] += 1

            sonuclar["vakalar"].append({
                "dosya": f.name,
                "gercek_inme": gercek_var,
                "tahmin_inme": tahmin_var,
                "iskemi_iou": i_iou,
                "kanama_iou": k_iou,
                "miou": l_miou,
                "img_bgr": enhanced_bgr,
                "pred": pred,
                "target": target
            })

    return sonuclar


# ===========================================================================
# 5. TEST SONUÇLARINI GÖRSELLEŞTİRME VE KARNE OLUŞTURMA
# ===========================================================================

def metrik_ozeti_yazdir(baslik: str, res: dict) -> str:
    n = res["vaka_sayisi"]
    mean_iskemi_iou  = np.mean(res["iskemi_ious"])
    mean_iskemi_dice = np.mean(res["iskemi_dices"])
    mean_kanama_iou  = np.mean(res["kanama_ious"])
    mean_kanama_dice = np.mean(res["kanama_dices"])
    genel_miou       = np.mean(res["lezyon_mean_ious"])

    # Binary Metrikler
    tp = res["tp_bin"]
    tn = res["tn_bin"]
    fp = res["fp_bin"]
    fn = res["fn_bin"]

    acc  = (tp + tn) / n if n > 0 else 0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1   = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

    metin = f"""
==============================================================================
📊 {baslik.upper()} TEST SONUÇLARI (Toplam Vaka: {n})
==============================================================================
🎯 SEGMENTASYON METRİKLERİ (Piksel Örtüşüm Başarısı):
  • İskemik İnme IoU : %{mean_iskemi_iou * 100:.2f}  |  Dice (F1): %{mean_iskemi_dice * 100:.2f}
  • Kanama İnme IoU  : %{mean_kanama_iou * 100:.2f}  |  Dice (F1): %{mean_kanama_dice * 100:.2f}
  • Lezyon Mean IoU  : %{genel_miou * 100:.2f}

🩺 BİNARY İNME TESPİTİ (Hasta/Sağlıklı Ayrımı):
  • Doğruluk (Accuracy)     : %{acc * 100:.2f} ({tp + tn}/{n})
  • Duyarlılık (Sensitivity): %{sens * 100:.2f} (Hasta olanı yakalama)
  • Özgüllük (Specificity)  : %{spec * 100:.2f} (Sağlıklıya lezyon uydurmama)
  • F1-Skoru                : %{f1 * 100:.2f}
  • Karmaşıklık Matrisi     : TP={tp}, TN={tn}, FP={fp}, FN={fn}
"""
    print(metin)
    return metin


def ornek_tahminleri_ciz(vakalar: list[dict], cikti_yolu: Path, limit: int = 8) -> None:
    """
    Test setinden lezyonlu örnekleri seçer ve
    [Ham BT | Referans Maske | Model Tahmini] formatında yan yana çizer.
    """
    # Lezyonlu ve başarılı örnekleri öne al
    lezyonlular = [v for v in vakalar if v["gercek_inme"] and v["miou"] > 0.4]
    if len(lezyonlular) < limit:
        lezyonlular += [v for v in vakalar if v["gercek_inme"]]
    secilenler = lezyonlular[:limit]

    fig, eksenler = plt.subplots(len(secilenler), 3, figsize=(12, 3.5 * len(secilenler)))
    fig.suptitle("TEST SETİ MODEL TAHMİNLERİ\n(Ham BT Kesiti | Referans Maske | ResNet34-UNet Tahmini)", fontsize=13, fontweight="bold", y=0.995)

    def renklendir(m):
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        rgb[m == 1] = [0, 200, 255]  # İskemi: Camgöbeği
        rgb[m == 2] = [255, 50, 50]  # Kanama: Kırmızı
        return rgb

    for i, v in enumerate(secilenler):
        img_rgb = cv2.cvtColor(v["img_bgr"], cv2.COLOR_BGR2RGB)
        target_rgb = renklendir(v["target"])
        pred_rgb   = renklendir(v["pred"])

        eksenler[i][0].imshow(img_rgb)
        eksenler[i][0].set_title(f"Ham BT: {v['dosya']}", fontsize=8)
        eksenler[i][0].axis("off")

        eksenler[i][1].imshow(target_rgb)
        eksenler[i][1].set_title("Referans Maske (Doğru)", fontsize=8)
        eksenler[i][1].axis("off")

        eksenler[i][2].imshow(pred_rgb)
        eksenler[i][2].set_title(f"Model Tahmini (IoU: %{v['miou']*100:.1f})", fontsize=8)
        eksenler[i][2].axis("off")

    plt.tight_layout()
    plt.savefig(str(cikti_yolu), dpi=110, bbox_inches="tight")
    print(f"  💾 Görsel doğrulama çıktısı kaydedildi: {cikti_yolu}")


# ===========================================================================
# ANA PROGRAM
# ===========================================================================

def main():
    print("\n🧠 Beyin BT İnme Tespiti — FAZ 5: Harici Test Seti Değerlendirmesi")
    print(f"   Model Yolu: {MODEL_PATH}")
    device = torch.device("cpu")
    print(f"   Cihaz     : {device.type.upper()}")

    # 1. Modeli Yükle
    baslangic = time.time()
    model, info = modeli_yukle(MODEL_PATH, device)
    print(f"   Ağırlıklar Yüklendi! (Eğitim Sonu Val Mean IoU: %{info['val_mean_iou']*100:.2f})")

    # 2. Test Grubu 1 Değerlendirmesi
    res1 = oturum_degerlendir(model, "Test Grubu 1", OTURUM1_DIR, device)
    rapor1 = metrik_ozeti_yazdir("Test Grubu 1", res1)

    # 3. Test Grubu 2 Değerlendirmesi
    res2 = oturum_degerlendir(model, "Test Grubu 2", OTURUM2_DIR, device)
    rapor2 = metrik_ozeti_yazdir("Test Grubu 2", res2)

    # 4. Genel Rapor (Test Grubu 1 + Test Grubu 2 Birleşik: 300 Vaka)
    birlesik = {
        "vaka_sayisi": res1["vaka_sayisi"] + res2["vaka_sayisi"],
        "iskemi_ious": res1["iskemi_ious"] + res2["iskemi_ious"],
        "iskemi_dices": res1["iskemi_dices"] + res2["iskemi_dices"],
        "kanama_ious": res1["kanama_ious"] + res2["kanama_ious"],
        "kanama_dices": res1["kanama_dices"] + res2["kanama_dices"],
        "lezyon_mean_ious": res1["lezyon_mean_ious"] + res2["lezyon_mean_ious"],
        "tp_bin": res1["tp_bin"] + res2["tp_bin"],
        "tn_bin": res1["tn_bin"] + res2["tn_bin"],
        "fp_bin": res1["fp_bin"] + res2["fp_bin"],
        "fn_bin": res1["fn_bin"] + res2["fn_bin"],
        "vakalar": res1["vakalar"] + res2["vakalar"]
    }
    rapor_genel = metrik_ozeti_yazdir("Genel Test Raporu (300 Vaka)", birlesik)

    # 5. Raporu ve Görselleri Kaydet
    karne_dosyasi = OUTPUT_DIR / "faz5_test_karnesi.txt"
    with open(karne_dosyasi, "w", encoding="utf-8") as f:
        f.write(rapor1 + "\n" + rapor2 + "\n" + rapor_genel)
    print(f"  📄 Detaylı karne metin dosyasına kaydedildi: {karne_dosyasi}")

    gorsel_dosyasi = OUTPUT_DIR / "faz5_resmi_test_sonuclari.png"
    ornek_tahminleri_ciz(birlesik["vakalar"], gorsel_dosyasi, limit=8)

    gecen_sure = time.time() - baslangic
    print(f"\n🎉 300 Test Vakasının Değerlendirmesi Tamamlandı! (Süre: {gecen_sure:.1f} saniye)")
    print("=" * 78)


if __name__ == "__main__":
    main()

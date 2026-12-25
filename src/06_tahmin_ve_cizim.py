"""
==============================================================================
FAZ 5 — Klinik Çıkarım, Kontür Çizimi ve Tahmin Modülü
Dosya   : src/06_tahmin_ve_cizim.py
Referans: PROJECT_RULES.md §7 & §8
==============================================================================

Bu modül:
  1. Tek bir beyin BT kesitini girdi olarak alır.
  2. Modeli CPU üzerinde eval modunda çalıştırarak lezyonu segmentasyon yapar.
  3. OpenCV cv2.findContours() ile lezyon sınırlarını çıkarır.
  4. Orijinal BT kesiti üzerine renkli kontür çizer:
       • İskemi için: Camgöbeği / Mavi kontür
       • Kanama için: Kırmızı kontür
  5. cv2.moments() ağırlık merkeziyle lezyonun hangi yarımkürede (SOL / SAĞ LOB)
     olduğunu ve beyin alanının yüzde kaçını kapladığını hesaplar.
  6. FastAPI ve mobil arayüze doğrudan bağlanabilecek temiz bir Python API sunar.

Kullanım:
  python src/06_tahmin_ve_cizim.py --input "data/test/oturum1/images/10007.png"
  python src/06_tahmin_ve_cizim.py --demo   # Rastgele 5 test vakasında klinik analiz yapar
"""

import argparse
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import segmentation_models_pytorch as smp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "inme_unet_modeli.pth"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ===========================================================================
# 1. MODEL YÖNETİCİSİ (Singleton / Önbellekli Yükleme)
# ===========================================================================

_MODEL = None

def get_model(model_path: Path = MODEL_PATH) -> torch.nn.Module:
    """Modeli CPU belleğine bir kez yükler ve önbellekten sunar."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=3,
        activation=None,
    )
    checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to("cpu")
    model.eval()
    _MODEL = model
    return _MODEL


# ===========================================================================
# 2. KLİNİK ÇIKARIM VE TAHMİN FONKSİYONU (FastAPI Uyumlu API)
# ===========================================================================

def klinik_tahmin_ve_cizim(
    goruntu_girdisi: str | Path | np.ndarray,
    esik_alani: int = 20,
) -> dict:
    """
    Girdi olarak dosya yolu veya (H, W, 3) BGR numpy array alır.

    Dönüş Sözlüğü (FastAPI ve Mobil Entegrasyon için Hazır):
    {
        "tespit": "İskemi" | "Kanama" | "Normal (İnme Yok)",
        "lezyon_var_mi": bool,
        "lezyon_piksel_sayisi": int,
        "lezyon_alan_orani": float (%),
        "yarimkure": "SOL LOB" | "SAĞ LOB" | "BİLATERAL" | None,
        "agirlik_merkezi": (cx, cy) | None,
        "cizilmis_gorsel_bgr": np.ndarray (256, 256, 3),
        "tahmin_maskesi": np.ndarray (256, 256)
    }
    """
    # 1. Görüntü Okuma
    if isinstance(goruntu_girdisi, (str, Path)):
        img_bgr = cv2.imread(str(goruntu_girdisi))
        if img_bgr is None:
            raise ValueError(f"Görüntü okunamadı: {goruntu_girdisi}")
    else:
        img_bgr = goruntu_girdisi.copy()

    # 2. Ön İşleme Pipeline'ı (GaussianBlur + CLAHE)
    blur = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    enhanced_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # 256x256 Boyutlama
    resized_bgr = cv2.resize(enhanced_bgr, (256, 256), interpolation=cv2.INTER_AREA)

    # ImageNet Normalizasyonu
    rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm_rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float()

    # 3. Model Tahmini (CPU, No-Grad)
    model = get_model()
    with torch.no_grad():
        logits = model(tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).numpy().astype(np.uint8)

    # 4. Klinik Analiz (Lezyon Türü, Alanı ve Konumu)
    iskemi_pikselleri = int((pred_mask == 1).sum())
    kanama_pikselleri = int((pred_mask == 2).sum())

    cizilmis_bgr = resized_bgr.copy()
    tespit = "Normal (İnme Yok)"
    lezyon_var_mi = False
    yarimkure = None
    agirlik_merkezi = None
    baskın_sinif = 0

    if kanama_pikselleri >= esik_alani and kanama_pikselleri >= iskemi_pikselleri:
        tespit = "Hemorajik İnme (Kanama)"
        lezyon_var_mi = True
        baskın_sinif = 2
    elif iskemi_pikselleri >= esik_alani:
        tespit = "İskemik İnme (Tıkanıklık)"
        lezyon_var_mi = True
        baskın_sinif = 1

    toplam_lezyon_piksel = kanama_pikselleri + iskemi_pikselleri

    # Beyin parankim alanını kabaca tespit et (siyah kafa tası dışını ele)
    gri = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    beyin_pikselleri = int((gri > 20).sum())
    alan_orani = (toplam_lezyon_piksel / beyin_pikselleri * 100.0) if beyin_pikselleri > 0 else 0.0

    # 5. Kontür Çizimi ve Ağırlık Merkezi Hesabı
    if lezyon_var_mi:
        # İskemi Kontürleri (Camgöbeği/Mavi)
        if iskemi_pikselleri >= esik_alani:
            mask_i = (pred_mask == 1).astype(np.uint8)
            konturlar_i, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Camgöbeği: BGR(255, 200, 0)
            cv2.drawContours(cizilmis_bgr, konturlar_i, -1, (255, 200, 0), thickness=2)

        # Kanama Kontürleri (Kırmızı)
        if kanama_pikselleri >= esik_alani:
            mask_k = (pred_mask == 2).astype(np.uint8)
            konturlar_k, _ = cv2.findContours(mask_k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Kırmızı: BGR(0, 0, 255)
            cv2.drawContours(cizilmis_bgr, konturlar_k, -1, (0, 0, 255), thickness=2)

        # Ağırlık Merkezi (cv2.moments) ile Yarımküre Tespiti
        baskin_maske = (pred_mask == baskın_sinif).astype(np.uint8)
        M = cv2.moments(baskin_maske)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            agirlik_merkezi = (cx, cy)

            # Merkez çizgisini işaretle (cx=128)
            # Radyolojik Konvansiyon: Görüntünün SOL tarafı hastanın SAĞ hemisferidir!
            # Klasik kartezyen: x < 128 (Sol Taraf), x >= 128 (Sağ Taraf)
            if cx < 120:
                yarimkure = "SOL HEMİSFER (Radyolojik: Sağ Lob)"
            elif cx > 136:
                yarimkure = "SAĞ HEMİSFER (Radyolojik: Sol Lob)"
            else:
                yarimkure = "SANTRAL / BİLATERAL (Orta Hat)"

            # Ağırlık merkezine küçük bir işaret koy
            cv2.circle(cizilmis_bgr, (cx, cy), 3, (0, 255, 255), -1)

    return {
        "tespit": tespit,
        "lezyon_var_mi": lezyon_var_mi,
        "lezyon_piksel_sayisi": toplam_lezyon_piksel,
        "lezyon_alan_orani": round(alan_orani, 2),
        "yarimkure": yarimkure,
        "agirlik_merkezi": agirlik_merkezi,
        "cizilmis_gorsel_bgr": cizilmis_bgr,
        "tahmin_maskesi": pred_mask,
    }


# ===========================================================================
# 3. DEMO VE GÖRSELLEŞTİRME
# ===========================================================================

def demo_calistir(limit: int = 6) -> None:
    """Test setinden farklı vakaları seçip klinik çıkarım raporu üretir."""
    print("\n🔬 KLİNİK ÇIKARIM DEMOSU ÇALIŞTIRILIYOR...")

    test_imgs = list((PROJECT_ROOT / "data" / "test" / "oturum1" / "images").glob("*.png")) + \
                list((PROJECT_ROOT / "data" / "test" / "oturum2" / "images").glob("*.png"))

    secilenler = [
        "10007.png",  # Büyük Kanama
        "10029.png",  # Küçük Kanama
        "10241.png",  # İskemi
        "11114.png",  # İskemi
        "10189.png",  # Normal (Sağlıklı)
        "10200.png",  # Normal (Sağlıklı)
    ]

    fig, eksenler = plt.subplots(len(secilenler), 2, figsize=(10, 4 * len(secilenler)))
    fig.suptitle("OTOMATİK İNME VE KANAMA KLİNİK KARAR DESTEK RAPORU", fontsize=14, fontweight="bold", y=0.995)

    for i, dosya_adi in enumerate(secilenler):
        eslesen = [p for p in test_imgs if p.name == dosya_adi]
        if not eslesen:
            continue
        p = eslesen[0]

        sonuc = klinik_tahmin_ve_cizim(p)

        # Orijinal Görüntü
        ham = cv2.imread(str(p))
        ham_rgb = cv2.cvtColor(cv2.resize(ham, (256, 256)), cv2.COLOR_BGR2RGB)
        cizilmis_rgb = cv2.cvtColor(sonuc["cizilmis_gorsel_bgr"], cv2.COLOR_BGR2RGB)

        eksenler[i][0].imshow(ham_rgb, cmap="gray")
        eksenler[i][0].set_title(f"Girdi Kesiti: {dosya_adi}", fontsize=9)
        eksenler[i][0].axis("off")

        eksenler[i][1].imshow(cizilmis_rgb)
        bilgi_baslik = (
            f"Tanı: {sonuc['tespit']}\n"
            f"Lezyon Alanı: %{sonuc['lezyon_alan_orani']} | Konum: {sonuc['yarimkure'] or 'Yok'}"
        )
        eksenler[i][1].set_title(bilgi_baslik, fontsize=9, fontweight="bold",
                                 color="red" if "Kanama" in sonuc["tespit"] else ("blue" if "İskemi" in sonuc["tespit"] else "green"))
        eksenler[i][1].axis("off")

        print(f"[{i+1}] {dosya_adi:<12} -> {sonuc['tespit']:<26} | Alan: %{sonuc['lezyon_alan_orani']:<5} | Konum: {sonuc['yarimkure']}")

    plt.tight_layout()
    cikti = OUTPUT_DIR / "faz5_klinik_karar_destek_ornekleri.png"
    plt.savefig(str(cikti), dpi=110, bbox_inches="tight")
    print(f"\n💾 Klinik karar destek görseli kaydedildi: {cikti}")


def main():
    parser = argparse.ArgumentParser(description="Faz 5: Klinik Çıkarım ve Tahmin")
    parser.add_argument("--input", type=str, default=None, help="Tahmin edilecek görüntü dosya yolu")
    parser.add_argument("--demo", action="store_true", help="Demo test vakalarını çalıştır")
    args = parser.parse_args()

    if args.input:
        sonuc = klinik_tahmin_ve_cizim(args.input)
        print("\n" + "=" * 60)
        print("🧠 KLİNİK ÇIKARIM SONUCU")
        print("=" * 60)
        print(f"  • Dosya         : {args.input}")
        print(f"  • Tespit        : {sonuc['tespit']}")
        print(f"  • Lezyon Var mı?: {'EVET' if sonuc['lezyon_var_mi'] else 'HAYIR'}")
        print(f"  • Lezyon Oranı  : %{sonuc['lezyon_alan_orani']}")
        print(f"  • Yarımküre     : {sonuc['yarimkure']}")
        print(f"  • Ağırlık Merkz.: {sonuc['agirlik_merkezi']}")
        print("=" * 60)
    else:
        demo_calistir()


if __name__ == "__main__":
    main()

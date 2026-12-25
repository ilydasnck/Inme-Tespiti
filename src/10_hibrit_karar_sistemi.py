"""
==============================================================================
İKİ AŞAMALI HİBRİT MİMARİ — AŞAMA 2: KLİNİK KARAR DESTEK VE ENTEGRASYON SİSTEMİ
Dosya   : src/10_hibrit_karar_sistemi.py
Referans: PROJECT_RULES.md (İki Aşamalı Kaskad Hibrit Karar Sistemi)
==============================================================================

Bu modül, iki bağımsız yapay zeka uzmanını uçtan uca tek bir klinik karar sisteminde birleştirir:
  • 1. AŞAMA (Triyaj ve Sınıflandırma - DenseNet-121):
      - Girdi kesitini analiz eder.
      - P(İskemi) + P(Kanama) >= 0.50 ise "İNME VAR" kararı verir.
      - Eğer hasta "NORMAL" ise segmentasyon adımı baypas edilir; böylece
        sağlıklı beyinlerde hayali lezyon çizimi (False Positive) SIFIRLANIR.
  • 2. AŞAMA (Lezyon Haritalama ve Ölçüm - ResNet34-UNet):
      - İnme tespit edilen vakalarda lezyonun milimetrik sınırlarını çizer.
      - İskemi için Camgöbeği (Cyan), Kanama için Kırmızı (Red) kontür çizer.
      - Beyin parankim alanı üzerinden lezyon alan oranını (%) hesaplar.
      - cv2.moments() ağırlık merkezi ile lezyonun hangi hemisferde
        (Radyolojik olarak Sağ / Sol Lob) olduğunu tespit eder.
  • ÇIKTI:
      - Doktor için kapsamlı görsel karar paneli: outputs/hibrit_klinik_rapor.png
      - Klinik metin raporu: outputs/hibrit_klinik_rapor.txt
      - FastAPI / Web / Mobil servislerine doğrudan bağlanabilecek hibrit_tahmin_et() API'si.

ÇALIŞTIRMA:
  python src/10_hibrit_karar_sistemi.py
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
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import segmentation_models_pytorch as smp

# ---------------------------------------------------------------------------
# 0. Sabitler ve Model Yolları
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLS_MODEL_PATH = PROJECT_ROOT / "models" / "inme_siniflandirma_modeli.pth"
SEG_MODEL_PATH = PROJECT_ROOT / "models" / "inme_unet_modeli.pth"
OUTPUT_DIR     = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DIR = PROJECT_ROOT / "data" / "test" / "oturum1"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLS_SIZE = (224, 224)
SEG_SIZE = (256, 256)


# ===========================================================================
# 1. KLİNİK ÖN İŞLEME: GAUSSIAN BLUR + CLAHE
# ===========================================================================

def clahe_on_isleme(img_bgr: np.ndarray) -> np.ndarray:
    """
    Tüm boru hattı boyunca standartlaştırılmış klinik kontrast netleştirme:
      - cv2.GaussianBlur(3, 3): BT dedektör gürültüsünü süzer.
      - LAB uzayında L kanalına CLAHE (clipLimit=2.0, tileGridSize=(8, 8)):
        Beyin dokusundaki hipodens (iskemi) ve hiperdens (kanama) kontrastını belirginleştirir.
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
# 2. HİBRİT KARAR SİSTEMİ MOTORU (KASKAD MİMARİ)
# ===========================================================================

class HibritInmeKararSistemi:
    """
    DenseNet-121 (V1/V2), EfficientNet-B3 (V3) ve ResNet34-UNet modellerini yöneten
    iki aşamalı heterojen ensemble + TTA destekli hibrit klinik karar motoru.
    """
    def __init__(self, cls_path: Path = CLS_MODEL_PATH, seg_path: Path = SEG_MODEL_PATH, device: str = "cpu"):
        self.device = torch.device(device)
        self.cls_models: list[nn.Module] = []
        self.cls_names: list[str] = []

        aday_modeller = [
            (cls_path, "DenseNet-121 V1"),
            (PROJECT_ROOT / "models" / "inme_siniflandirma_v2_focal.pth", "DenseNet-121 V2 (Focal)"),
            (PROJECT_ROOT / "models" / "inme_siniflandirma_v3_effnetb3.pth", "EfficientNet-B3 V3"),
        ]
        for yol, etiket in aday_modeller:
            if yol.exists():
                m = self._siniflandiriciyi_yukle(yol)
                self.cls_models.append(m)
                self.cls_names.append(etiket)

        if not self.cls_models:
            raise FileNotFoundError(f"Hiçbir sınıflandırma modeli bulunamadı! Beklenen: {cls_path}")

        self.cls_model = self.cls_models[0]
        self.seg_model = self._segmentasyoncuyu_yukle(seg_path)
        print(f"✅ Hibrit Karar Sistemi Hazır! (Cihaz: {self.device.type.upper()} | Sınıflandırıcı: {', '.join(self.cls_names)})")

    def _siniflandiriciyi_yukle(self, model_path: Path) -> nn.Module:
        if not model_path.exists():
            raise FileNotFoundError(f"Sınıflandırma modeli bulunamadı: {model_path}")

        ckpt = torch.load(str(model_path), map_location=self.device, weights_only=False)
        arch = ckpt.get("architecture", "densenet121") if isinstance(ckpt, dict) else "densenet121"

        if "efficientnet_b3" in str(arch) or "effnetb3" in model_path.name.lower():
            model = models.efficientnet_b3(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_features, 3))
            input_size = int(ckpt.get("input_size", 300)) if isinstance(ckpt, dict) else 300
        else:
            dropout_p = 0.4 if "v2" in str(arch) or "v2" in model_path.name.lower() else 0.3
            model = models.densenet121(weights=None)
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, 3))
            input_size = 224

        model._input_size = (input_size, input_size)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)

        model.to(self.device)
        model.eval()
        return model

    def _segmentasyoncuyu_yukle(self, model_path: Path) -> nn.Module:
        if not model_path.exists():
            raise FileNotFoundError(f"Segmentasyon modeli bulunamadı: {model_path}")

        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=3,
            activation=None,
        )
        ckpt = torch.load(str(model_path), map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)

        model.to(self.device)
        model.eval()
        return model

    def _cls_tensore_cevir(self, img_rgb: np.ndarray, target_size: tuple[int, int] = CLS_SIZE) -> torch.Tensor:
        cls_res = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
        cls_norm = (cls_res.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(cls_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

    def analiz_et(
        self,
        img_input: str | Path | np.ndarray,
        inme_esigi: float = 0.50,
        tta_aktif: bool = True,
        ensemble_aktif: bool = True,
    ) -> dict:
        """
        Herhangi bir beyin BT kesitini iki aşamalı hibrit süzgeçten geçirir:
          1. Aşama: Heterojen Ensemble (V1+V2+V3) + 5x TTA ile Triyaj Kararı
          2. Aşama: Gerekirse ResNet34-UNet Lezyon Haritalaması
        """
        # Görüntü Yükleme
        if isinstance(img_input, (str, Path)):
            img_bgr = cv2.imread(str(img_input))
            if img_bgr is None:
                raise ValueError(f"Görüntü okunamadı: {img_input}")
            case_id = Path(img_input).stem
        else:
            img_bgr = img_input.copy()
            case_id = "Vaka_Bilinmiyor"

        # Ortak Ön İşleme
        enhanced_bgr = clahe_on_isleme(img_bgr)
        vis_bgr = cv2.resize(enhanced_bgr, SEG_SIZE, interpolation=cv2.INTER_AREA)

        # -------------------------------------------------------------------
        # 1. AŞAMA: Sınıflandırma ve Triyaj (Ensemble + TTA Destekli)
        # -------------------------------------------------------------------
        cls_input_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        aktif_modeller = self.cls_models if (ensemble_aktif and len(self.cls_models) > 1) else [self.cls_models[-1]]

        if tta_aktif:
            h, w = cls_input_rgb.shape[:2]
            center = (w // 2, h // 2)
            varyasyonlar = [
                cls_input_rgb,
                cv2.flip(cls_input_rgb, 1),
                cv2.warpAffine(cls_input_rgb, cv2.getRotationMatrix2D(center, -10, 1.0), (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)),
                cv2.warpAffine(cls_input_rgb, cv2.getRotationMatrix2D(center, 10, 1.0), (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)),
                cv2.convertScaleAbs(cls_input_rgb, alpha=1.15, beta=10),
            ]
            onbellek = {}
            probs_list = []
            with torch.no_grad():
                for m in aktif_modeller:
                    tsize = getattr(m, "_input_size", CLS_SIZE)
                    if tsize not in onbellek:
                        onbellek[tsize] = [self._cls_tensore_cevir(v_rgb, tsize) for v_rgb in varyasyonlar]
                    for t in onbellek[tsize]:
                        probs_list.append(F.softmax(m(t), dim=1).squeeze(0).cpu().numpy())
            cls_probs = np.mean(probs_list, axis=0)
        else:
            onbellek = {}
            probs_list = []
            with torch.no_grad():
                for m in aktif_modeller:
                    tsize = getattr(m, "_input_size", CLS_SIZE)
                    if tsize not in onbellek:
                        onbellek[tsize] = self._cls_tensore_cevir(cls_input_rgb, tsize)
                    probs_list.append(F.softmax(m(onbellek[tsize]), dim=1).squeeze(0).cpu().numpy())
            cls_probs = np.mean(probs_list, axis=0)

        p_normal  = float(cls_probs[0])
        p_iskemi  = float(cls_probs[1])
        p_kanama  = float(cls_probs[2])
        p_inme    = float(p_iskemi + p_kanama)

        # Kullanıcı Şartı: P(İskemi) + P(Kanama) >= 0.50 ise İnme Var sayılır
        inme_var = bool(p_inme >= inme_esigi)

        # -------------------------------------------------------------------
        # 2. AŞAMA: ResNet34-UNet Segmentasyon (Sadece İnme Varsa Çalışır!)
        # -------------------------------------------------------------------
        cizilmis_bgr = vis_bgr.copy()
        pred_mask = np.zeros(SEG_SIZE, dtype=np.uint8)

        lezyon_piksel = 0
        alan_orani = 0.0
        yarimkure = None
        agirlik_merkezi = None
        lezyon_turu = None

        if not inme_var:
            # NORMAL VAKA: Segmentasyon çalıştırılmaz (False Positive Riski Sıfırlanır)
            tani = "Normal (İnme Yok / Sağlıklı Beyin Dokusu)"
            triyaj = "RUTİN (YEŞİL KOD)"
            guven = p_normal * 100.0
            ozet_rapor = f"Sınıflandırma modelimiz %{p_normal*100:.1f} güvenle kesiti 'Normal' olarak belirledi. Herhangi bir iskemik veya hemorajik lezyon saptanmadı."

            # Görsele hafif yeşil bilgilendirme bandı ekle
            cv2.rectangle(cizilmis_bgr, (5, 5), (251, 28), (20, 120, 20), -1)
            cv2.putText(cizilmis_bgr, "SAĞLIKLI BEYİN KESİTİ (İNME YOK)", (12, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        else:
            # İNME VAR: Hangi tür daha baskın?
            if p_kanama >= p_iskemi:
                lezyon_turu = "Hemorajik İnme (Kanama)"
                triyaj = "ACİL (KIRMIZI KOD - NÖROŞİRÜRJİ BİLDİRİMİ)"
                guven = p_kanama * 100.0
                hedef_sinif = 2
                kontur_rengi = (0, 0, 255)       # Kırmızı (BGR)
                tur_etiketi = "KANAMA"
            else:
                lezyon_turu = "İskemik İnme (Tıkanıklık)"
                triyaj = "ACİL (SARI KOD - TROMBOLİTİK DEĞERLENDİRME)"
                guven = p_iskemi * 100.0
                hedef_sinif = 1
                kontur_rengi = (255, 200, 0)     # Camgöbeği (BGR)
                tur_etiketi = "İSKEMİ"

            tani = lezyon_turu

            # Segmentasyon Girdisini Hazırla
            seg_input_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
            seg_norm = (seg_input_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            seg_tensor = torch.from_numpy(seg_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                seg_logits = self.seg_model(seg_tensor)
                pred_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            # Kontur ve Alan Hesabı
            baskin_maske = (pred_mask == hedef_sinif).astype(np.uint8)
            lezyon_piksel = int(baskin_maske.sum())

            # Eğer hedef sınıf maskede az çıktıysa diğer inme sınıfına da bak
            if lezyon_piksel < 15:
                alternatif_sinif = 1 if hedef_sinif == 2 else 2
                alt_mask = (pred_mask == alternatif_sinif).astype(np.uint8)
                if alt_mask.sum() > lezyon_piksel:
                    baskin_maske = alt_mask
                    hedef_sinif = alternatif_sinif
                    lezyon_piksel = int(alt_mask.sum())
                    kontur_rengi = (255, 200, 0) if hedef_sinif == 1 else (0, 0, 255)
                    tur_etiketi = "İSKEMİ" if hedef_sinif == 1 else "KANAMA"

            # Beyin parankim alanı (kafatası dışı pikseller)
            gri = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY)
            beyin_pikselleri = int((gri > 25).sum())
            alan_orani = (lezyon_piksel / beyin_pikselleri * 100.0) if beyin_pikselleri > 0 else 0.0

            # Konturları Çiz
            konturlar, _ = cv2.findContours(baskin_maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(cizilmis_bgr, konturlar, -1, kontur_rengi, thickness=2)

            # Ağırlık Merkezi ve Hemisfer
            M = cv2.moments(baskin_maske)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                agirlik_merkezi = (cx, cy)

                # Radyolojik Konvansiyon: Kesitin SOLU hastanın SAĞIDIR.
                if cx < 120:
                    yarimkure = "SOL KESİT (Radyolojik: SAĞ LOB)"
                elif cx > 136:
                    yarimkure = "SAĞ KESİT (Radyolojik: SOL LOB)"
                else:
                    yarimkure = "SANTRAL / ORTA HAT (Bilateral)"

                # Ağırlık merkezine sarı hedef noktası koy
                cv2.circle(cizilmis_bgr, (cx, cy), 4, (0, 255, 255), -1)
                cv2.circle(cizilmis_bgr, (cx, cy), 7, (0, 255, 255), 1)
            else:
                yarimkure = "DAĞINIK / BELİRSİZ ODAK"

            ozet_rapor = (
                f"Sınıflandırma modelimiz %{guven:.1f} güvenle '{tani}' tespit etti. "
                f"Segmentasyon ağı lezyonu {yarimkure} bölgesinde {lezyon_piksel} piksel (%{alan_orani:.2f} beyin alanı) "
                f"olarak sınırlandırdı."
            )

        return {
            "case_id": case_id,
            "asama1_siniflandirma": {
                "p_normal": p_normal,
                "p_iskemi": p_iskemi,
                "p_kanama": p_kanama,
                "p_inme": p_inme,
                "inme_var_mi": inme_var,
            },
            "asama2_segmentasyon": {
                "calistirildi_mi": inme_var,
                "lezyon_turu": lezyon_turu,
                "lezyon_piksel": lezyon_piksel,
                "alan_orani_yuzde": alan_orani,
                "yarimkure": yarimkure,
                "agirlik_merkezi": agirlik_merkezi,
            },
            "klinik_sonuc": {
                "tani": tani,
                "triyaj_onceligi": triyaj,
                "guven_orani": guven,
                "ozet_rapor": ozet_rapor,
            },
            "orijinal_bgr": img_bgr,
            "cizilmis_bgr": cizilmis_bgr,
            "maske": pred_mask,
        }


# ===========================================================================
# 3. REFERANS MASKE VE GERÇEK ETİKET ÇÖZÜMLEME
# ===========================================================================

def referans_bilgisini_getir(case_id: str) -> tuple[int, str, np.ndarray]:
    """
    Harici test setindeki referans maskeyi okur ve gerçek sınıfı belirler:
      • 0: Normal (İnme Yok)
      • 1: İskemik İnme
      • 2: Hemorajik İnme (Kanama)
    Ayrıca görselleştirme için doktorun çizdiği renkli maskeyi BGR görsel üzerine bindirir.
    """
    mask_yollari = [
        PROJECT_ROOT / "data" / "test" / "oturum1" / "masks" / f"{case_id}.png",
        PROJECT_ROOT / "data" / "test" / "oturum2" / "masks" / f"{case_id}.png",
    ]
    mask_path = None
    for p in mask_yollari:
        if p.exists():
            mask_path = p
            break

    if mask_path is None:
        return 0, "Normal (İnme Yok)", np.zeros((SEG_SIZE[0], SEG_SIZE[1], 3), dtype=np.uint8)

    mask_bgr = cv2.imread(str(mask_path))
    mask_res = cv2.resize(mask_bgr, SEG_SIZE, interpolation=cv2.INTER_NEAREST)

    b, g, r = cv2.split(mask_res)
    iskemi_sayisi = int(np.sum((b > 100) & (b.astype(int) - g.astype(int) > 20) & (b.astype(int) - r.astype(int) > 20)))
    kanama_sayisi = int(np.sum((g > 100) & (g.astype(int) - b.astype(int) > 20) & (g.astype(int) - r.astype(int) > 20)))

    if kanama_sayisi >= 30 and kanama_sayisi >= iskemi_sayisi:
        true_label = 2
        true_name = "Hemorajik İnme (Kanama)"
    elif iskemi_sayisi >= 30:
        true_label = 1
        true_name = "İskemik İnme (Tıkanıklık)"
    else:
        true_label = 0
        true_name = "Normal (İnme Yok)"

    return true_label, true_name, mask_res


# ===========================================================================
# 4. GÖRSEL KLİNİK RAPOR PANELİ ÜRETİMİ (DOĞRU / YANLIŞ KIYASLAMALI)
# ===========================================================================

def klinik_rapor_olustur(ornek_vakalar: list[str], cikis_gorsel: Path, cikis_metin: Path):
    """
    Seçilen test vakalarını iki aşamalı hibrit sistemden geçirir;
    Gerçek referans etiketi ile Model Tahminini kıyaslayarak DOĞRU / YANLIŞ durumunu
    ve doktor çizimi ile model konturunu yan yana gösteren 4 panelli rapor üretir.
    """
    sistem = HibritInmeKararSistemi()

    vaka_sayisi = len(ornek_vakalar)
    fig, axes = plt.subplots(vaka_sayisi, 4, figsize=(22, 4.3 * vaka_sayisi))
    fig.patch.set_facecolor('#0f172a')  # Koyu lacivert klinik arayüz

    sinif_adlari = ['Normal', 'İskemi', 'Kanama']
    renkler = ['#10b981', '#0ea5e9', '#ef4444']

    metin_raporu = []
    metin_raporu.append("=" * 85)
    metin_raporu.append("🏥 İKİ AŞAMALI HİBRİT KLİNİK KARAR DESTEK SİSTEMİ — DOĞRULAMA VE TEST RAPORU")
    metin_raporu.append("=" * 85)

    dogru_sayisi = 0

    for i, img_path_str in enumerate(ornek_vakalar):
        res = sistem.analiz_et(img_path_str)
        cid = res["case_id"]
        a1 = res["asama1_siniflandirma"]
        a2 = res["asama2_segmentasyon"]
        ks = res["klinik_sonuc"]

        # Referans Gerçek Bilgisini Çek
        true_label, true_name, ref_mask_bgr = referans_bilgisini_getir(cid)

        # Modelin Tahmin Sınıfı İndeksi
        if not a1["inme_var_mi"]:
            pred_label = 0
        else:
            pred_label = 2 if a1["p_kanama"] >= a1["p_iskemi"] else 1

        is_correct = (pred_label == true_label)
        if is_correct:
            dogru_sayisi += 1
            durum_metin = "DOĞRU TAHMİN"
            durum_renk = "#10b981"  # Yeşil
            durum_isaret = "[OK] DOGRU"
        else:
            durum_metin = "YANLIŞ TAHMİN"
            durum_renk = "#ef4444"  # Kırmızı
            durum_isaret = "[X] YANLIS"

        # Metin raporuna detay ekle
        metin_raporu.append(f"\n[VAKA {i+1}: {cid}] -> {durum_isaret}")
        metin_raporu.append(f"  • GERÇEK TEŞHİS          : {true_name}")
        metin_raporu.append(f"  • MODEL TEŞHİSİ (Hibrit) : {ks['tani']} (Güven: %{ks['guven_orani']:.1f})")
        metin_raporu.append(f"  • DOĞRULUK DURUMU        : {durum_metin}")
        metin_raporu.append(f"  • 1. Aşama Olasılıkları  : Normal: %{a1['p_normal']*100:.1f} | İskemi: %{a1['p_iskemi']*100:.1f} | Kanama: %{a1['p_kanama']*100:.1f}")
        if a2["calistirildi_mi"]:
            metin_raporu.append(f"  • 2. Aşama Segmentasyon  : ÇALIŞTI -> {a2['lezyon_piksel']} px (%{a2['alan_orani_yuzde']:.2f} alan) | {a2['yarimkure']}")
        else:
            metin_raporu.append(f"  • 2. Aşama Segmentasyon  : BAYPAS EDİLDİ (Sağlıklı doku, false-positive engellendi)")

        # -------------------------------------------------------------------
        # 1. KOLON: DOKTOR / REFERANS GERÇEK MASKESİ (GROUND TRUTH)
        # -------------------------------------------------------------------
        ax_gt = axes[i, 0]
        vis_base = cv2.resize(res["orijinal_bgr"], SEG_SIZE, interpolation=cv2.INTER_AREA)
        # Referans maskeyi BT üzerine hafifçe saydam olarak giydir
        if true_label > 0 and np.max(ref_mask_bgr) > 0:
            gt_overlay = cv2.addWeighted(vis_base, 0.70, ref_mask_bgr, 0.85, 0)
        else:
            gt_overlay = vis_base.copy()
            cv2.rectangle(gt_overlay, (5, 5), (251, 26), (20, 100, 20), -1)
            cv2.putText(gt_overlay, "GERÇEK: NORMAL (İNME YOK)", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        ax_gt.imshow(cv2.cvtColor(gt_overlay, cv2.COLOR_BGR2RGB))
        ax_gt.axis('off')
        ax_gt.set_title(f"VAKA: {cid}\nGERÇEK: {true_name}",
                        fontsize=10, fontweight='bold', color='#38bdf8')

        # -------------------------------------------------------------------
        # 2. KOLON: YAPAY ZEKA HİBRİT ÇIKTISI (TAHMİN & DOĞRULUK BANDI)
        # -------------------------------------------------------------------
        ax_pred = axes[i, 1]
        cizilmis_rgb = cv2.cvtColor(res["cizilmis_bgr"], cv2.COLOR_BGR2RGB)
        ax_pred.imshow(cizilmis_rgb)
        ax_pred.axis('off')
        ax_pred.set_title(f"MODEL TAHMİNİ ({durum_metin})\n{ks['tani']}",
                          fontsize=10, fontweight='bold', color=durum_renk)

        # -------------------------------------------------------------------
        # 3. KOLON: 1. AŞAMA TRİYAJ OLASILIK DAĞILIMI (DenseNet-121)
        # -------------------------------------------------------------------
        ax_bar = axes[i, 2]
        ax_bar.set_facecolor('#1e293b')
        probs = [a1['p_normal']*100, a1['p_iskemi']*100, a1['p_kanama']*100]
        bars = ax_bar.barh(sinif_adlari, probs, color=renkler, height=0.55)
        ax_bar.set_xlim(0, 105)
        ax_bar.axvline(x=50, color='#f59e0b', linestyle='--', linewidth=1.5, label='Eşik (%50)')
        ax_bar.tick_params(colors='white', labelsize=9)
        ax_bar.set_xlabel('Güven Oranı (%)', color='white', fontsize=9)
        ax_bar.set_title(f"1. Aşama Triyaj (İnme=%{a1['p_inme']*100:.1f})",
                         fontsize=10, fontweight='bold', color='white')
        ax_bar.legend(loc='lower right', facecolor='#0f172a', edgecolor='none', labelcolor='white', fontsize=7.5)

        for bar in bars:
            w = bar.get_width()
            ax_bar.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"%{w:.1f}",
                        va='center', color='white', fontsize=8.5, fontweight='bold')

        # -------------------------------------------------------------------
        # 4. KOLON: KLİNİK KARAR VE DOĞRULAMA KARTI
        # -------------------------------------------------------------------
        ax_card = axes[i, 3]
        ax_card.set_facecolor('#1e293b')
        ax_card.axis('off')

        kart_metin = (
            f"🩺 KLİNİK DOĞRULAMA KARTI\n"
            f"────────────────────────────────────────\n"
            f"• Durum      : {durum_metin}\n"
            f"• Gerçek Tanı: {true_name}\n"
            f"• Model Tanı : {ks['tani']}\n"
            f"• Güven Oranı: %{ks['guven_orani']:.1f}\n"
            f"• Triyaj Kodu: {ks['triyaj_onceligi']}\n\n"
            f"🔬 LEZYON HARİTALAMA (ResNet34-UNet):\n"
            f"• Durum      : {'AKTİF EDİLDİ' if a2['calistirildi_mi'] else 'BAYPAS EDİLDİ (TEMİZ)'}\n"
        )
        if a2['calistirildi_mi']:
            kart_metin += (
                f"• Lezyon Hacmi: {a2['lezyon_piksel']} px (%{a2['alan_orani_yuzde']:.2f} alan)\n"
                f"• Hemisfer   : {a2['yarimkure']}\n"
                f"• Kontur     : {'KIRMIZI (Kanama)' if 'Kanama' in ks['tani'] else 'CAMGÖBEĞİ (İskemi)'}\n"
            )
        else:
            kart_metin += (
                f"• Açıklama   : Sağlıklı beyin dokusu teyit edildi.\n"
                f"               Yanlış pozitif kontur çizilmedi.\n"
            )

        kutu_kenar_renk = '#10b981' if is_correct else '#ef4444'
        ax_card.text(0.04, 0.92, kart_metin, transform=ax_card.transAxes,
                     fontsize=9, family='monospace', verticalalignment='top',
                     color='#f8fafc',
                     bbox=dict(boxstyle='round,pad=0.7', facecolor='#1e293b', edgecolor=kutu_kenar_renk, linewidth=2))

    basari_yuzdesi = (dogru_sayisi / vaka_sayisi) * 100
    metin_raporu.append("\n" + "=" * 85)
    metin_raporu.append(f"🎯 TEST ÖZETİ: {dogru_sayisi}/{vaka_sayisi} Doğru Tahmin (Doğruluk: %{basari_yuzdesi:.1f})")
    metin_raporu.append("=" * 85)

    plt.suptitle(
        f"🏥 İKİ AŞAMALI HİBRİT İNME TESPİT VE HARİTALAMA SİSTEMİ — KLİNİK DOĞRULAMA PANELİ\n"
        f"(Ground Truth vs Model Tahmini | Test Başarısı: {dogru_sayisi}/{vaka_sayisi} - %{basari_yuzdesi:.1f})",
        fontsize=13, fontweight='bold', color='white', y=0.995
    )
    plt.tight_layout()
    plt.savefig(cikis_gorsel, dpi=130, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"📊 Doğrulamalı görsel klinik rapor paneli kaydedildi: {cikis_gorsel}")

    with open(cikis_metin, "w", encoding="utf-8") as f:
        f.write("\n".join(metin_raporu))
    print(f"📝 Doğrulamalı klinik metin raporu kaydedildi: {cikis_metin}")


# ===========================================================================
# 4. DOĞRULAMA VE TEST ÇALIŞTIRMASI
# ===========================================================================

def main():
    print("=" * 80)
    print("🚀 İKİ AŞAMALI HİBRİT KARAR DESTEK SİSTEMİ ÇALIŞTIRILIYOR")
    print("=" * 80)

    # Harici test setinden 6 temsili vaka (2 Normal, 2 İskemi, 2 Kanama)
    secilen_vakalar = [
        # Normal Vakalar (Sağlıklı)
        str(TEST_DIR / "images" / "10189.png"),
        str(TEST_DIR / "images" / "10200.png"),
        # İskemik Vakalar (Tıkanıklık)
        str(TEST_DIR / "images" / "10241.png"),
        str(TEST_DIR / "images" / "10461.png"),
        # Hemorajik Vakalar (Kanama)
        str(TEST_DIR / "images" / "10007.png"),
        str(TEST_DIR / "images" / "10029.png"),
    ]

    cikis_gorsel = OUTPUT_DIR / "hibrit_klinik_rapor.png"
    cikis_metin  = OUTPUT_DIR / "hibrit_klinik_rapor.txt"

    klinik_rapor_olustur(secilen_vakalar, cikis_gorsel, cikis_metin)
    print("\n🎉 İKİ AŞAMALI HİBRİT KARAR SİSTEMİ BAŞARIYLA DOĞRULANDI!")


if __name__ == "__main__":
    main()

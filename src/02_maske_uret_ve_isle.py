"""
==============================================================================
FAZ 2 — Maske Üretimi ve Görüntü Ön İşleme
Dosya  : src/02_maske_uret_ve_isle.py
Referans: PROJECT_RULES.md §4-5
==============================================================================

ÇALIŞMA MODları
───────────────
1) Doğrulama modu (önce bunu çalıştır, onaylandıktan sonra tam moda geç):
     python src/02_maske_uret_ve_isle.py --mod dogrula

   → Her sınıftan 5'er örnek için:
       [Orijinal BT | Overlay | diff>15 maskesi | Morfoloji sonrası maske]
     şeklinde 4 sütunlu görsel üretir ve outputs/faz2_dogrulama.png kaydeder.
   → Yeşil kontür şişirmesi kontrolü için diff öncesi/sonrası maskeler yan yana gösterilir.
   → Hiçbir şeyi data/processed/ içine YAZMAZ.

2) Tam işleme modu (doğrulama onaylandıktan sonra):
     python src/02_maske_uret_ve_isle.py --mod isle

   → Tüm veriyi işleyip data/processed/images/ ve data/processed/masks/ içine yazar.
   → inme_yok için seed=42 ile 500 görüntü seçer; listeleri txt'e yazar.
   → İlerlemeyi her 100 dosyada bir konsola raporlar.

PROJE KURALLARI (PROJECT_RULES.md §4-5)
────────────────────────────────────────
 ✔ Veri sızıntısı yasağı: overlays/ → asla X girdisi olmayacak
 ✔ inme_yok → seed=42 ile 500 örnek (normal_secilen.txt + normal_fp_test.txt)
 ✔ Prefix: iskemi_*, kanama_*, normal_*
 ✔ Maske etiketleri: 0=arka plan, 1=iskemi, 2=kanama
 ✔ Görüntü resize: INTER_AREA | Maske resize: INTER_NEAREST (asla değiştirme!)
 ✔ GaussianBlur(3,3) + CLAHE → sadece görüntüye, maskeye asla
 ✔ Overlay sınır kontrolü: kırmızı baskın filtresi (yeşil kontür şişirmesi)
"""

import argparse
import random
import sys
from pathlib import Path

import cv2               # Görüntü işleme: piksel matrisleri (H,W,C) numpy dizisi
import matplotlib
matplotlib.use("Agg")    # GUI olmadan dosyaya kaydet (plt.show() ekran açmaz)
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 0. Sabitler ve Yollar
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW       = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT    = PROJECT_ROOT / "outputs"

# İşlenmiş veri çıktı klasörleri
PROC_IMAGES = PROCESSED / "images"
PROC_MASKS  = PROCESSED / "masks"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Ham veri klasörleri
ISKEMI_IMG  = RAW / "iskemi"  / "images"
ISKEMI_OVR  = RAW / "iskemi"  / "overlays"
KANAMA_IMG  = RAW / "kanama"  / "images"
KANAMA_OVR  = RAW / "kanama"  / "overlays"
INME_YOK    = RAW / "inme_yok"

# Sınıf etiketleri (PROJECT_RULES.md §4)
SINIF_ARKA_PLAN = 0
SINIF_ISKEMI    = 1
SINIF_KANAMA    = 2

# inme_yok alt küme boyutu
NORMAL_LIMIT    = 500
NORMAL_SEED     = 42

# Hedef görüntü boyutu (piksel)
HEDEF_BOYUT = (256, 256)   # (genişlik, yükseklik) — cv2.resize formatı


# ===========================================================================
# YARDIMCI: Dosya listeleme
# ===========================================================================

def png_listesi(klasor: Path) -> list[Path]:
    """Klasördeki tüm .png dosyalarını sıralı döndürür."""
    if not klasor.exists():
        print(f"  [HATA] Klasör bulunamadı: {klasor}")
        return []
    return sorted(klasor.glob("*.png"))


def goruntu_oku(yol: Path) -> np.ndarray | None:
    """
    cv2.imread → (H, W, C) uint8 BGR numpy dizisi döndürür.
    H=yükseklik (satır sayısı), W=genişlik (sütun sayısı), C=kanal sayısı.
    Dosya bozuksa veya yoksa None döner.
    """
    img = cv2.imread(str(yol))
    if img is None:
        print(f"  [HATA] Okunamadı: {yol.name}")
    return img


# ===========================================================================
# ÇEKIRDEK: Overlay → Saf Maske Dönüşümü
# ===========================================================================

def overlay_den_maske_uret(
    overlay: np.ndarray,
    sinif_etiketi: int,
    diff_esigi: int = 15,
    kirmizi_farki: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    overlay_den_maske_uret — BGR overlay görüntüsünden tek kanallı sınıf maskesi üretir.

    Adım 1 — Renk kanalı ayrıştırma:
      overlay görüntüsü cv2.split() ile B, G, R kanallarına ayrılır.
      Gri piksellerde B ≈ G ≈ R, lezyon piksellerinde R >> G veya R >> B.

    Adım 2 — diff filtresi:
      diff = max(|R-G|, |R-B|)
      diff > diff_esigi → renk var (lezyon adayı)
      Bu adım hem kırmızı hem eflatun/mor tonu yakalar.

    Adım 3 — Kırmızı baskınlık filtresi (yeşil kontür şişirmesi önlemi):
      Overlay'in ince yeşil dış kontürü diff > 15 koşulunu geçebilir çünkü
      yeşil piksel de gri değildir (G > R, G > B).
      Bu sahte pozitifi elemek için ek koşul:
        R - G > kirmizi_farki  VE  R - B > kirmizi_farki
      Yani yalnızca gerçekten kırmızı baskın pikseller tutulur.
      Yeşil konturda G yüksek, R düşük olduğu için bu koşulu geçemez → elenir.

    Adım 4 — Morfolojik kapatma (MORPH_CLOSE):
      Küçük bir kapatma operasyonu lezyon bölgesindeki 1-2 piksellik iç boşlukları
      kapatır. Dilation → Erosion sırası: önce genişlet, sonra daralt.
      Kernel boyutu: 3×3 (küçük tut, fazla şişirme yapma).

    Adım 5 — Sınıf etiketi atama:
      binary_mask (0 veya 1) → sinif_etiketi * binary_mask
      Sonuç: 0=arka plan, 1=iskemi veya 2=kanama

    Parametreler:
      overlay      : BGR numpy array (H, W, 3), uint8
      sinif_etiketi: 1 veya 2
      diff_esigi   : renk eşiği (varsayılan 15)
      kirmizi_farki: kırmızı baskınlık eşiği (varsayılan 20)

    Döner:
      (maske_oncesi, maske_sonrasi, sinifli_maske)
      maske_oncesi : diff > eşik maskesi (morfoloji öncesi, uint8 0/255)
      maske_sonrasi: morfoloji sonrası maske (uint8 0/255)
      sinifli_maske: sınıf etiketli tek kanallı maske (uint8 0/sinif)
    """
    # Adım 1: Kanal ayrıştırma
    # cv2.split → her kanalı ayrı (H,W) dizisine böler
    b, g, r = cv2.split(overlay)

    # Adım 2: diff filtresi
    # np.abs(r - g) → R ve G kanalı farkının mutlak değeri, her piksel için
    # np.maximum → eleman bazında iki dizinin büyüğünü seçer
    r_int = r.astype(np.int16)   # int16: çıkarma işleminde taşma önlenir (uint8: 0-255)
    g_int = g.astype(np.int16)
    b_int = b.astype(np.int16)

    diff = np.maximum(
        np.abs(r_int - g_int),   # Kırmızı - Yeşil farkı
        np.abs(r_int - b_int),   # Kırmızı - Mavi farkı
    )
    maske_diff = (diff > diff_esigi).astype(np.uint8)  # True → 1, False → 0

    # Adım 3: Kırmızı baskınlık filtresi (yeşil kontür şişirmesi önlemi)
    # Yeşil konturda: G yüksek, R düşük → R - G < 0 → bu koşulu geçemez ✓
    # Kırmızı lezyonda: R yüksek, G ve B düşük → koşulu geçer ✓
    kirmizi_baskın = (
        ((r_int - g_int) > kirmizi_farki) &
        ((r_int - b_int) > kirmizi_farki)
    ).astype(np.uint8)

    # diff filtresi VE kırmızı baskınlık filtresi birlikte uygulanır
    maske_oncesi = (maske_diff & kirmizi_baskın).astype(np.uint8)
    # Görselleştirme için 0/1 → 0/255'e çevir
    maske_oncesi_viz = maske_oncesi * 255

    # Adım 4: Morfolojik kapatma
    # kernel: 3×3 kare yapısal element (tüm pikseller 1)
    # MORPH_CLOSE = Dilation ardından Erosion
    #   Dilation: her pikseli komşularıyla genişletir → küçük boşlukları doldurur
    #   Erosion : genişlemiş maskeyi daraltır → şekli korur ama boşuklar kapanmış olur
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    maske_sonrasi = cv2.morphologyEx(
        maske_oncesi, cv2.MORPH_CLOSE, kernel, iterations=1
    )
    maske_sonrasi_viz = maske_sonrasi * 255  # Görsel için 0/255

    # Adım 5: Sınıf etiketi
    # maske_sonrasi: 0 veya 1  →  sinif_etiketi * maske_sonrasi: 0 veya sinif_etiketi
    sinifli_maske = (maske_sonrasi * sinif_etiketi).astype(np.uint8)

    return maske_oncesi_viz, maske_sonrasi_viz, sinifli_maske


# ===========================================================================
# ÇEKIRDEK: Görüntü Ön İşleme (sadece ham BT'ye, maskeye asla!)
# ===========================================================================

def goruntu_on_isle(img: np.ndarray) -> np.ndarray:
    """
    Beyin BT görüntüsüne ön işleme pipeline'ı uygular.
    Bu fonksiyon YALNIZCA girdi görüntüsüne çağrılır, maskeye asla çağrılmaz.

    Adım 1 — GaussianBlur(kernel=(3,3), sigmaX=0):
      Görüntüyü Gauss çekirdeğiyle evrişir (konvolüsyon).
      Matematiksel: img_blur[x,y] = Σ G(i,j) * img[x+i, y+j]
        G(i,j) = (1/2πσ²) * e^(-(i²+j²)/2σ²)   (Gauss ağırlık matrisi)
      Etki: Yüksek frekanslı gürültü (salt & pepper, sensör gürültüsü) azalır.
      sigmaX=0 → kernel boyutundan (3,3) otomatik sigma hesaplanır ≈ 0.85

    Adım 2 — CLAHE (Contrast Limited Adaptive Histogram Equalization):
      Görüntüyü tileGridSize=(8,8) → 8x8 = 64 küçük bloğa böler.
      Her blok için ayrı histogram eşitleme yapar.
      clipLimit=2.0 → hiçbir bölgenin yoğunluk dağılımı bu sınırı aşamaz,
      aşan ağırlık eşit dağıtılır (kontrast sınırlandırma).
      Etki: Beyin BT'deki düşük kontrastlı yumuşak doku sınırları belirginleşir.
      Not: CLAHE tek kanallı (gri) görüntüde çalışır → Luma kanalına uygula.

    Adım 3 — Resize 256×256 (INTER_AREA):
      INTER_AREA = Alan örnekleme interpolasyonu (küçültmede en doğru)
      Küçültme: her hedef pikselin karşılık geldiği kaynak piksel bölgesini
                ağırlıklı ortalar → detay kaybını ve aliasing'i azaltır.

    Parametreler:
      img : BGR numpy array (H, W, 3) uint8

    Döner:
      işlenmiş BGR görüntü (256, 256, 3) uint8
    """
    # Adım 1: Gauss bulanıklaştırma
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)

    # Adım 2: CLAHE — BGR'yi LAB renk uzayına çevir, L kanalına uygula
    # LAB: L=aydınlık, A=kırmızı-yeşil, B=sarı-mavi eksenleri
    # Yalnızca L (Luminance) kanalına CLAHE uygulamak renk bilgisini korur
    img_lab  = cv2.cvtColor(img_blur, cv2.COLOR_BGR2LAB)
    l, a, b_ = cv2.split(img_lab)                        # 3 kanalı ayır

    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)                             # Sadece L kanalına uygula

    img_lab_clahe = cv2.merge([l_clahe, a, b_])          # Kanalları birleştir
    img_son       = cv2.cvtColor(img_lab_clahe, cv2.COLOR_LAB2BGR)  # BGR'ye geri dön

    # Adım 3: 256×256 resize (INTER_AREA)
    img_resized = cv2.resize(img_son, HEDEF_BOYUT, interpolation=cv2.INTER_AREA)

    return img_resized


def maske_resize(maske: np.ndarray) -> np.ndarray:
    """
    Maskeyi 256×256'ya yeniden boyutlandırır.

    KRİTİK: INTER_NEAREST kullanılır — başka interpolasyon KESİNLİKLE KULLANILMAZ.
    Neden: INTER_LINEAR veya INTER_CUBIC, sınır piksellerinde 0 ile 1 (veya 2)
    arasında ara değer (örn. 0.5, 1.3) üretir.
    Bu değerler torch.long'a dönüştürülünce yanlış sınıflara yuvarlanır
    ve eğitim kaybı (loss) patlar veya model hiç öğrenemez.

    INTER_NEAREST: Her hedef piksel en yakın kaynak piksel değerini olduğu gibi alır.
    Sınır kesinlikle korunur: 0 → 0, 1 → 1, 2 → 2.
    """
    return cv2.resize(maske, HEDEF_BOYUT, interpolation=cv2.INTER_NEAREST)


# ===========================================================================
# MOD 1 — DOĞRULAMA: 5 Örnek Görsel
# ===========================================================================

def dogrulama_gorseli_uret(limit: int = 5) -> None:
    """
    Her sınıftan 'limit' örnek için 4 sütunlu karşılaştırma görseli üretir:
      [Orijinal BT | Overlay | diff+kırmızı filtresi öncesi | Morfoloji sonrası]

    Bu görsel iki soruyu yanıtlamak için kullanılır:
      1. Maske lezyon bölgesini doğru yakalıyor mu?
      2. Yeşil kontür şişirmesi var mı? (sütun 3 vs 4 karşılaştır)

    Hiçbir dosya data/processed/ içine yazılmaz.
    """
    print("\n" + "=" * 65)
    print("DOĞRULAMA MODU — Her sınıftan 5 örnek görsel üretiliyor")
    print("=" * 65)

    kategoriler = [
        {
            "ad"         : "iskemi",
            "baslik"     : "İskemik İnme",
            "img_klasor" : ISKEMI_IMG,
            "ovr_klasor" : ISKEMI_OVR,
            "sinif"      : SINIF_ISKEMI,
            "renk_etiket": "Maske: Beyaz=İskemi (sınıf 1)",
        },
        {
            "ad"         : "kanama",
            "baslik"     : "Hemorajik İnme",
            "img_klasor" : KANAMA_IMG,
            "ovr_klasor" : KANAMA_OVR,
            "sinif"      : SINIF_KANAMA,
            "renk_etiket": "Maske: Beyaz=Kanama (sınıf 2)",
        },
    ]

    # Tüm satırları tek figürde birleştir: her kategori 'limit' satır, 4 sütun
    # Toplam satır: 2 kategori × limit örnek
    toplam_satir = len(kategoriler) * limit
    fig, eksenler = plt.subplots(
        toplam_satir, 4,
        figsize=(18, 4 * toplam_satir),
    )
    fig.suptitle(
        "FAZ 2 DOĞRULAMA — Orijinal BT | Overlay | diff Maskesi | Morfoloji Sonrası",
        fontsize=13, fontweight="bold", y=1.002,
    )

    satir = 0  # Genel satır sayacı

    for kat in kategoriler:
        img_dosyalar = png_listesi(kat["img_klasor"])[:limit]
        print(f"\n  [{kat['baslik'].upper()}] — {len(img_dosyalar)} örnek işleniyor...")

        for i, img_yol in enumerate(img_dosyalar):
            ovr_yol = kat["ovr_klasor"] / img_yol.name

            # Orijinal BT oku
            img = goruntu_oku(img_yol)
            if img is None:
                satir += 1
                continue

            # Overlay oku
            ovr = goruntu_oku(ovr_yol) if ovr_yol.exists() else None
            if ovr is None:
                print(f"    ⚠️  Overlay bulunamadı: {img_yol.name}")
                satir += 1
                continue

            # Maske üret (diff öncesi ve morfoloji sonrası)
            maske_oncesi, maske_sonrasi, sinifli = overlay_den_maske_uret(
                ovr, kat["sinif"]
            )

            # Lezyon piksel sayısını raporla
            lezyon_piksel = int((sinifli > 0).sum())
            toplam_piksel = sinifli.size
            oran = 100 * lezyon_piksel / toplam_piksel
            print(
                f"    {img_yol.name:<15} → Lezyon: {lezyon_piksel:>6} piksel "
                f"(%{oran:.2f})"
            )

            # BGR → RGB (Matplotlib için: OpenCV B↔R yer değiştirir)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ovr_rgb = cv2.cvtColor(ovr, cv2.COLOR_BGR2RGB)

            baslik_prefix = f"{kat['baslik']} | {img_yol.name}"

            # Sütun 1: Orijinal BT
            eksenler[satir][0].imshow(img_rgb, cmap="gray")
            eksenler[satir][0].set_title(f"Orijinal BT\n{img_yol.name}", fontsize=8)
            eksenler[satir][0].axis("off")

            # Sütun 2: Overlay (doktor çizimi)
            eksenler[satir][1].imshow(ovr_rgb)
            eksenler[satir][1].set_title("Overlay (Doktor)", fontsize=8)
            eksenler[satir][1].axis("off")

            # Sütun 3: diff + kırmızı filtresi maskesi (morfoloji öncesi)
            # Beyaz pikseller = diff>15 VE kırmızı baskın koşulunu geçen pikseller
            eksenler[satir][2].imshow(maske_oncesi, cmap="gray", vmin=0, vmax=255)
            eksenler[satir][2].set_title(
                f"diff+kırmızı filtresi\n(morfoloji öncesi)", fontsize=8
            )
            eksenler[satir][2].axis("off")

            # Sütun 4: Morfoloji sonrası nihai maske
            # Boşluklar kapanmış, küçük gürültü temizlenmiş olmalı
            eksenler[satir][3].imshow(maske_sonrasi, cmap="gray", vmin=0, vmax=255)
            eksenler[satir][3].set_title(
                f"Morfoloji sonrası\n({kat['renk_etiket']})", fontsize=8
            )
            eksenler[satir][3].axis("off")

            satir += 1

    plt.tight_layout()
    cikti_yol = OUTPUT / "faz2_dogrulama.png"
    plt.savefig(str(cikti_yol), dpi=90, bbox_inches="tight")
    print(f"\n  💾  Doğrulama görseli kaydedildi: {cikti_yol}")
    print(
        "\n  ℹ️   KONTROL EDİLECEKLER:\n"
        "       1. Sütun 2 (overlay) ile Sütun 4 (maske) karşılaştır —\n"
        "          lezyon renk bölgesi tamamen beyaza dönmüş mü?\n"
        "       2. Sütun 3 ile Sütun 4 karşılaştır —\n"
        "          morfoloji sonrası maske şişmiş mi, küçülmüş mü?\n"
        "       3. Lezyon dışı gri beyin dokusu siyah kalmalı (gürültü=0).\n"
        "\n  Görünüm beklendiği gibiyse: python src/02_maske_uret_ve_isle.py --mod isle"
    )


# ===========================================================================
# MOD 2 — TAM İŞLEME: Tüm Veri
# ===========================================================================

def tek_cift_isle(
    img_yol: Path,
    ovr_yol: Path | None,
    sinif_etiketi: int,
    prefix: str,
) -> bool:
    """
    Tek bir (görüntü, overlay) çiftini işleyip data/processed/ içine kaydeder.

    img_yol      : Ham BT görüntüsü yolu
    ovr_yol      : Overlay yolu (None ise siyah maske üretilir)
    sinif_etiketi: 0, 1 veya 2
    prefix       : "iskemi_", "kanama_" veya "normal_"

    Döner: True (başarı) veya False (hata)
    """
    # 1) Ham BT oku
    img = goruntu_oku(img_yol)
    if img is None:
        return False

    # 2) Görüntü ön işleme + resize (INTER_AREA)
    img_islenmis = goruntu_on_isle(img)

    # 3) Maske üret
    if ovr_yol is not None and ovr_yol.exists():
        ovr = goruntu_oku(ovr_yol)
        if ovr is None:
            return False
        _, _, maske = overlay_den_maske_uret(ovr, sinif_etiketi)
    else:
        # inme_yok için: tamamen siyah (0) maske (256×256)
        # np.zeros → her piksel 0 (arka plan sınıfı)
        maske = np.zeros(HEDEF_BOYUT[::-1], dtype=np.uint8)  # (256,256), H×W

    # 4) Maske resize (INTER_NEAREST — sınıf değerlerini bozmaması için)
    maske_resized = maske_resize(maske)

    # Maske sınır kontrolü: yalnızca 0, 1, 2 değerlerine izin ver
    benzersiz_degerler = set(np.unique(maske_resized))
    izin_verilen       = {0, 1, 2}
    if not benzersiz_degerler.issubset(izin_verilen):
        print(f"  [UYARI] Beklenmedik maske değeri: {benzersiz_degerler} — {img_yol.name}")

    # 5) Kaydet
    # Dosya adı: prefix + orijinal dosya adı (çakışma önlemi)
    yeni_ad    = f"{prefix}{img_yol.name}"
    img_cikti  = PROC_IMAGES / yeni_ad
    mask_cikti = PROC_MASKS  / yeni_ad

    # cv2.imwrite → numpy diziyi PNG dosyasına yazar
    # Görüntü: (256,256,3) BGR uint8
    # Maske  : (256,256) uint8 — tek kanallı, piksel değerleri 0/1/2
    basarili_img  = cv2.imwrite(str(img_cikti),  img_islenmis)
    basarili_mask = cv2.imwrite(str(mask_cikti), maske_resized)

    if not (basarili_img and basarili_mask):
        print(f"  [HATA] Kayıt başarısız: {yeni_ad}")
        return False

    return True


def tam_isle() -> None:
    """
    Tüm veri setini işleyip data/processed/ içine kaydeder.

    Sıra:
      1) inme_yok: seed=42 ile 500 rastgele seçim → listeleri txt'e yaz
      2) iskemi  : tüm 1130 çift
      3) kanama  : tüm 1093 çift
      4) normal  : seçilen 500 görüntü

    İlerleme her 100 dosyada bir konsola raporlanır.
    """
    print("\n" + "=" * 65)
    print("TAM İŞLEME MODU — Tüm veri seti işleniyor...")
    print("=" * 65)

    # Çıktı klasörlerini oluştur
    PROC_IMAGES.mkdir(parents=True, exist_ok=True)
    PROC_MASKS.mkdir(parents=True, exist_ok=True)

    toplam_basarili = 0
    toplam_hata     = 0

    # -----------------------------------------------------------------------
    # ADIM 1: inme_yok — seed=42 ile 500 görüntü seçimi
    # -----------------------------------------------------------------------
    print("\n  [ADIM 1/3] inme_yok alt küme seçimi (seed=42, N=500)")

    tum_normal = png_listesi(INME_YOK)
    print(f"    Toplam inme_yok dosyası: {len(tum_normal)}")

    rng = random.Random(NORMAL_SEED)   # Seed sabitle → tekrar üretilebilir seçim
    secilen_normal  = sorted(rng.sample(tum_normal, NORMAL_LIMIT))
    fp_test_normal  = sorted(set(tum_normal) - set(secilen_normal))

    # Listeleri txt dosyasına kaydet
    secilen_txt = PROCESSED / "normal_secilen.txt"
    fp_txt      = PROCESSED / "normal_fp_test.txt"

    secilen_txt.write_text(
        "\n".join(str(p) for p in secilen_normal), encoding="utf-8"
    )
    fp_txt.write_text(
        "\n".join(str(p) for p in fp_test_normal), encoding="utf-8"
    )
    print(f"    ✅ {len(secilen_normal)} görüntü seçildi → {secilen_txt.name}")
    print(f"    📋 {len(fp_test_normal)} görüntü FP test havuzuna → {fp_txt.name}")

    # -----------------------------------------------------------------------
    # ADIM 2: iskemi işleme
    # -----------------------------------------------------------------------
    print(f"\n  [ADIM 2/3] İskemi işleniyor ({len(png_listesi(ISKEMI_IMG))} çift)...")
    iskemi_dosyalar = png_listesi(ISKEMI_IMG)
    b, h = 0, 0  # başarı, hata sayaçları

    for i, img_yol in enumerate(iskemi_dosyalar):
        ovr_yol = ISKEMI_OVR / img_yol.name
        ok = tek_cift_isle(img_yol, ovr_yol, SINIF_ISKEMI, "iskemi_")
        if ok:
            b += 1
        else:
            h += 1
        if (i + 1) % 100 == 0 or (i + 1) == len(iskemi_dosyalar):
            print(f"    ... {i+1}/{len(iskemi_dosyalar)} ✅{b} ❌{h}")

    toplam_basarili += b
    toplam_hata     += h

    # -----------------------------------------------------------------------
    # ADIM 3: kanama işleme
    # -----------------------------------------------------------------------
    print(f"\n  [ADIM 3/3] Kanama işleniyor ({len(png_listesi(KANAMA_IMG))} çift)...")
    kanama_dosyalar = png_listesi(KANAMA_IMG)
    b, h = 0, 0

    for i, img_yol in enumerate(kanama_dosyalar):
        ovr_yol = KANAMA_OVR / img_yol.name
        ok = tek_cift_isle(img_yol, ovr_yol, SINIF_KANAMA, "kanama_")
        if ok:
            b += 1
        else:
            h += 1
        if (i + 1) % 100 == 0 or (i + 1) == len(kanama_dosyalar):
            print(f"    ... {i+1}/{len(kanama_dosyalar)} ✅{b} ❌{h}")

    toplam_basarili += b
    toplam_hata     += h

    # -----------------------------------------------------------------------
    # ADIM 4: normal (seçilen 500) işleme
    # -----------------------------------------------------------------------
    print(f"\n  [ADIM 4/4] Normal işleniyor ({len(secilen_normal)} görüntü)...")
    b, h = 0, 0

    for i, img_yol in enumerate(secilen_normal):
        # inme_yok için overlay yok → siyah maske üretilecek (ovr_yol=None)
        ok = tek_cift_isle(img_yol, None, SINIF_ARKA_PLAN, "normal_")
        if ok:
            b += 1
        else:
            h += 1
        if (i + 1) % 100 == 0 or (i + 1) == len(secilen_normal):
            print(f"    ... {i+1}/{len(secilen_normal)} ✅{b} ❌{h}")

    toplam_basarili += b
    toplam_hata     += h

    # -----------------------------------------------------------------------
    # ÖZET
    # -----------------------------------------------------------------------
    islem_sonrasi_img  = len(list(PROC_IMAGES.glob("*.png")))
    islem_sonrasi_mask = len(list(PROC_MASKS.glob("*.png")))

    print("\n" + "=" * 65)
    print("TAM İŞLEME ÖZET")
    print("=" * 65)
    print(f"  ✅  Başarılı  : {toplam_basarili}")
    print(f"  ❌  Hata      : {toplam_hata}")
    print(f"  📁  data/processed/images/ → {islem_sonrasi_img} dosya")
    print(f"  📁  data/processed/masks/  → {islem_sonrasi_mask} dosya")

    if islem_sonrasi_img == islem_sonrasi_mask:
        print("  ✅  images/ ve masks/ dosya sayısı eşleşiyor.")
    else:
        print("  ⚠️  UYARI: images/ ve masks/ dosya sayısı EŞLEŞMİYOR!")

    if toplam_hata == 0:
        print("\n  🟢  FAZ 2 TAMAMLANDI — Faz 3'e geçilebilir.")
        print("      Sonraki adım: python src/03_dataset.py")
    else:
        print(f"\n  🟡  FAZ 2 TAMAMLANDI (uyarılarla) — {toplam_hata} hata var.")


# ===========================================================================
# DOĞRULAMA SONRASI EK: İşlenmiş örnekleri görselleştir
# ===========================================================================

def islenmis_ornek_goster(limit: int = 3) -> None:
    """
    data/processed/ içindeki ilk birkaç çifti görselleştirir.
    Bu fonksiyon --mod dogrula2 ile çağrılarak tam isle sonrası kontrol sağlanır.
    Görüntü: normalize edilmemiş (0-255 uint8) → direkt görüntülenebilir
    Maske: piksel değerleri 0/1/2 → 0/127/255'e ölçeklenerek görüntülenir
    """
    print("\n  Processed klasöründen örnek görseller kontrol ediliyor...")
    img_dosyalar = sorted(PROC_IMAGES.glob("iskemi_*.png"))[:limit]

    if not img_dosyalar:
        print("  [ATLA] data/processed/images/ içinde iskemi dosyası yok.")
        return

    fig, eksenler = plt.subplots(limit, 2, figsize=(10, 4 * limit))
    if limit == 1:
        eksenler = [eksenler]

    for i, img_yol in enumerate(img_dosyalar):
        mask_yol = PROC_MASKS / img_yol.name

        img  = goruntu_oku(img_yol)
        mask = goruntu_oku(mask_yol)

        if img is None or mask is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Maske piksel değerleri 0/1/2 → görselleştirme için 0/127/255 ölçekle
        # 0*127=0, 1*127=127, 2*127=254 → gri tonlamada ayırt edilebilir
        mask_viz = (mask * 127).astype(np.uint8)

        eksenler[i][0].imshow(img_rgb)
        eksenler[i][0].set_title(f"İşlenmiş: {img_yol.name}", fontsize=8)
        eksenler[i][0].axis("off")

        eksenler[i][1].imshow(mask_viz, cmap="gray", vmin=0, vmax=255)
        eksenler[i][1].set_title(
            "Maske (0=siyah, 1=gri, 2=beyaz)", fontsize=8
        )
        eksenler[i][1].axis("off")

    plt.tight_layout()
    cikti = OUTPUT / "faz2_islenmis_ornekler.png"
    plt.savefig(str(cikti), dpi=90, bbox_inches="tight")
    print(f"  💾  İşlenmiş örnek görsel kaydedildi: {cikti}")


# ===========================================================================
# ANA PROGRAM
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Faz 2 — Maske Üretimi ve Görüntü Ön İşleme"
    )
    parser.add_argument(
        "--mod",
        choices=["dogrula", "isle", "dogrula2"],
        default="dogrula",
        help=(
            "dogrula : 5 örnek görsel üret, hiçbir şey kaydetme (varsayılan)\n"
            "isle    : Tüm veriyi işle ve data/processed/ içine kaydet\n"
            "dogrula2: isle sonrası processed örnekleri görüntüle"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Doğrulama modunda kullanılacak örnek sayısı (varsayılan: 5)",
    )
    args = parser.parse_args()

    print("\n🧠 Beyin BT İnme Tespiti — FAZ 2: Maske Üretimi ve Ön İşleme")
    print(f"   Mod: {args.mod.upper()}")
    print(f"   Proje kökü: {PROJECT_ROOT}")

    if args.mod == "dogrula":
        dogrulama_gorseli_uret(limit=args.limit)

    elif args.mod == "isle":
        # Kullanıcıdan onay al
        print("\n  ⚠️  Bu mod data/processed/ klasörüne toplu yazma yapacak.")
        onay = input("  Devam etmek istiyor musun? (e/h): ").strip().lower()
        if onay == "e":
            tam_isle()
        else:
            print("  İptal edildi.")

    elif args.mod == "dogrula2":
        islenmis_ornek_goster(limit=args.limit)


if __name__ == "__main__":
    main()

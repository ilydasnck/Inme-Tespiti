"""
==============================================================================
FAZ 1 — Veri Keşfi ve Doğrulama
Dosya  : src/01_veri_inceleme.py
Referans: PROJECT_RULES.md §2 & §3
==============================================================================

Bu modül aşağıdaki görevleri yerine getirir:
  1. Her klasördeki dosya sayısını sayar.
  2. images/ ↔ overlays/ eşleşmelerini (çift yönlü) kontrol eder.
  3. Her kategoriden 1 örnek görüntünün boyut / kanal bilgisini raporlar.
  4. 5 örnek görüntüyü (ham BT + overlay) yan yana Matplotlib'de gösterir.

Kullanım:
  python src/01_veri_inceleme.py              # Normal mod (5 örnek görsel)
  python src/01_veri_inceleme.py --debug      # Sadece metin raporu, görsel yok
"""

import argparse
import sys
from pathlib import Path  # os.path.join yerine pathlib kullanıyoruz (PROJECT_RULES §1)

import cv2               # Görüntü okuma: piksel matrisini (H, W, C) numpy dizisi olarak döndürür
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 0. Proje kök dizini (bu dosyadan bir seviye yukarı)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # src/ → proje kökü

# ---------------------------------------------------------------------------
# 1. Klasör yollarını tanımla  (PROJECT_RULES §2 mimarisine uygun)
# ---------------------------------------------------------------------------
PATHS = {
    "iskemi_images"  : PROJECT_ROOT / "data" / "raw" / "iskemi"   / "images",
    "iskemi_overlays": PROJECT_ROOT / "data" / "raw" / "iskemi"   / "overlays",
    "kanama_images"  : PROJECT_ROOT / "data" / "raw" / "kanama"   / "images",
    "kanama_overlays": PROJECT_ROOT / "data" / "raw" / "kanama"   / "overlays",
    "inme_yok"       : PROJECT_ROOT / "data" / "raw" / "inme_yok",
}

# Görsel karşılaştırma çıktısı buraya kaydedilecek
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# YARDIMCI FONKSİYONLAR
# ===========================================================================

def png_listesi(klasor: Path) -> list[Path]:
    """Verilen klasördeki tüm .png dosyalarını sıralı liste olarak döndürür."""
    if not klasor.exists():
        # Klasör yoksa uyar ama programı durdurma
        print(f"  [UYARI] Klasör bulunamadı: {klasor}")
        return []
    return sorted(klasor.glob("*.png"))


def goruntu_oku(yol: Path) -> np.ndarray | None:
    """
    OpenCV ile görüntü okur ve None kontrolü yapar.
    cv2.imread → piksel matrisini (H, W, C) uint8 BGR formatında döndürür.
    H=satır sayısı (yükseklik), W=sütun sayısı (genişlik), C=kanal sayısı (3=BGR).
    """
    img = cv2.imread(str(yol))
    if img is None:
        # Dosya bozuk veya desteklenmeyen format
        print(f"  [HATA] Görüntü okunamadı: {yol.name}")
    return img


def goruntu_bilgisi(img: np.ndarray, etiket: str = "") -> dict:
    """
    Bir görüntünün boyut ve piksel değer istatistiklerini döndürür.
    img.shape → (H, W) veya (H, W, C) tuple'ı
    img.dtype → veri tipi (uint8 = 0-255 arası tam sayı)
    """
    return {
        "etiket": etiket,
        "boyut" : f"{img.shape[1]}x{img.shape[0]}",   # Genişlik x Yükseklik
        "kanal" : img.shape[2] if img.ndim == 3 else 1,
        "dtype" : str(img.dtype),
        "min"   : int(img.min()),
        "max"   : int(img.max()),
    }


# ===========================================================================
# GÖREV 1 — Dosya Sayısı ve Klasör Kontrolü
# ===========================================================================

def dosya_sayisi_raporu() -> dict[str, int]:
    """
    Her klasördeki PNG sayısını sayar ve konsola raporlar.
    Dönen sözlük: {'iskemi_images': 1130, ...}
    """
    print("\n" + "=" * 60)
    print("GÖREV 1 — Dosya Sayısı ve Klasör Kontrolü")
    print("=" * 60)

    sayilar = {}
    for ad, yol in PATHS.items():
        dosyalar = png_listesi(yol)
        sayilar[ad] = len(dosyalar)
        durum = "✅" if len(dosyalar) > 0 else "❌"
        print(f"  {durum}  {ad:<22} → {len(dosyalar):>5} PNG dosyası")

    return sayilar


# ===========================================================================
# GÖREV 2 — images/ ↔ overlays/ Eşleşme Kontrolü
# ===========================================================================

def esleme_kontrolu(kategori: str) -> tuple[int, list[str], list[str]]:
    """
    images/ ve overlays/ klasörlerindeki dosya isimlerini karşılaştırır.
    Yalnızca dosya adı karşılaştırılır (uzantı dahil).

    Döner: (eşleşen_sayı, images'da_eksik_listesi, overlays'da_eksik_listesi)
    """
    img_yolu = PATHS[f"{kategori}_images"]
    ovr_yolu = PATHS[f"{kategori}_overlays"]

    img_seti = {f.name for f in png_listesi(img_yolu)}
    ovr_seti = {f.name for f in png_listesi(ovr_yolu)}

    eslesen     = img_seti & ovr_seti          # Kesişim: her ikisinde de var
    yalniz_img  = sorted(img_seti - ovr_seti)  # images'de var, overlay'de yok
    yalniz_ovr  = sorted(ovr_seti - img_seti)  # overlay'de var, images'de yok

    return len(eslesen), yalniz_img, yalniz_ovr


def esleme_raporu() -> None:
    print("\n" + "=" * 60)
    print("GÖREV 2 — images/ ↔ overlays/ Eşleşme Kontrolü")
    print("=" * 60)

    for kategori in ["iskemi", "kanama"]:
        eslesen, eksik_img, eksik_ovr = esleme_kontrolu(kategori)
        sorun_var = len(eksik_img) > 0 or len(eksik_ovr) > 0
        ikon = "❌" if sorun_var else "✅"

        print(f"\n  [{kategori.upper()}]")
        print(f"  {ikon}  Eşleşen çift sayısı : {eslesen}")

        if eksik_img:
            print(f"  ⚠️   images'da overlay eşi yok ({len(eksik_img)} adet):")
            for f in eksik_img[:5]:  # En fazla 5 tanesini göster
                print(f"       - {f}")
        if eksik_ovr:
            print(f"  ⚠️   overlays'da image eşi yok ({len(eksik_ovr)} adet):")
            for f in eksik_ovr[:5]:
                print(f"       - {f}")
        if not sorun_var:
            print("       Tüm dosyalar birebir eşleşiyor.")


# ===========================================================================
# GÖREV 3 — Görüntü Boyut / Kanal Raporu
# ===========================================================================

def boyut_raporu() -> None:
    """
    Her kategoriden ilk 1 örnek görüntünün meta bilgisini raporlar.
    Boyut tutarsızlığı varsa uyarır.
    """
    print("\n" + "=" * 60)
    print("GÖREV 3 — Görüntü Boyut ve Kanal Bilgisi (ilk örnek)")
    print("=" * 60)

    ornekler = [
        ("iskemi_images",   "İskemi — Ham BT"),
        ("iskemi_overlays", "İskemi — Overlay"),
        ("kanama_images",   "Kanama — Ham BT"),
        ("kanama_overlays", "Kanama — Overlay"),
        ("inme_yok",        "İnme Yok — Ham BT"),
    ]

    boyutlar = []
    for anahtar, etiket in ornekler:
        dosyalar = png_listesi(PATHS[anahtar])
        if not dosyalar:
            print(f"  [ATLA] {etiket}: dosya bulunamadı.")
            continue

        img = goruntu_oku(dosyalar[0])
        if img is None:
            continue

        bilgi = goruntu_bilgisi(img, etiket)
        boyutlar.append(bilgi["boyut"])
        print(
            f"  📐  {etiket:<26} | "
            f"Boyut: {bilgi['boyut']:<10} | "
            f"Kanal: {bilgi['kanal']} | "
            f"Dtype: {bilgi['dtype']} | "
            f"[{bilgi['min']}, {bilgi['max']}]"
        )

    # Boyut tutarsızlığı kontrolü
    benzersiz = set(boyutlar)
    if len(benzersiz) > 1:
        print(f"\n  ⚠️  UYARI: Farklı görüntü boyutları tespit edildi: {benzersiz}")
        print("       Faz 2'de tüm görüntüler 256x256'ya yeniden boyutlandırılacak.")
    else:
        print(f"\n  ✅  Tüm örnek görüntüler aynı boyutta: {boyutlar[0]}")


# ===========================================================================
# GÖREV 4 — 5 Örnek Görüntü Görselleştirme (Ham BT + Overlay yan yana)
# ===========================================================================

def ornek_gorsel_ciz(limit: int = 5, kaydet: bool = True) -> None:
    """
    Her sınıftan 'limit' kadar örnek seçer ve Ham BT + Overlay görselini
    Matplotlib'de yan yana çizer.

    OpenCV BGR → RGB dönüşümü:
      cv2.COLOR_BGR2RGB → R ve B kanallarını yer değiştirir.
      Sebep: OpenCV BGR sırası kullanır, Matplotlib RGB bekler.
      Dönüşüm yapılmazsa kırmızı lezyon bölgeleri mavi görünür.
    """
    print("\n" + "=" * 60)
    print(f"GÖREV 4 — {limit} Örnek Görsel (Ham BT + Overlay Karşılaştırma)")
    print("=" * 60)

    kategoriler = [
        {
            "ad"      : "iskemi",
            "baslik"  : "İskemik İnme",
            "img_yolu": PATHS["iskemi_images"],
            "ovr_yolu": PATHS["iskemi_overlays"],
        },
        {
            "ad"      : "kanama",
            "baslik"  : "Hemorajik İnme",
            "img_yolu": PATHS["kanama_images"],
            "ovr_yolu": PATHS["kanama_overlays"],
        },
    ]

    for kat in kategoriler:
        img_dosyalar = png_listesi(kat["img_yolu"])[:limit]
        if not img_dosyalar:
            print(f"  [ATLA] {kat['baslik']}: görüntü bulunamadı.")
            continue

        n = len(img_dosyalar)
        # Her örnek için 2 sütun: Ham BT | Overlay
        # figsize: (sütun_genişliği * sütun_sayısı, satır_yüksekliği * satır_sayısı)
        fig, eksenler = plt.subplots(n, 2, figsize=(10, 4 * n))
        fig.suptitle(
            f"{kat['baslik']} — Ham BT vs. Overlay ({n} örnek)",
            fontsize=14, fontweight="bold"
        )

        # n=1 olduğunda eksenler 1-boyutlu olur, 2-boyutlu yap
        if n == 1:
            eksenler = [eksenler]

        for i, img_yol in enumerate(img_dosyalar):
            ovr_yol = kat["ovr_yolu"] / img_yol.name  # Eşleşen overlay

            # Ham BT oku
            img = goruntu_oku(img_yol)
            if img is None:
                continue

            # Overlay oku (yoksa boş siyah görüntü kullan)
            if ovr_yol.exists():
                ovr = goruntu_oku(ovr_yol)
            else:
                ovr = np.zeros_like(img)
                print(f"  ⚠️  Overlay bulunamadı: {img_yol.name}")

            # BGR → RGB dönüşümü (Matplotlib için zorunlu)
            # Bu işlem: piksel[..., 0] ↔ piksel[..., 2] yer değiştirme
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ovr_rgb = cv2.cvtColor(ovr, cv2.COLOR_BGR2RGB) if ovr is not None else None

            # Ham BT çiz
            eksenler[i][0].imshow(img_rgb, cmap="gray")
            eksenler[i][0].set_title(f"Ham BT: {img_yol.name}", fontsize=9)
            eksenler[i][0].axis("off")  # Eksenleri gizle (gereksiz piksel koordinatları)

            # Overlay çiz
            if ovr_rgb is not None:
                eksenler[i][1].imshow(ovr_rgb)
                eksenler[i][1].set_title(f"Overlay: {img_yol.name}", fontsize=9)
            eksenler[i][1].axis("off")

        plt.tight_layout()

        if kaydet:
            # Çıktıyı outputs/ klasörüne kaydet
            cikti_yol = OUTPUT_DIR / f"faz1_{kat['ad']}_ornek.png"
            plt.savefig(cikti_yol, dpi=100, bbox_inches="tight")
            print(f"  💾  Görsel kaydedildi: {cikti_yol}")

        plt.show()


# ===========================================================================
# GÖREV 5 — Özet Rapor
# ===========================================================================

def ozet_rapor(sayilar: dict[str, int]) -> None:
    """
    Tüm kontroller tamamlandıktan sonra Faz 1 geçiş kararını verir.
    """
    print("\n" + "=" * 60)
    print("ÖZET — Faz 1 Geçiş Kontrolü")
    print("=" * 60)

    iskemi_esit  = sayilar.get("iskemi_images", 0)  == sayilar.get("iskemi_overlays", 0)
    kanama_esit  = sayilar.get("kanama_images", 0)  == sayilar.get("kanama_overlays", 0)
    hepsi_dolu   = all(v > 0 for v in sayilar.values())

    print(f"  {'✅' if iskemi_esit  else '❌'}  İskemi images/overlays eşleşmesi")
    print(f"  {'✅' if kanama_esit  else '❌'}  Kanama images/overlays eşleşmesi")
    print(f"  {'✅' if hepsi_dolu   else '❌'}  Tüm klasörler dolu")
    print(f"\n  📊 inme_yok toplam   : {sayilar.get('inme_yok', 0):>5} görüntü")
    print(f"     → Eğitime girecek : 500 (seed=42 ile rastgele seçim — Faz 2'de)")
    print(f"     → FP test havuzu  : ~{sayilar.get('inme_yok', 0) - 500} görüntü")

    if iskemi_esit and kanama_esit and hepsi_dolu:
        print("\n  🟢  FAZ 1 TAMAMLANDI — Faz 2'ye geçilebilir.")
    else:
        print("\n  🔴  FAZ 1 BAŞARISIZ — Yukarıdaki sorunları giderin.")


# ===========================================================================
# ANA PROGRAM
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Faz 1: Veri Keşfi ve Doğrulama")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Sadece metin raporu çalıştır, görsel pencere açma.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Görselleştirilecek örnek sayısı (varsayılan: 5)",
    )
    args = parser.parse_args()

    print("\n🧠 Beyin BT İnme Tespiti — FAZ 1: Veri Keşfi ve Doğrulama")
    print(f"   Proje kökü: {PROJECT_ROOT}")

    # Görev 1: Dosya sayısı
    sayilar = dosya_sayisi_raporu()

    # Görev 2: Eşleşme kontrolü
    esleme_raporu()

    # Görev 3: Boyut / kanal raporu
    boyut_raporu()

    # Görev 4: Görsel (sadece debug=False ise)
    if not args.debug:
        ornek_gorsel_ciz(limit=args.limit, kaydet=True)
    else:
        print("\n  [DEBUG MODU] Görsel oluşturma atlandı.")

    # Görev 5: Özet
    ozet_rapor(sayilar)


if __name__ == "__main__":
    main()

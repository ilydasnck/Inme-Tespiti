from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF


def _unicode_fonts() -> tuple[Path, Path]:
    candidates = (
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf")),
    )
    for regular, bold in candidates:
        if regular.is_file() and bold.is_file():
            return regular, bold
    raise FileNotFoundError("Türkçe karakter destekleyen TTF font bulunamadı. Arial veya DejaVu Sans yükleyin.")


def _image_stream(image: np.ndarray) -> io.BytesIO:
    if image is None or image.size == 0:
        raise ValueError("PDF görseli boş olamaz.")
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("BT görüntüsü PDF için PNG biçimine dönüştürülemedi.")
    return io.BytesIO(encoded.tobytes())


def _write_multiline(pdf: FPDF, text: str, line_height: float) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.w - pdf.l_margin - pdf.r_margin,
        line_height,
        text,
        new_x="LMARGIN",
        new_y="NEXT",
    )


def pdf_raporu_olustur(
    hasta_bilgileri: dict,
    analiz_sonucu: dict,
    orijinal_bgr: np.ndarray,
    cizilmis_bgr: np.ndarray,
) -> bytes:
    regular_font, bold_font = _unicode_fonts()
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.add_font("Clinical", fname=str(regular_font))
    pdf.add_font("Clinical", style="B", fname=str(bold_font))

    pdf.set_text_color(15, 35, 57)
    pdf.set_font("Clinical", "B", 15)
    pdf.cell(0, 8, "HASTANE RADYOLOJİ BİRİMİ", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Clinical", "B", 12)
    pdf.cell(0, 7, "İNME TEŞHİS VE ACİL TRİYAJ BİRİMİ", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Clinical", size=9)
    pdf.set_text_color(75, 95, 116)
    pdf.cell(0, 6, "Yapay Zeka Destekli Klinik Karar Destek Raporu", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(3)
    pdf.set_draw_color(14, 165, 233)
    pdf.set_line_width(0.7)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(5)

    patient = hasta_bilgileri
    pdf.set_text_color(25, 45, 65)
    pdf.set_font("Clinical", "B", 9)
    patient_rows = (
        f"Hasta ID: {patient.get('hasta_id', '-')}",
        f"Yaş / Cinsiyet: {patient.get('yas', '-')} / {patient.get('cinsiyet', '-')}",
        f"Protokol No: {patient.get('protokol_no', '-')}",
        f"Rapor tarihi: {datetime.now().strftime('%d.%m.%Y %H:%M')}",
        f"Kesit ID: {analiz_sonucu.get('case_id', '-')}",
    )
    for row in patient_rows:
        pdf.cell(0, 6, row, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    clinical = analiz_sonucu["klinik_sonuc"]
    stage1 = analiz_sonucu["asama1_siniflandirma"]
    stage2 = analiz_sonucu["asama2_segmentasyon"]
    title = clinical["tani"]
    if "Kanama" in title:
        badge = (185, 28, 28)
    elif "İskemi" in title:
        badge = (180, 112, 0)
    else:
        badge = (22, 126, 67)
    pdf.set_fill_color(*badge)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Clinical", "B", 11)
    pdf.cell(0, 10, f"{clinical['triyaj_onceligi']}  |  Ön tanı: {title}  |  Güven: %{clinical['guven_orani']:.1f}", fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    margin, gap = 12, 6
    image_width = (186 - gap) / 2
    y = pdf.get_y()
    pdf.image(_image_stream(orijinal_bgr), x=margin, y=y, w=image_width, h=68)
    pdf.image(_image_stream(cizilmis_bgr), x=margin + image_width + gap, y=y, w=image_width, h=68)
    pdf.set_y(y + 69)
    pdf.set_font("Clinical", size=8)
    pdf.set_text_color(45, 65, 85)
    pdf.cell(image_width, 6, "Orijinal BT kesiti", align="C")
    pdf.cell(image_width + gap, 6, "Lezyon maskesi ve konturu", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Clinical", "B", 10)
    pdf.set_text_color(15, 35, 57)
    pdf.cell(0, 7, "KANTİTATİF BULGULAR", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Clinical", size=9)
    metrics = (
        f"Normal: %{stage1['p_normal'] * 100:.1f}   |   İskemi: %{stage1['p_iskemi'] * 100:.1f}   |   Kanama: %{stage1['p_kanama'] * 100:.1f}",
        f"Lezyon alan oranı: %{stage2['alan_orani_yuzde']:.2f}   |   Piksel sayısı: {stage2['lezyon_piksel']:,}",
        f"Tutulan hemisfer: {stage2['yarimkure'] or 'Tutulum yok'}",
        f"Çıkarım süresi: {analiz_sonucu.get('sure_ms', '—')} ms",
    )
    for metric in metrics:
        _write_multiline(pdf, metric, 6)
    pdf.ln(2)

    pdf.set_font("Clinical", "B", 10)
    pdf.cell(0, 7, "KLİNİK ÖN DEĞERLENDİRME", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Clinical", size=9)
    disclaimer = "Yapay zeka ön değerlendirmesidir; tek başına tanı veya tedavi kararı değildir. Nihai klinik karar uzman hekim tarafından verilmelidir."
    _write_multiline(pdf, f"{clinical['ozet_rapor']}\n{disclaimer}", 5)
    pdf.ln(6)

    y = pdf.get_y()
    pdf.set_font("Clinical", size=9)
    pdf.cell(90, 6, "Değerlendiren uzman hekim:", new_x="RIGHT")
    pdf.cell(90, 6, "Doktor adı / sicil no:", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(90, 14, "İmza / Kaşe:", new_x="RIGHT")
    pdf.cell(90, 14, "________________________", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(150, 165, 180)
    pdf.line(15, y + 20, 92, y + 20)
    pdf.line(112, y + 20, 190, y + 20)

    output = pdf.output()
    return bytes(output) if isinstance(output, (bytes, bytearray)) else output.encode("latin-1")

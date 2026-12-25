"""
==============================================================================
BEYİN BT İNME TESPİTİ — RADYOLOJİ RAPOR MODÜLÜ
Dosya   : src/11_pdf_rapor_olusturucu.py
Referans: Tıbbi Radyoloji Raporlama Standartları + ReportLab PDF Engine
==============================================================================

Bu modül, iki aşamalı hibrit yapay zeka karar destek sisteminin ürettiği
sonuçları (teşhis, triyaj, lezyon alanı %, hemisfer konumu, BT görselleri)
Sağlık Bakanlığı standartlarında resmi, A4 formatında, Türkçe karakter destekli
bir PDF Radyoloji Epikriz Raporuna dönüştürür.
"""

import io
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm, mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---------------------------------------------------------------------------
# 1. TÜRKÇE FONT KAYDI (Windows Arial)
# ---------------------------------------------------------------------------
FONT_NORMAL = "Helvetica"
FONT_BOLD   = "Helvetica-Bold"

try:
    font_path_regular = Path(r"C:\Windows\Fonts\arial.ttf")
    font_path_bold    = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if font_path_regular.exists() and font_path_bold.exists():
        pdfmetrics.registerFont(TTFont("Arial-TR", str(font_path_regular)))
        pdfmetrics.registerFont(TTFont("Arial-TR-Bold", str(font_path_bold)))
        FONT_NORMAL = "Arial-TR"
        FONT_BOLD   = "Arial-TR-Bold"
except Exception as e:
    print(f"Font yükleme uyarısı (Standart font kullanılacak): {e}")


# ===========================================================================
# 2. PDF RAPOR OLUŞTURUCU ANA FONKSİYON
# ===========================================================================

def pdf_raporu_olustur(
    hasta_bilgileri: dict,
    analiz_sonucu: dict,
    orijinal_bgr: np.ndarray,
    cizilmis_bgr: np.ndarray
) -> bytes:
    """
    Klinik analiz sonuçlarını ve hasta bilgilerini A4 boyutunda PDF baytlarına çevirir.
    Streamlit st.download_button ile doğrudan indirilebilir.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm
    )

    story = []
    styles = getSampleStyleSheet()

    # Özel Tipografi Stilleri
    title_style = ParagraphStyle(
        "HeaderTitle",
        fontName=FONT_BOLD,
        fontSize=13,
        leading=16,
        alignment=1,  # Ortala
        textColor=colors.HexColor("#0f172a")
    )
    subtitle_style = ParagraphStyle(
        "HeaderSub",
        fontName=FONT_NORMAL,
        fontSize=9,
        leading=12,
        alignment=1,
        textColor=colors.HexColor("#475569")
    )
    sec_title_style = ParagraphStyle(
        "SecTitle",
        fontName=FONT_BOLD,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b")
    )
    body_style = ParagraphStyle(
        "BodyDark",
        fontName=FONT_NORMAL,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1e293b")
    )
    body_bold_style = ParagraphStyle(
        "BodyBoldDark",
        fontName=FONT_BOLD,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#0f172a")
    )

    # -----------------------------------------------------------------------
    # 1. BAŞLIK & LOGO ALANI
    # -----------------------------------------------------------------------
    header_data = [
        [
            Paragraph("<b>T.C. SAĞLIK BAKANLIĞI</b><br/>İNME TEŞHİS VE ACİL TRİYAJ BİRİMİ", title_style)
        ],
        [
            Paragraph("Yapay Zeka Destekli Klinik Karar Destek Raporu (DenseNet-121 & ResNet34-UNet Hibrit Mimarisi)", subtitle_style)
        ]
    ]
    header_table = Table(header_data, colWidths=[18 * cm])
    header_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1),
        ('TOPPADDING', (0, 0), (-1, -1), 1),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.2 * cm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=8))

    # -----------------------------------------------------------------------
    # 2. HASTA VE İNCELEME BİLGİLERİ TABLOSU
    # -----------------------------------------------------------------------
    tarih_str = datetime.now().strftime("%d.%m.%Y - %H:%M")
    hasta_id  = hasta_bilgileri.get("hasta_id", "PT-2026-001")
    yas       = str(hasta_bilgileri.get("yas", "62"))
    cinsiyet  = hasta_bilgileri.get("cinsiyet", "Erkek")
    protokol  = hasta_bilgileri.get("protokol_no", "PRT-2026-01")

    patient_data = [
        [
            Paragraph("<b>Hasta ID:</b>", body_style), Paragraph(hasta_id, body_bold_style),
            Paragraph("<b>İnceleme Türü:</b>", body_style), Paragraph("Beyin Kontrastsız Aksiyel BT", body_style)
        ],
        [
            Paragraph("<b>Yaş / Cinsiyet:</b>", body_style), Paragraph(f"{yas} / {cinsiyet}", body_style),
            Paragraph("<b>Rapor Tarihi:</b>", body_style), Paragraph(tarih_str, body_style)
        ],
        [
            Paragraph("<b>Protokol No:</b>", body_style), Paragraph(protokol, body_style),
            Paragraph("<b>Hızlandırıcı:</b>", body_style), Paragraph("Yapay Zeka (Kaskad Triyaj)", body_style)
        ],
    ]
    patient_table = Table(patient_data, colWidths=[3.2 * cm, 5.8 * cm, 3.5 * cm, 5.5 * cm])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('BOX', (0, 0), (-1, -1), 0.8, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.3 * cm))

    # -----------------------------------------------------------------------
    # 3. ACİL TRİYAJ VE TEŞHİS KARTI
    # -----------------------------------------------------------------------
    ks = analiz_sonucu.get("klinik_sonuc", {})
    a1 = analiz_sonucu.get("asama1_siniflandirma", {})
    a2 = analiz_sonucu.get("asama2_segmentasyon", {})

    tani = ks.get("tani", "Normal (İnme Yok)")
    guven = ks.get("guven_orani", 98.0)
    triyaj = ks.get("triyaj_onceligi", "RUTİN (YEŞİL KOD)")

    if "Kanama" in tani:
        badge_bg = colors.HexColor("#fee2e2")
        badge_border = colors.HexColor("#ef4444")
        badge_text = colors.HexColor("#991b1b")
    elif "İskemi" in tani:
        badge_bg = colors.HexColor("#fef3c7")
        badge_border = colors.HexColor("#f59e0b")
        badge_text = colors.HexColor("#92400e")
    else:
        badge_bg = colors.HexColor("#dcfce7")
        badge_border = colors.HexColor("#10b981")
        badge_text = colors.HexColor("#166534")

    triage_style = ParagraphStyle(
        "TriageText",
        fontName=FONT_BOLD,
        fontSize=11,
        leading=15,
        alignment=1,
        textColor=badge_text
    )

    triage_table = Table(
        [[Paragraph(f"TRİYAJ DURUMU: {triyaj}<br/><b>ÖN TANISI: {tani} (Model Güveni: %{guven:.1f})</b>", triage_style)]],
        colWidths=[18 * cm]
    )
    triage_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), badge_bg),
        ('BOX', (0, 0), (-1, -1), 1.2, badge_border),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ]))
    story.append(triage_table)
    story.append(Spacer(1, 0.4 * cm))

    # -----------------------------------------------------------------------
    # 4. RADYOLOJİK GÖRÜNTÜ KARŞILAŞTIRMASI (Orijinal vs Konturlu)
    # -----------------------------------------------------------------------
    # Görüntüleri in-memory PNG olarak hazırla
    def bgr_to_rl_image(bgr_img, width_cm=7.5, height_cm=7.5):
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        rgb_res = cv2.resize(rgb_img, (300, 300), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".png", cv2.cvtColor(rgb_res, cv2.COLOR_RGB2BGR))
        stream = io.BytesIO(buf.tobytes())
        return RLImage(stream, width=width_cm * cm, height=height_cm * cm)

    img_orig_rl = bgr_to_rl_image(orijinal_bgr)
    img_ciz_rl  = bgr_to_rl_image(cizilmis_bgr)

    caption_style = ParagraphStyle(
        "ImgCap", fontName=FONT_BOLD, fontSize=8, leading=10, alignment=1, textColor=colors.HexColor("#334155")
    )

    images_data = [
        [img_orig_rl, img_ciz_rl],
        [
            Paragraph("<b>Şekil 1:</b> Ham Aksiyel Beyin BT Kesiti", caption_style),
            Paragraph("<b>Şekil 2:</b> Yapay Zeka Lezyon Segmentasyonu ve Hemisfer Haritası", caption_style)
        ]
    ]
    images_table = Table(images_data, colWidths=[9 * cm, 9 * cm])
    images_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(images_table)
    story.append(Spacer(1, 0.3 * cm))

    # -----------------------------------------------------------------------
    # 5. KANTİTATİF ÖLÇÜMLER VE ANATOMİK ANALİZ TABLOSU
    # -----------------------------------------------------------------------
    story.append(Paragraph("<b>KANTİTATİF RADYOLOJİK ANALİZ VE ÖLÇÜMLER</b>", sec_title_style))
    story.append(Spacer(1, 0.1 * cm))

    lezyon_var = a2.get("calistirildi_mi", False)
    piksel_sayisi = str(a2.get("lezyon_piksel", 0)) if lezyon_var else "0"
    alan_yuzdesi = f"%{a2.get('alan_orani_yuzde', 0.0):.2f}" if lezyon_var else "%0.00"
    hemisfer_str = a2.get("yarimkure", "Normal Dokularda Tutulum Yok") if lezyon_var else "Normal / Sağlıklı"
    agirlik_merkezi = str(a2.get("agirlik_merkezi", "Yok")) if lezyon_var else "Yok"

    prob_norm = f"%{a1.get('p_normal', 1.0)*100:.1f}"
    prob_isk  = f"%{a1.get('p_iskemi', 0.0)*100:.1f}"
    prob_kan  = f"%{a1.get('p_kanama', 0.0)*100:.1f}"

    metrics_data = [
        [
            Paragraph("<b>Parametre</b>", body_bold_style),
            Paragraph("<b>Değer / Ölçüm</b>", body_bold_style),
            Paragraph("<b>Klinik Anlamı / Referans</b>", body_bold_style),
        ],
        [
            Paragraph("Lezyon Varlığı", body_style),
            Paragraph("POZİTİF" if lezyon_var else "NEGATİF (Temiz)", body_bold_style),
            Paragraph("İskemik veya hemorajik akut odak", body_style),
        ],
        [
            Paragraph("Tutulan Yarımküre / Lob", body_style),
            Paragraph(hemisfer_str, body_style),
            Paragraph("Radyolojik sol/sağ anatomik lokalizasyon", body_style),
        ],
        [
            Paragraph("Lezyon Alanı / Piksel", body_style),
            Paragraph(f"{alan_yuzdesi} ({piksel_sayisi} px)", body_bold_style),
            Paragraph("İntrakraniyal beyin parankim alanı oranı", body_style),
        ],
        [
            Paragraph("Sınıf Olasılıkları", body_style),
            Paragraph(f"Norm: {prob_norm} | İsk: {prob_isk} | Kan: {prob_kan}", body_style),
            Paragraph("DenseNet-121 Softmax dağılımı (Aşama 1)", body_style),
        ],
    ]
    metrics_table = Table(metrics_data, colWidths=[4.5 * cm, 6.0 * cm, 7.5 * cm])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ('BOX', (0, 0), (-1, -1), 0.6, colors.HexColor("#94a3b8")),
        ('INNERGRID', (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.3 * cm))

    # -----------------------------------------------------------------------
    # 6. KLİNİK ÖN DEĞERLENDİRME VE ÖNERİLER (OTOMATİK EPİKRİZ NOTU)
    # -----------------------------------------------------------------------
    story.append(Paragraph("<b>KLİNİK ÖN DEĞERLENDİRME VE TAVSİYELER</b>", sec_title_style))
    story.append(Spacer(1, 0.1 * cm))

    if "Kanama" in tani:
        oneri_metni = (
            "<b>DİKKAT:</b> İntrakraniyal kanama (hiperdens odak) tespit edilmiştir. "
            "Antikoagülan / antiagregan tedaviler derhal gözden geçirilmeli, acil Nöroşirürji ve Nöroloji "
            "konsültasyonu istenmeli; cerrahi dekompresyon ve hematom hacim takibi için seri BT planlanmalıdır."
        )
    elif "İskemi" in tani:
        oneri_metni = (
            "<b>DİKKAT:</b> İskemik inme ile uyumlu hipodens lezyon saptanmıştır. "
            "Semptom başlangıç saati (özellikle ilk 4.5 saat penceresi) teyit edilerek IV rt-PA (Trombolitik) "
            "veya mekanik trombektomi endikasyonu açısından inme ünitesi tarafından acilen değerlendirilmelidir."
        )
    else:
        oneri_metni = (
            "İncelenen beyin BT kesitinde akut intrakraniyal kanama veya belirgin geniş iskemik enfarkt "
            "alanı saptanmamıştır. Beyin parankim dansitesi ve simetrisi doğaldır. "
            "Klinik semptomların devamı halinde difüzyon MRG incelemesi önerilir."
        )

    oneri_table = Table([[Paragraph(oneri_metni, body_style)]], colWidths=[18 * cm])
    oneri_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(oneri_table)
    story.append(Spacer(1, 0.4 * cm))

    # -----------------------------------------------------------------------
    # 7. ONAY, DOKTOR İMZA VE YASAL UYARI ALANI
    # -----------------------------------------------------------------------
    sign_data = [
        [
            Paragraph("<b>YASAL VE KLİNİK UYARI:</b><br/>"
                      "Bu rapor yapay zeka tabanlı iki aşamalı (DenseNet-121 + ResNet34-UNet) "
                      "klinik karar destek sistemi tarafından ön teşhis amacıyla üretilmiştir. "
                      "Nihai tıbbi teşhis, tedavi ve girişim kararı uzman hekimin sorumluluğundadır.",
                      ParagraphStyle("Legal", fontName=FONT_NORMAL, fontSize=7, leading=9, textColor=colors.HexColor("#64748b"))),
            Paragraph("<b>Değerlendiren Uzman Hekim:</b><br/><br/>"
                      "Dr. ...................................................<br/>"
                      "İmza / Kaşe: .......................................",
                      ParagraphStyle("Sign", fontName=FONT_NORMAL, fontSize=8, leading=11, alignment=2, textColor=colors.HexColor("#1e293b")))
        ]
    ]
    sign_table = Table(sign_data, colWidths=[11.5 * cm, 6.5 * cm])
    sign_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(sign_table)

    # PDF Derle
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

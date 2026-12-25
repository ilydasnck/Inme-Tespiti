from __future__ import annotations

import io
import random
import re
import time
import importlib
from pathlib import Path

import cv2
import numpy as np
import pydicom
import streamlit as st
import torch
import matplotlib.pyplot as plt

from src.fpdf_rapor import pdf_raporu_olustur

hybrid_module = importlib.import_module("src.10_hibrit_karar_sistemi")
HibritInmeKararSistemi = hybrid_module.HibritInmeKararSistemi
clahe_on_isleme = hybrid_module.clahe_on_isleme


ROOT = Path(__file__).resolve().parent
TEST_ROOT = ROOT / "data" / "test"
CLASS_NAMES = ("Normal", "İskemi", "Kanama")
SAMPLE_CASE_IDS = ("10189", "10241", "10007")

st.set_page_config(page_title="İnme Klinik Karar Destek", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: linear-gradient(135deg,#07111f 0%,#0b1728 50%,#101b2c 100%); color:#e5edf7; }
    [data-testid="stSidebar"] { background:#0b1524; border-right:1px solid #203148; }
    [data-testid="stMetric"] { background:#111f31; border:1px solid #263a52; padding:14px 16px; border-radius:12px; }
    .hero { padding:18px 22px; background:linear-gradient(100deg,#12253a,#102033); border:1px solid #29415b; border-radius:16px; margin-bottom:18px; }
    .muted { color:#9fb0c5; font-size:.92rem; }
    .triage { padding:16px 18px; border-radius:14px; border:1px solid; margin:4px 0 16px 0; }
    .stButton>button, .stDownloadButton>button { border-radius:9px; font-weight:650; }
    h1,h2,h3 { letter-spacing:-.02em; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Yapay zeka modelleri yükleniyor…")
def get_engine() -> HibritInmeKararSistemi:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HibritInmeKararSistemi(device=device)


def _label_from_mask(mask: np.ndarray) -> int:
    if mask.ndim == 2:
        values, counts = np.unique(mask, return_counts=True)
        nonzero = [(int(v), int(c)) for v, c in zip(values, counts) if v > 0 and c >= 30]
        if not nonzero:
            return 0
        return max(nonzero, key=lambda item: item[1])[0] if max(v for v, _ in nonzero) <= 2 else 1
    b, g, r = cv2.split(mask)
    blue = (b > 100) & (b.astype(np.int16) - g.astype(np.int16) > 20) & (b.astype(np.int16) - r.astype(np.int16) > 20)
    green = (g > 100) & (g.astype(np.int16) - b.astype(np.int16) > 20) & (g.astype(np.int16) - r.astype(np.int16) > 20)
    ischemia, hemorrhage = int(blue.sum()), int(green.sum())
    if hemorrhage >= 30 and hemorrhage >= ischemia:
        return 2
    if ischemia >= 30:
        return 1
    return 0


def _read_answers() -> dict[str, int]:
    path = TEST_ROOT / "ASAMA1_Cevaplar.txt"
    labels: dict[str, int] = {}
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8-sig").splitlines()[1:]:
        fields = re.split(r"[\t,; ]+", line.strip())
        if len(fields) >= 2 and fields[0].isdigit():
            labels[fields[0]] = int(fields[1])
    return labels


@st.cache_data(show_spinner=False)
def get_official_cases() -> list[dict[str, str | int | None]]:
    answers = _read_answers()
    cases = []
    for session in ("oturum1", "oturum2"):
        image_dir = TEST_ROOT / session / "images"
        for image in sorted(image_dir.glob("*.png")):
            mask_path = TEST_ROOT / session / "masks" / image.name
            if not mask_path.exists():
                continue
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                continue
            label = _label_from_mask(mask)
            official_binary = answers.get(image.stem)
            cases.append({
                "id": image.stem,
                "session": session,
                "path": str(image),
                "mask_path": str(mask_path),
                "label": label,
                "official_binary": official_binary,
            })
    return cases


def _read_dicom_upload(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, str]]:
    """DICOM (.dcm) dosyasını beyin pencereleme (WL=40, WW=80) ile 3 kanallı BGR görüntüye çevirir."""
    ds = pydicom.dcmread(io.BytesIO(raw_bytes))
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = arr * slope + intercept

    wc = getattr(ds, "WindowCenter", 40.0)
    ww = getattr(ds, "WindowWidth", 80.0)
    if isinstance(wc, pydicom.multival.MultiValue):
        wc = float(wc[0])
    else:
        wc = float(wc)
    if isinstance(ww, pydicom.multival.MultiValue):
        ww = float(ww[0])
    else:
        ww = float(ww)

    # Beyin penceresi dışı değerler (ör. kemik penceresi) gelirse klasik beyin penceresine dön
    if ww > 400 or ww <= 0:
        wc, ww = 40.0, 80.0
    low, high = wc - ww / 2.0, wc + ww / 2.0
    clipped = np.clip(hu, low, high)
    norm = ((clipped - low) / max(high - low, 1e-5) * 255.0).astype(np.uint8)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        norm = 255 - norm
    bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

    meta = {}
    age_text = str(getattr(ds, "PatientAge", "")).strip()
    age_digits = re.sub(r"\D", "", age_text)
    if age_digits and age_text.upper().endswith("Y"):
        meta["yas"] = int(age_digits)
    if hasattr(ds, "PatientID") and str(ds.PatientID).strip():
        meta["hasta_id"] = str(ds.PatientID).strip()
    if hasattr(ds, "PatientSex") and str(ds.PatientSex).strip():
        sex = str(ds.PatientSex).strip().upper()
        if sex == "M":
            meta["cinsiyet"] = "Erkek"
        elif sex == "F":
            meta["cinsiyet"] = "Kadın"
    return bgr, meta


def make_overlay(result: dict, opacity: float, show_mask: bool, show_contour: bool) -> np.ndarray:
    base = result["orijinal_bgr"].copy()
    rendered = base.copy()
    a2 = result["asama2_segmentasyon"]
    if a2["calistirildi_mi"]:
        target = _segmentation_target(result)
        mask = cv2.resize((result["maske"] == target).astype(np.uint8), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
        color = (0, 0, 255) if target == 2 else (255, 200, 0)
        if show_mask and mask.any():
            pixels = mask > 0
            rendered[pixels] = cv2.addWeighted(rendered[pixels], 1 - opacity, np.full_like(rendered[pixels], color), opacity, 0)
        if show_contour and mask.any():
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rendered, contours, -1, color, 2)
    return rendered


def _segmentation_target(result: dict) -> int:
    probabilities = result["asama1_siniflandirma"]
    target = 2 if probabilities["p_kanama"] >= probabilities["p_iskemi"] else 1
    predicted_mask = result["maske"]
    if int((predicted_mask == target).sum()) < 15:
        alternative = 1 if target == 2 else 2
        if int((predicted_mask == alternative).sum()) > int((predicted_mask == target).sum()):
            target = alternative
    return target


def ground_truth_mask(mask_path: str) -> tuple[np.ndarray, int]:
    image = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Jüri maskesi okunamadı: {mask_path}")
    label = _label_from_mask(image)
    resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_NEAREST)
    if resized.ndim == 2:
        if int(resized.max()) > 2:
            encoded = np.zeros((256, 256), dtype=np.uint8)
            encoded[resized > 0] = label
            return encoded, label
        return resized.astype(np.uint8), label
    b, g, r = cv2.split(resized)
    blue = (b > 100) & (b.astype(np.int16) - g.astype(np.int16) > 20) & (b.astype(np.int16) - r.astype(np.int16) > 20)
    green = (g > 100) & (g.astype(np.int16) - b.astype(np.int16) > 20) & (g.astype(np.int16) - r.astype(np.int16) > 20)
    encoded = np.zeros((256, 256), dtype=np.uint8)
    encoded[blue] = 1
    encoded[green] = 2
    return encoded, label


def render_doctor(result: dict, confidence_threshold: float) -> None:
    a1, a2, clinical = result["asama1_siniflandirma"], result["asama2_segmentasyon"], result["klinik_sonuc"]
    class_index = 0 if not a1["inme_var_mi"] else (2 if a1["p_kanama"] >= a1["p_iskemi"] else 1)
    triage = ("KIRMIZI KOD · HEMORAJİK İNME", "#ef4444") if class_index == 2 else (
        ("SARI KOD · İSKEMİK İNME", "#f59e0b") if class_index == 1 else ("YEŞİL KOD · NORMAL", "#22c55e")
    )
    confidence = float(clinical["guven_orani"])
    st.markdown(
        f'<div class="triage" style="background:{triage[1]}18;border-color:{triage[1]}">'
        f'<strong style="color:{triage[1]};font-size:1.16rem">{triage[0]}</strong>'
        f'<div class="muted" style="margin-top:5px">{clinical["tani"]} · Model güveni %{confidence:.1f}</div></div>',
        unsafe_allow_html=True,
    )
    pcols = st.columns(3)
    for col, name, key in zip(pcols, CLASS_NAMES, ("p_normal", "p_iskemi", "p_kanama")):
        col.metric(f"{name} olasılığı", f"%{a1[key] * 100:.1f}")
    st.bar_chart({
        name: [float(a1[key]) * 100]
        for name, key in zip(CLASS_NAMES, ("p_normal", "p_iskemi", "p_kanama"))
    })
    st.caption(
        f"Birleşik inme olasılığı: %{a1['p_inme'] * 100:.1f} · "
        f"Karar eşiği: %{confidence_threshold:.0f}"
    )
    if abs(float(a1["p_inme"]) - confidence_threshold / 100) < 0.05:
        st.warning("Birleşik inme olasılığı karar eşiğine yakın. Sonuç klinik değerlendirme ile doğrulanmalıdır.")

    st.markdown("#### Görüntü incelemesi")
    mask_on = st.toggle("Maske dolgusu", value=True, key="mask_toggle")
    contour_on = st.toggle("Lezyon konturu", value=True, key="contour_toggle")
    opacity = st.slider("Maske saydamlığı", min_value=0.1, max_value=0.9, value=0.42, step=0.05)
    cols = st.columns(3)
    original = cv2.cvtColor(result["orijinal_bgr"], cv2.COLOR_BGR2RGB)
    enhanced = cv2.cvtColor(clahe_on_isleme(result["orijinal_bgr"]), cv2.COLOR_BGR2RGB)
    combined = cv2.cvtColor(make_overlay(result, opacity, mask_on, contour_on), cv2.COLOR_BGR2RGB)
    for col, title, image in zip(cols, ("Orijinal BT kesiti", "GaussianBlur + CLAHE", "Lezyon haritası"), (original, enhanced, combined)):
        with col:
            st.image(image, caption=title, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Lezyon alan oranı", f"%{a2['alan_orani_yuzde']:.2f}")
    m2.metric("Lezyon piksel sayısı", f"{a2['lezyon_piksel']:,}")
    m3.metric("Tutulan hemisfer", a2["yarimkure"] or "Tutulum yok")
    st.info(clinical["ozet_rapor"])
    st.caption("Yapay zeka çıktısı ön değerlendirme desteğidir; nihai tanı ve tedavi kararı uzman hekime aittir.")


def result_for_image(
    image: np.ndarray,
    case_id: str,
    threshold: float,
    ensemble_aktif: bool = True,
    tta_aktif: bool = True,
) -> tuple[dict, float]:
    engine = get_engine()
    started = time.perf_counter()
    result = engine.analiz_et(image, inme_esigi=threshold, tta_aktif=tta_aktif, ensemble_aktif=ensemble_aktif)
    result["case_id"] = case_id
    elapsed_ms = (time.perf_counter() - started) * 1000
    result["sure_ms"] = round(elapsed_ms, 1)
    return result, elapsed_ms


def show_technical_tab(
    engine: HibritInmeKararSistemi,
    threshold: float,
    ensemble_aktif: bool = True,
    tta_aktif: bool = True,
    cached_result: dict | None = None,
    cached_elapsed: float | None = None,
) -> None:
    st.subheader("Teknik Analiz & Test Doğrulama")
    cases = get_official_cases()
    if not cases:
        st.error("Resmi test görüntüsü ve maskeleri bulunamadı. Beklenen yol: data/test/oturum*/images ve masks.")
        return
    cls_filter = st.selectbox("Sınıf filtresi", ("Tümü", "Normal", "İskemi", "Kanama"), key="dev_cls_filter")
    if cls_filter != "Tümü":
        target_lbl = CLASS_NAMES.index(cls_filter)
        filtered_cases = [c for c in cases if int(c["label"]) == target_lbl]
    else:
        filtered_cases = cases

    case_by_id = {str(c["id"]): c for c in filtered_cases}
    ids = list(case_by_id)
    current = st.session_state.get("dev_case") or st.session_state.get("selected_case") or (ids[0] if ids else "")
    left, right = st.columns([3, 1])
    with left:
        selected_id = st.selectbox(
            "Resmi test vakası",
            ids,
            index=ids.index(current) if current in ids else 0,
            format_func=lambda cid: f"{cid} · {CLASS_NAMES[int(case_by_id[cid]['label'])]} ({case_by_id[cid]['session']})",
        )
    with right:
        st.write("")
        if st.button("Rastgele hatalı tahmin getir", use_container_width=True):
            errors = []
            candidates = filtered_cases.copy()
            random.shuffle(candidates)
            with st.spinner("Resmi test seti taranıyor…"):
                for case in candidates:
                    image = cv2.imread(str(case["path"]))
                    if image is None:
                        continue
                    result = engine.analiz_et(image, inme_esigi=threshold, tta_aktif=False, ensemble_aktif=ensemble_aktif)
                    pred = 0 if not result["asama1_siniflandirma"]["inme_var_mi"] else (
                        2 if result["asama1_siniflandirma"]["p_kanama"] >= result["asama1_siniflandirma"]["p_iskemi"] else 1
                    )
                    if pred != int(case["label"]):
                        errors.append(str(case["id"]))
                        break
            if errors:
                st.session_state["dev_case"] = errors[0]
                st.session_state["selected_case"] = errors[0]
                st.session_state["pending_source_mode"] = "sample"
                st.rerun()
            st.warning("Mevcut eşikle test setinde hatalı tahmin bulunamadı.")

    # Teknik sekmede seçilen vaka kullanıcı tarafından değiştirildiyse Doktor Görünümü ile senkronize et
    prev_dev_case = st.session_state.get("dev_case")
    if prev_dev_case is None:
        st.session_state["dev_case"] = selected_id
    elif prev_dev_case != selected_id:
        st.session_state["dev_case"] = selected_id
        st.session_state["selected_case"] = selected_id
        st.session_state["pending_source_mode"] = "sample"
        st.rerun()

    case = case_by_id[selected_id]
    image = cv2.imread(str(case["path"]))
    if image is None:
        st.error(f"Vaka görüntüsü okunamadı: {case['path']}")
        return
    if cached_result is not None and str(cached_result.get("case_id")) == selected_id:
        result = cached_result
        duration_ms = float(cached_elapsed if cached_elapsed is not None else cached_result.get("sure_ms", 0.0))
    else:
        result, duration_ms = result_for_image(image, selected_id, threshold, ensemble_aktif=ensemble_aktif, tta_aktif=tta_aktif)
    a1 = result["asama1_siniflandirma"]
    pred = 0 if not a1["inme_var_mi"] else (2 if a1["p_kanama"] >= a1["p_iskemi"] else 1)
    gt_mask, gt_label = ground_truth_mask(str(case["mask_path"]))
    is_correct = pred == gt_label
    badge = "✅ DOĞRU" if is_correct else "❌ YANLIŞ"
    st.markdown(f"### Gerçek: **{CLASS_NAMES[gt_label]}**　|　Tahmin: **{CLASS_NAMES[pred]}**　|　{badge}")
    original_col, gt_col, pred_col = st.columns(3)
    base = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gt_visual = base.copy()
    gt_color = np.zeros_like(base)
    gt_color[gt_mask == 1] = (255, 200, 0)
    gt_color[gt_mask == 2] = (0, 0, 255)
    if np.any(gt_mask):
        gt_visual = cv2.addWeighted(gt_visual, 0.72, gt_color, 0.65, 0)
    with original_col:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Orijinal BT (maskesiz)", use_container_width=True)
    with gt_col:
        st.image(cv2.cvtColor(gt_visual, cv2.COLOR_BGR2RGB), caption="Gerçek jüri maskesi", use_container_width=True)
    with pred_col:
        st.image(cv2.cvtColor(make_overlay(result, 0.45, True, True), cv2.COLOR_BGR2RGB), caption="Model tahmini", use_container_width=True)

    target_class = _segmentation_target(result) if a1["inme_var_mi"] else 0
    if target_class == 0:
        target_class = gt_label
    predicted_mask = result["maske"] == target_class if target_class > 0 else np.zeros((256, 256), dtype=bool)
    true_mask = gt_mask == target_class if target_class > 0 else np.zeros((256, 256), dtype=bool)
    intersection = int(np.logical_and(predicted_mask, true_mask).sum())
    union = int(np.logical_or(predicted_mask, true_mask).sum())
    dice_denominator = int(predicted_mask.sum() + true_mask.sum())
    iou = intersection / union if union else 1.0
    dice = 2 * intersection / dice_denominator if dice_denominator else 1.0
    vals = st.columns(4)
    vals[0].metric("IoU", f"{iou:.4f}")
    vals[1].metric("Dice", f"{dice:.4f}")
    vals[2].metric("Çıkarım süresi", f"{duration_ms:.1f} ms")
    vals[3].metric("Maske sınıfı", CLASS_NAMES[target_class] if target_class else "Normal")
    st.dataframe(
        [{"Sınıf": name, "Ham olasılık": probability} for name, probability in zip(
            CLASS_NAMES, (a1["p_normal"], a1["p_iskemi"], a1["p_kanama"])
        )],
        hide_index=True,
        use_container_width=True,
    )
    official_binary = case["official_binary"]
    if official_binary is not None:
        st.caption(f"Resmi cevap anahtarı (ikili): {'İnme var' if official_binary else 'Normal'} · Maske sınıfı ile doğrulama: {CLASS_NAMES[gt_label]}")


def show_model_details() -> None:
    st.subheader("Model, Eğitim Süreci ve Başarı Metrikleri")
    st.markdown(
        "Bu bölümde sınıflandırıcı ve segmentasyon modeli **ayrı ayrı** raporlanır. "
        "Validasyon skorları, eğitim sırasında ayrılan veriden; resmi test skorları ise test karnelerinden alınmıştır."
    )

    st.markdown("### Aşama 1 · Heterojen Ensemble (DenseNet-121 V1/V2 + EfficientNet-B3 V3) + 5x TTA")
    validation_cols = st.columns(3)
    validation_cols[0].metric("V1 (DenseNet-121) Val F1", "%96.73")
    validation_cols[1].metric("V2 (Focal + Mixup) Val F1", "%95.58")
    validation_cols[2].metric("V3 (EfficientNet-B3) Val F1", "%96.95")

    cls_cols = st.columns(4)
    cls_cols[0].metric("Resmi test doğruluğu · 3 sınıf", "%90.00", "270 / 300 (+1.67)")
    cls_cols[1].metric("Resmi test Macro F1", "%89.61", "+2.02 puan")
    cls_cols[2].metric("Kanama duyarlılığı (Recall)", "%100.00", "82 / 82 vaka")
    cls_cols[3].metric("İkili (Binary) inme F1", "%92.35", "V1+V2: %92.68")
    st.dataframe(
        [
            {"Model / Strateji": "V1 DenseNet-121 (Tekil)", "3-Sınıf Acc": "%88.33", "Macro F1": "%87.59", "Kanama F1 (Recall)": "%93.64 (%98.78)", "İskemi F1": "%78.95", "İkili F1": "%91.69"},
            {"Model / Strateji": "V1 + 5x TTA", "3-Sınıf Acc": "%89.67", "Macro F1": "%89.22", "Kanama F1 (Recall)": "%95.35 (%100.0)", "İskemi F1": "%81.53", "İkili F1": "%92.40"},
            {"Model / Strateji": "V1 + V2 Ensemble + TTA", "3-Sınıf Acc": "%90.00", "Macro F1": "%89.53", "Kanama F1 (Recall)": "%95.35 (%100.0)", "İskemi F1": "%82.05", "İkili F1": "%92.68"},
            {"Model / Strateji": "V1 + V2 + V3 EffNet-B3 + TTA", "3-Sınıf Acc": "%90.00", "Macro F1": "%89.61", "Kanama F1 (Recall)": "%96.47 (%100.0)", "İskemi F1": "%81.53", "İkili F1": "%92.35"},
        ],
        hide_index=True,
        use_container_width=True,
    )
    score_figure, score_axis = plt.subplots(figsize=(8, 3.4))
    class_positions = np.arange(len(CLASS_NAMES))
    bar_width = 0.24
    score_axis.bar(
        class_positions - bar_width,
        [91.18, 84.21, 93.18],
        width=bar_width,
        label="Precision",
        color="#38bdf8",
    )
    score_axis.bar(
        class_positions,
        [90.51, 79.01, 100.00],
        width=bar_width,
        label="Recall / Duyarlılık",
        color="#34d399",
    )
    score_axis.bar(
        class_positions + bar_width,
        [90.84, 81.53, 96.47],
        width=bar_width,
        label="F1",
        color="#c084fc",
    )
    score_axis.set_xticks(class_positions, CLASS_NAMES)
    score_axis.set_ylim(0, 112)
    score_axis.set_ylabel("Başarı (%)")
    score_axis.set_title("V1+V2+V3 Ensemble + TTA · Sınıf bazında resmi test başarısı")
    score_axis.grid(axis="y", alpha=0.2)
    score_axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    score_figure.tight_layout()
    st.pyplot(score_figure, clear_figure=True)
    plt.close(score_figure)

    confusion_chart = ROOT / "outputs" / "faz_siniflandirma_resmi_test_sonuclari_V1V2V3_ENSEMBLE_TTA.png"
    if not confusion_chart.is_file():
        confusion_chart = ROOT / "outputs" / "faz_siniflandirma_resmi_test_sonuclari.png"
    st.markdown("#### Resmi test karmaşıklık matrisi")
    if confusion_chart.is_file():
        st.image(
            str(confusion_chart),
            caption="3'lü Heterojen Ensemble (V1+V2+V3) + TTA · 300 resmi test vakası",
            use_container_width=True,
        )
    else:
        st.warning(f"Karmaşıklık matrisi görseli bulunamadı: {confusion_chart}")
    st.caption("Sınıf bazlı tablo ve test özetleri: outputs/faz_siniflandirma_test_karnesi_V1V2V3_ENSEMBLE_TTA.txt")

    st.markdown("### Aşama 2 · ResNet34-UNet segmentasyon")
    seg_cols = st.columns(3)
    seg_cols[0].metric("İskemi IoU / Dice", "%78.99 / %80.99", "300 resmi test vakası")
    seg_cols[1].metric("Kanama IoU / Dice", "%89.92 / %92.08")
    seg_cols[2].metric("Lezyon Mean IoU", "%70.77")

    st.markdown("### İki aşamalı kaskad · Resmi test")
    cascade_cols = st.columns(4)
    cascade_cols[0].metric("İkili doğruluk", "%85.00", "255 / 300")
    cascade_cols[1].metric("Duyarlılık", "%84.05")
    cascade_cols[2].metric("Özgüllük", "%86.13")
    cascade_cols[3].metric("F1", "%85.89")
    with st.expander("Oturum bazında test sonuçları"):
        st.dataframe(
            [
                {"Test bölümü": "Oturum 1", "Vaka": 200, "İskemi IoU": "%85.22", "Kanama IoU": "%90.76", "Mean IoU": "%77.21", "İkili doğruluk": "%85.50", "Duyarlılık": "%84.13", "Özgüllük": "%86.13"},
                {"Test bölümü": "Oturum 2", "Vaka": 100, "İskemi IoU": "%66.52", "Kanama IoU": "%88.25", "Mean IoU": "%57.89", "İkili doğruluk": "%84.00", "Duyarlılık": "%84.00", "Özgüllük": "%0.00*"},
                {"Test bölümü": "Birleşik", "Vaka": 300, "İskemi IoU": "%78.99", "Kanama IoU": "%89.92", "Mean IoU": "%70.77", "İkili doğruluk": "%85.00", "Duyarlılık": "%84.05", "Özgüllük": "%86.13"},
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "* Oturum 2 karnesinde TN=0 ve FP=0 raporlanmıştır; bu nedenle özgüllük değeri "
            "negatif sınıf örneklemi bulunmadığında anlamlı biçimde yorumlanamaz."
        )
    session_figure, session_axis = plt.subplots(figsize=(8, 3.2))
    session_names = ("Oturum 1", "Oturum 2", "Birleşik")
    x_positions = np.arange(len(session_names))
    session_axis.plot(x_positions, [85.22, 66.52, 78.99], marker="o", linewidth=2, label="İskemi IoU")
    session_axis.plot(x_positions, [90.76, 88.25, 89.92], marker="o", linewidth=2, label="Kanama IoU")
    session_axis.plot(x_positions, [77.21, 57.89, 70.77], marker="o", linewidth=2, label="Lezyon Mean IoU")
    session_axis.set_xticks(x_positions, session_names)
    session_axis.set_ylim(0, 100)
    session_axis.set_ylabel("IoU (%)")
    session_axis.set_title("ResNet34-UNet · oturum bazında test sonuçları")
    session_axis.grid(alpha=0.2)
    session_axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    session_figure.tight_layout()
    st.pyplot(session_figure, clear_figure=True)
    plt.close(session_figure)
    st.caption("Kaskad sonuçları ve oturum kırılımı: outputs/faz5_test_karnesi.txt")

    st.markdown("### Eğitim süreci ve model yapılandırması")
    st.markdown(
        """
        <div style="display:flex;gap:8px;align-items:stretch;flex-wrap:wrap;margin:8px 0 18px">
          <div style="flex:1;min-width:145px;padding:14px;border:1px solid #29415b;border-radius:12px;background:#111f31">
            <b>1 · Veri hazırlığı</b><br><span style="color:#9fb0c5">GaussianBlur + CLAHE<br>ImageNet normalizasyonu</span>
          </div><div style="align-self:center;color:#38bdf8;font-size:22px">→</div>
          <div style="flex:1;min-width:145px;padding:14px;border:1px solid #29415b;border-radius:12px;background:#111f31">
            <b>2 · Heterojen Ensemble</b><br><span style="color:#9fb0c5">DenseNet-121 V1/V2 (224²) + EffNet-B3 (300²)<br>5x TTA · soft voting</span>
          </div><div style="align-self:center;color:#38bdf8;font-size:22px">→</div>
          <div style="flex:1;min-width:145px;padding:14px;border:1px solid #29415b;border-radius:12px;background:#111f31">
            <b>3 · Kaskad triyajı</b><br><span style="color:#9fb0c5">Birleşik inme olasılığı<br>karar eşiği ile karşılaştırılır</span>
          </div><div style="align-self:center;color:#38bdf8;font-size:22px">→</div>
          <div style="flex:1;min-width:145px;padding:14px;border:1px solid #29415b;border-radius:12px;background:#111f31">
            <b>4 · ResNet34-UNet</b><br><span style="color:#9fb0c5">İnme olasılığında<br>256×256 maske ve ölçüm</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Aşama 1 · Sınıflandırıcı eğitim akışı", expanded=True):
        st.markdown(
            """
            1. **Girdi:** GaussianBlur + CLAHE sonrasında 224×224 RGB ve ImageNet normalizasyonu.
            2. **Veri artırma:** Eğitimde yatay çevirme, ±15° döndürme ve hafif parlaklık/kontrast değişimi.
            3. **Ayrım:** Etiket oranları korunarak stratified train/validation bölmesi (%85 / %15).
            4. **Optimizasyon:** En fazla 20 epoch, batch 32, CrossEntropyLoss, AdamW
               (öğrenme oranı `2e-4`, weight decay `1e-4`), Dropout `0.3`.
            5. **Öğrenme oranı / checkpoint:** Validation Macro F1 platosunda patience 2 ile LR düşürülür;
               en iyi validation Macro F1 checkpoint olarak saklanır.
            """
        )
    with st.expander("Aşama 2 · Segmentasyon eğitim akışı"):
        st.markdown(
            """
            1. **Girdi ve mimari:** 256×256 kesit; ImageNet ile başlatılmış ResNet34 encoder ve
               üç sınıflı U-Net decoder (arka plan, iskemi, kanama).
            2. **Kayıp:** DiceLoss + CrossEntropyLoss hibrit kayıp; piksel örtüşmesi sınıf bazlı IoU
               ve lezyon Mean IoU ile izlenir.
            3. **Optimizasyon:** En fazla 25 epoch, batch 16, AdamW
               (öğrenme oranı `3e-4`, weight decay `1e-2`).
            4. **Öğrenme oranı / checkpoint:** Validation lezyon Mean IoU üç epoch gelişmezse
               öğrenme oranı yarıya indirilir; en iyi validation lezyon Mean IoU checkpoint olarak saklanır.
            """
        )
    st.info(
        "Çalışma anında yeniden eğitim yapılmıyor. Eğitim ayarları kaynak notebook'lardan, "
        "metrikler kayıtlı test karnelerinden sunuluyor. Değerler bu projedeki test raporlarının sonuçlarıdır; "
        "tek başına klinik performans garantisi veya bağımsız klinik doğrulama anlamına gelmez. "
        "Epoch bazında train/validation loss ve skor geçmişi proje çıktılarında bulunmadığından, "
        "eğitim eğrisi olarak gösterilmemiştir."
    )
    st.caption(
        "Kaynaklar: src/07_siniflandirma_dataset.py · src/08_siniflandirma_egitim_colab.ipynb · "
        "src/04_model_egitim_colab.ipynb · src/09_siniflandirma_test.py · src/10_hibrit_karar_sistemi.py"
    )


def _on_upload_change() -> None:
    """Yeni bir BT dosyası yüklendiğinde kaynak modunu otomatik olarak 'Dosya yükle' yapar."""
    if st.session_state.get("bt_uploader") is not None:
        st.session_state["source_mode"] = "upload"


def main() -> None:
    # Alt sekmelerden veya DICOM başlığından gelen durum güncellemeleri widget'lardan önce uygulanır
    pending_source = st.session_state.pop("pending_source_mode", None)
    if pending_source in ("upload", "sample"):
        st.session_state["source_mode"] = pending_source

    pending_meta = st.session_state.pop("pending_dicom_meta", None)
    if pending_meta:
        for key, value in pending_meta.items():
            st.session_state[f"patient_{key}"] = value
    st.session_state.setdefault("source_mode", "upload")
    st.session_state.setdefault("patient_hasta_id", "PT-2026-001")
    st.session_state.setdefault("patient_yas", 62)
    st.session_state.setdefault("patient_cinsiyet", "Belirtmek istemiyorum")

    st.sidebar.markdown("# Klinik Karar Destek Arayüzü")
    st.sidebar.caption("İnme Tespit ve Triyaj")
    st.sidebar.markdown("### Hasta bilgileri")
    patient = {
        "hasta_id": st.sidebar.text_input("Hasta ID", key="patient_hasta_id"),
        "yas": st.sidebar.number_input("Yaş", min_value=0, max_value=120, key="patient_yas"),
        "cinsiyet": st.sidebar.selectbox("Cinsiyet", ("Belirtmek istemiyorum", "Kadın", "Erkek"), key="patient_cinsiyet"),
        "protokol_no": st.sidebar.text_input("Protokol No", "PRT-2026-001"),
    }
    threshold = st.sidebar.slider("İnme karar eşiği", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
    st.sidebar.caption("P(İskemi) + P(Kanama) toplamına uygulanır.")
    inference_mode = st.sidebar.radio(
        "Çıkarım motoru",
        ("ensemble_tta", "fast"),
        format_func=lambda v: "🏆 Maksimum Doğruluk (V1+V2+V3 + TTA)" if v == "ensemble_tta" else "⚡ Hızlı Mod (Tekil V3 ~70 ms)",
    )
    ensemble_aktif = inference_mode == "ensemble_tta"
    tta_aktif = inference_mode == "ensemble_tta"

    st.sidebar.markdown("### Resmi test örneği")
    cases = get_official_cases()
    sample_columns = st.sidebar.columns(3)
    for index, (name, col) in enumerate(zip(CLASS_NAMES, sample_columns)):
        matching = [case for case in cases if int(case["label"]) == index]
        preferred = next((case for case in matching if str(case["id"]) == SAMPLE_CASE_IDS[index]), None)
        selected_sample = preferred or (matching[0] if matching else None)
        disabled = selected_sample is None
        if col.button(name, key=f"sample_{index}", disabled=disabled, use_container_width=True):
            st.session_state["selected_case"] = str(selected_sample["id"])
            st.session_state["dev_case"] = str(selected_sample["id"])
            st.session_state["dev_cls_filter"] = "Tümü"
            st.session_state["source_mode"] = "sample"
    if st.sidebar.button("Yeni görüntü yükle"):
        st.session_state["source_mode"] = "upload"
    developer_mode = st.sidebar.toggle("Geliştirici Modu", value=False)

    mode_label = "Heterojen Ensemble (DenseNet-121 ×2 + EfficientNet-B3) + 5x TTA" if ensemble_aktif else "Hızlı mod · EfficientNet-B3"
    st.markdown(
        f'<div class="hero"><h1>İnme Klinik Karar Destek</h1><div class="muted">{mode_label} triyajı · '
        'ResNet34-UNet lezyon haritalaması</div></div>',
        unsafe_allow_html=True,
    )
    source_mode = st.radio(
        "Görüntü kaynağı",
        ("upload", "sample"),
        format_func=lambda value: "Dosya yükle" if value == "upload" else "Resmi test vakası",
        horizontal=True,
        key="source_mode",
    )
    uploaded = st.file_uploader(
        "BT kesiti yükle (PNG, JPG, JPEG, DICOM)",
        type=("png", "jpg", "jpeg", "dcm"),
        key="bt_uploader",
        on_change=_on_upload_change,
    )

    # Resmi test vakası modunda (veya Geliştirici Modu açık ama henüz dosya yüklenmemişken) vaka seçimi
    if source_mode == "upload" and uploaded is None and developer_mode and cases:
        default_id = st.session_state.get("selected_case") or st.session_state.get("dev_case") or SAMPLE_CASE_IDS[2]
        st.session_state["selected_case"] = default_id
        st.session_state["dev_case"] = default_id
        source_mode = "sample"

    image = None
    case_id = "Yüklenen görüntü"
    image_token = "none"
    if source_mode == "upload" and uploaded is not None:
        raw_bytes = uploaded.getvalue()
        image_token = f"upload:{uploaded.name}:{len(raw_bytes)}"
        if uploaded.name.lower().endswith(".dcm"):
            try:
                image, dicom_meta = _read_dicom_upload(raw_bytes)
            except Exception as error:  # pydicom çok çeşitli hata türleri fırlatabilir
                st.error(f"DICOM dosyası çözümlenemedi: {error}")
                return
            file_token = f"{uploaded.name}:{len(raw_bytes)}"
            if dicom_meta and st.session_state.get("dicom_meta_token") != file_token:
                st.session_state["dicom_meta_token"] = file_token
                st.session_state["pending_dicom_meta"] = dicom_meta
                st.rerun()
            st.caption("DICOM beyin penceresi (WL 40 / WW 80) uygulandı" + (" · hasta bilgileri başlıktan dolduruldu" if dicom_meta else ""))
        else:
            image = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("Yüklenen görüntü çözümlenemedi.")
            return
        case_id = Path(uploaded.name).stem
    elif source_mode == "sample" and cases:
        all_case_by_id = {str(c["id"]): c for c in cases}
        all_ids = list(all_case_by_id)
        active_sample_id = st.session_state.get("selected_case") or st.session_state.get("dev_case") or (
            SAMPLE_CASE_IDS[2] if SAMPLE_CASE_IDS[2] in all_case_by_id else all_ids[0]
        )
        if active_sample_id not in all_case_by_id:
            active_sample_id = all_ids[0]
        chosen_sample_id = st.selectbox(
            "Aktif resmi test vakası",
            all_ids,
            index=all_ids.index(active_sample_id),
            format_func=lambda cid: f"{cid} · {CLASS_NAMES[int(all_case_by_id[cid]['label'])]} ({all_case_by_id[cid]['session']})",
        )
        if chosen_sample_id != st.session_state.get("selected_case"):
            st.session_state["selected_case"] = chosen_sample_id
            st.session_state["dev_case"] = chosen_sample_id
            st.session_state["dev_cls_filter"] = "Tümü"
        else:
            st.session_state["dev_case"] = chosen_sample_id
        selected_case = all_case_by_id[chosen_sample_id]
        image = cv2.imread(str(selected_case["path"]))
        case_id = chosen_sample_id
        image_token = f"sample:{chosen_sample_id}"

    if image is None:
        if developer_mode:
            doctor_tab, technical_tab, model_tab = st.tabs(
                ["Doktor Görünümü", "Teknik Analiz & Test Doğrulama", "Model ve Eğitim"]
            )
            with doctor_tab:
                st.info("Doktor analizi için BT kesiti yükleyin veya sol menüden resmi örnek vakalardan birini seçin.")
            with technical_tab:
                try:
                    show_technical_tab(get_engine(), threshold, ensemble_aktif, tta_aktif)
                except (FileNotFoundError, RuntimeError, ValueError) as error:
                    st.error(f"Teknik test ekranı açılamadı: {error}")
            with model_tab:
                show_model_details()
        else:
            st.info("Analiz için bir BT kesiti yükleyin veya sol menüden resmi örnek vakalardan birini seçin.")
        return

    run_analysis = st.button("Kesiti analiz et", type="primary")
    active_key = f"{image_token}:{threshold}:{inference_mode}"
    if run_analysis or st.session_state.get("analysis_key") != active_key:
        try:
            with st.spinner("Kaskad analiz çalışıyor…"):
                result, elapsed = result_for_image(image, case_id, threshold, ensemble_aktif=ensemble_aktif, tta_aktif=tta_aktif)
            st.session_state["analysis_result"] = result
            st.session_state["analysis_elapsed"] = elapsed
            st.session_state["analysis_key"] = active_key
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(f"Analiz gerçekleştirilemedi: {error}")
            return

    result = st.session_state.get("analysis_result")
    if not result:
        st.warning("Analiz henüz çalıştırılmadı.")
        return
    tabs = st.tabs(
        ["Doktor Görünümü", "Teknik Analiz & Test Doğrulama", "Model ve Eğitim"]
    ) if developer_mode else [st.container()]
    with tabs[0]:
        render_doctor(result, threshold * 100)
        st.caption(f"Çıkarım süresi: {st.session_state.get('analysis_elapsed', 0):.0f} ms · Motor: {mode_label}")
        try:
            pdf_bytes = pdf_raporu_olustur(patient, result, result["orijinal_bgr"], make_overlay(result, 0.45, True, True))
            st.download_button("📄 Radyoloji Raporunu PDF İndir", data=pdf_bytes, file_name=f"radyoloji_raporu_{case_id}.pdf", mime="application/pdf", type="primary")
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(f"PDF raporu oluşturulamadı: {error}")
    if developer_mode:
        with tabs[1]:
            try:
                show_technical_tab(
                    get_engine(),
                    threshold,
                    ensemble_aktif,
                    tta_aktif,
                    cached_result=result,
                    cached_elapsed=st.session_state.get("analysis_elapsed"),
                )
            except (FileNotFoundError, RuntimeError, ValueError) as error:
                st.error(f"Teknik test ekranı açılamadı: {error}")
        with tabs[2]:
            show_model_details()


if __name__ == "__main__":
    main()

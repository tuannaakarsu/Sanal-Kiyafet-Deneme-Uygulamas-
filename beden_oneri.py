"""
Akıllı Beden Önerisi ve Anatomik Uyum Motoru (Faz 1)
- Boy, kilo, cinsiyet, vücut tipi ve (varsa) göğüs/bel/basen ölçülerine göre EU/TR beden önerisi üretir.
- Fotoğraftaki MediaPipe iskelet noktalarını boy (cm) ile kalibre ederek tahmini vücut ölçüsü çıkarır.
- Seçilen beden ile önerilen beden arasındaki farka göre sanal giydirme motorunun (warp_clothes)
  genişlik (widen_ratio) ve etek uzunluğu (length_scale) parametrelerini dinamik olarak hesaplar.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


SIZES_ORDER = ["XS", "S", "M", "L", "XL", "XXL"]

# Standart Türkiye / Avrupa üst giyim beden tabloları (cm cinsinden vücut ölçüleri)
# Her beden için (min, ideal, max) aralıkları
SIZE_CHARTS = {
    "Kadın": {
        "XS":  {"chest": (78, 82, 85),   "waist": (60, 64, 67),   "hip": (84, 88, 91),   "shoulder": (35, 36.5, 38)},
        "S":   {"chest": (84, 87, 90),   "waist": (66, 69, 72),   "hip": (90, 93, 96),   "shoulder": (37, 38.5, 40)},
        "M":   {"chest": (89, 93, 96),   "waist": (71, 75, 78),   "hip": (95, 99, 102),  "shoulder": (39, 40.5, 42)},
        "L":   {"chest": (95, 99, 103),  "waist": (77, 82, 86),   "hip": (101, 105, 109),"shoulder": (41, 42.5, 44)},
        "XL":  {"chest": (102, 107, 112),"waist": (85, 90, 95),   "hip": (108, 113, 118),"shoulder": (43, 44.5, 46)},
        "XXL": {"chest": (111, 116, 122),"waist": (94, 100, 106), "hip": (117, 122, 128),"shoulder": (45, 47.0, 49)},
    },
    "Erkek": {
        "XS":  {"chest": (84, 88, 91),   "waist": (70, 74, 77),   "hip": (86, 90, 93),   "shoulder": (40, 41.5, 43)},
        "S":   {"chest": (90, 94, 97),   "waist": (76, 80, 83),   "hip": (91, 95, 98),   "shoulder": (42, 43.5, 45)},
        "M":   {"chest": (96, 100, 103), "waist": (82, 86, 89),   "hip": (97, 100, 103), "shoulder": (44, 45.5, 47)},
        "L":   {"chest": (102, 106, 110),"waist": (88, 92, 96),   "hip": (102, 106, 110),"shoulder": (46, 47.5, 49)},
        "XL":  {"chest": (109, 114, 119),"waist": (95, 100, 105), "hip": (109, 114, 119),"shoulder": (48, 49.5, 51)},
        "XXL": {"chest": (118, 123, 129),"waist": (104, 109, 115),"hip": (118, 123, 129),"shoulder": (50, 52.0, 54)},
    },
}

BODY_TYPE_OFFSETS = {
    "Normal / Dikdörtgen": {"chest": 0.0, "waist": 0.0, "hip": 0.0, "shoulder": 0.0},
    "Kum Saati":          {"chest": 2.0, "waist": -4.0, "hip": 3.0, "shoulder": 0.5},
    "Armut (Alt Geniş)":  {"chest": -2.0, "waist": -1.0, "hip": 5.0, "shoulder": -1.5},
    "Elma (Üst Geniş)":   {"chest": 3.5, "waist": 5.0, "hip": -1.5, "shoulder": 1.5},
    "Atletik / Geniş Omuz": {"chest": 3.0, "waist": -2.5, "hip": -1.0, "shoulder": 3.0},
}

FIT_PREFERENCE_SHIFT = {
    "Dar / Slim": -0.35,
    "Normal / Regular": 0.0,
    "Bol / Oversize": 0.45,
}

GARMENT_CUT_SHIFT = {
    "Regular": 0.0,
    "Slim": 0.35,      # Dar kalıp kıyafette kullanıcıya 1 tık büyük beden öner
    "Oversize": -0.45, # Bol kalıp kıyafette kullanıcı kendi bedeninden 1 tık küçük alabilir
    "Crop": 0.10,
}


@dataclass
class BodyMeasurements:
    height_cm: float
    weight_kg: float
    gender: str = "Kadın"
    body_type: str = "Normal / Dikdörtgen"
    fit_preference: str = "Normal / Regular"
    chest_cm: Optional[float] = None
    waist_cm: Optional[float] = None
    hip_cm: Optional[float] = None
    shoulder_cm: Optional[float] = None
    estimated_from_photo: bool = False


@dataclass
class SizeRecommendation:
    recommended_size: str
    alternative_size: Optional[str]
    confidence: float
    estimated_measurements: Dict[str, float]
    region_fits: Dict[str, Tuple[int, str]]  # {"Omuz": (94, "Tam Oturur"), ...}
    notes: List[str] = field(default_factory=list)


def estimate_measurements_from_anthropometry(profile: BodyMeasurements) -> Dict[str, float]:
    """
    Boy, kilo, cinsiyet ve vücut tipine göre antropometrik göğüs, bel, basen ve omuz ölçülerini (cm) hesaplar.
    Kullanıcı manuel ölçü girdiyse doğrudan onları korur.
    """
    h = max(140.0, min(210.0, float(profile.height_cm)))
    w = max(38.0, min(160.0, float(profile.weight_kg)))
    bmi = w / ((h / 100.0) ** 2)

    if profile.gender == "Erkek":
        base_chest = 86.0 + (bmi - 20.0) * 2.4 + (h - 175.0) * 0.18
        base_waist = 72.0 + (bmi - 20.0) * 2.7 + (h - 175.0) * 0.12
        base_hip = 88.0 + (bmi - 20.0) * 2.0 + (h - 175.0) * 0.14
        base_shoulder = 42.5 + (bmi - 20.0) * 0.55 + (h - 175.0) * 0.13
    else:
        base_chest = 82.0 + (bmi - 19.5) * 2.35 + (h - 165.0) * 0.14
        base_waist = 64.0 + (bmi - 19.5) * 2.45 + (h - 165.0) * 0.10
        base_hip = 88.0 + (bmi - 19.5) * 2.30 + (h - 165.0) * 0.14
        base_shoulder = 37.5 + (bmi - 19.5) * 0.45 + (h - 165.0) * 0.10

    offsets = BODY_TYPE_OFFSETS.get(profile.body_type, BODY_TYPE_OFFSETS["Normal / Dikdörtgen"])

    chest = profile.chest_cm if (profile.chest_cm and profile.chest_cm > 50) else (base_chest + offsets["chest"])
    waist = profile.waist_cm if (profile.waist_cm and profile.waist_cm > 40) else (base_waist + offsets["waist"])
    hip = profile.hip_cm if (profile.hip_cm and profile.hip_cm > 50) else (base_hip + offsets["hip"])
    shoulder = profile.shoulder_cm if (profile.shoulder_cm and profile.shoulder_cm > 25) else (base_shoulder + offsets["shoulder"])

    return {
        "chest": round(float(np.clip(chest, 70, 140)), 1),
        "waist": round(float(np.clip(waist, 52, 130)), 1),
        "hip": round(float(np.clip(hip, 76, 145)), 1),
        "shoulder": round(float(np.clip(shoulder, 32, 58)), 1),
        "bmi": round(float(bmi), 1),
    }


def refine_measurements_with_pose(
    measurements: Dict[str, float],
    keypoints: np.ndarray,
    height_cm: float,
) -> Dict[str, float]:
    """
    Fotoğraftaki MediaPipe iskelet noktalarından omuz-gövde oranını okuyarak
    cm cinsinden omuz genişliğini görüntüye göre kalibre eder.
    """
    if keypoints is None or len(keypoints) < 25:
        return measurements

    try:
        ls, rs = keypoints[11], keypoints[12]
        lh, rh = keypoints[23], keypoints[24]
        if min(ls[2], rs[2], lh[2], rh[2]) < 0.25:
            return measurements

        sh_w_px = float(np.linalg.norm(rs[:2] - ls[:2]))
        y_sh = float((ls[1] + rs[1]) / 2.0)
        y_hip = float((lh[1] + rh[1]) / 2.0)
        torso_h_px = max(20.0, y_hip - y_sh)

        # Anatomik olarak omuz-kalça gövde boyu toplam boyun ~%30'udur
        est_torso_cm = height_cm * 0.30
        px_per_cm = torso_h_px / max(est_torso_cm, 1.0)
        if px_per_cm > 0.5:
            # MediaPipe 11-12 eklemleri akromion iç noktasındadır (~%88 dış omuz)
            measured_sh_cm = (sh_w_px / px_per_cm) * 1.12
            if 32.0 <= measured_sh_cm <= 56.0:
                blended_sh = 0.55 * measurements["shoulder"] + 0.45 * measured_sh_cm
                measurements["shoulder"] = round(float(blended_sh), 1)
    except Exception:
        pass

    return measurements


def _region_fit_label(user_val: float, size_range: Tuple[float, float, float]) -> Tuple[int, str]:
    """Kullanıcı ölçüsünü hedef bedenin (min, ideal, max) aralığıyla kıyaslar."""
    s_min, s_ideal, s_max = size_range
    diff = user_val - s_ideal
    half_span = max(2.0, (s_max - s_min) / 2.0)

    if abs(diff) <= half_span * 0.65:
        score = int(round(98 - abs(diff) * 2.0))
        return max(88, min(99, score)), "Tam Oturur"
    elif diff < -half_span * 0.65:
        gap = abs(diff) - half_span * 0.65
        score = int(max(55, 87 - gap * 4.5))
        return score, "Hafif Bol" if gap < 4.5 else "Bol Kalır"
    else:
        gap = diff - half_span * 0.65
        score = int(max(45, 87 - gap * 5.5))
        return score, "Hafif Dar" if gap < 4.0 else "Dar Gelir"


def recommend_size(
    profile: BodyMeasurements,
    garment_cut: str = "Regular",
    keypoints: Optional[np.ndarray] = None,
) -> SizeRecommendation:
    """
    Kullanıcı profiline ve kıyafet kalıbına göre en uygun bedeni,
    bölgesel uyum yüzdelerini ve stil notlarını döndürür.
    """
    meas = estimate_measurements_from_anthropometry(profile)
    if keypoints is not None:
        meas = refine_measurements_with_pose(meas, keypoints, profile.height_cm)

    chart = SIZE_CHARTS.get(profile.gender, SIZE_CHARTS["Kadın"])

    # Her beden için ağırlıklı mesafe skoru hesapla
    scores = []
    for idx, sz in enumerate(SIZES_ORDER):
        c = chart[sz]
        # Göğüs ve omuz üst giyimde en belirleyici faktördür
        d_chest = abs(meas["chest"] - c["chest"][1]) / 4.5
        d_waist = abs(meas["waist"] - c["waist"][1]) / 5.0
        d_shoulder = abs(meas["shoulder"] - c["shoulder"][1]) / 2.2
        d_hip = abs(meas["hip"] - c["hip"][1]) / 5.5
        total_err = 0.40 * d_chest + 0.25 * d_shoulder + 0.20 * d_waist + 0.15 * d_hip
        scores.append((idx, sz, total_err))

    best_idx, best_sz, best_err = min(scores, key=lambda x: x[2])

    # Kalıp tercihi ve kıyafet kesimi kaydırması
    shift = FIT_PREFERENCE_SHIFT.get(profile.fit_preference, 0.0) + GARMENT_CUT_SHIFT.get(garment_cut, 0.0)
    adj_idx_float = np.clip(best_idx + shift, 0, len(SIZES_ORDER) - 1)
    rec_idx = int(round(adj_idx_float))
    rec_size = SIZES_ORDER[rec_idx]

    # Alternatif beden (iki beden arasındaysa)
    alt_size = None
    if abs(adj_idx_float - rec_idx) >= 0.25:
        alt_idx = int(np.clip(rec_idx + (1 if adj_idx_float > rec_idx else -1), 0, len(SIZES_ORDER) - 1))
        if alt_idx != rec_idx:
            alt_size = SIZES_ORDER[alt_idx]

    # Bölgesel uyum analizi
    rec_chart = chart[rec_size]
    region_fits = {
        "Göğüs": _region_fit_label(meas["chest"], rec_chart["chest"]),
        "Omuz": _region_fit_label(meas["shoulder"], rec_chart["shoulder"]),
        "Bel": _region_fit_label(meas["waist"], rec_chart["waist"]),
        "Basen": _region_fit_label(meas["hip"], rec_chart["hip"]),
    }

    avg_score = np.mean([v[0] for v in region_fits.values()])
    confidence = round(float(np.clip(avg_score / 100.0, 0.65, 0.98)), 2)

    notes = []
    if garment_cut == "Oversize":
        notes.append("Ürün **Oversize (Bol)** kesimdir; dökümlü bir duruş için kendi bedeniniz veya daha toplu duruş için 1 beden küçüğü uygundur.")
    elif garment_cut == "Slim":
        notes.append("Ürün **Slim Fit (Dar)** kesimdir; vücudu sarmaması için 1 beden büyük tercih edilebilir.")
    elif garment_cut == "Crop":
        notes.append("Ürün **Crop (Kısa)** kesimdir; etek ucu göbek/bel hizasında kalacaktır.")

    if profile.height_cm >= 180 and profile.gender == "Kadın":
        notes.append("Boyunuz ortalamanın üzerinde olduğu için standart boy tişörtler belinizde biraz daha kısa durabilir.")
    elif profile.height_cm <= 158:
        notes.append("Boyunuz nedeniyle standart kesim üstler kalça hizasına kadar uzanabilir.")

    if alt_size:
        notes.append(f"Ölçüleriniz **{rec_size}** ve **{alt_size}** sınırındadır; daha rahat bir kalıp için **{alt_size}** seçebilirsiniz.")

    return SizeRecommendation(
        recommended_size=rec_size,
        alternative_size=alt_size,
        confidence=confidence,
        estimated_measurements=meas,
        region_fits=region_fits,
        notes=notes,
    )


def compute_fit_warp_params(
    selected_size: str,
    recommended_size: str,
    garment_cut: str = "Regular",
    base_widen_ratio: float = 0.24,
) -> Tuple[float, float]:
    """
    Kullanıcının sanal deneme için seçtiği beden ile önerilen beden arasındaki farka göre
    giydirme motorunun widen_ratio (omuz/gövde genişliği) ve length_scale (etek boyu) değerlerini döndürür.
    """
    try:
        sel_i = SIZES_ORDER.index(selected_size)
        rec_i = SIZES_ORDER.index(recommended_size)
        step_diff = sel_i - rec_i  # +1: 1 beden büyük, -1: 1 beden küçük
    except ValueError:
        step_diff = 0

    cut_widen_bonus = {"Slim": -0.04, "Regular": 0.0, "Oversize": 0.07, "Crop": 0.0}.get(garment_cut, 0.0)
    cut_len_scale = {"Slim": 0.98, "Regular": 1.0, "Oversize": 1.08, "Crop": 0.80}.get(garment_cut, 1.0)

    widen_ratio = float(np.clip(base_widen_ratio + cut_widen_bonus + step_diff * 0.055, 0.10, 0.44))
    length_scale = float(np.clip(cut_len_scale + step_diff * 0.05, 0.72, 1.22))
    return widen_ratio, length_scale


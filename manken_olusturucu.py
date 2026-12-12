"""
Kişiselleştirilmiş Parametrik Manken (Avatar) Oluşturucu (Faz 2)
- Kullanıcının seçtiği Cinsiyet, Boy (cm), Kilo (kg), Vücut Tipi ve Ten Tonuna göre
  temel stüdyo mankenini anatomik olarak yeniden şekillendirir (Parametric Body Reshaping).
- Baş ve yüz oranlarını koruyarak yalnızca omuz, göğüs, bel, kalça ve boy oranlarını
  cv2.remap ile pürüzsüz değiştirir; ten tonunu CIE LAB uzayında uygular.
"""

import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from beden_oneri import BodyMeasurements, estimate_measurements_from_anthropometry


MANNEQUIN_DIR = os.path.join(os.path.dirname(__file__), "assets", "mannequins")

SKIN_TONE_TARGETS = {
    "Doğal (Varsayılan)": None,
    "Çok Açık":  (182.0, 134.0, 134.0),
    "Açık / Buğday": (164.0, 137.0, 142.0),
    "Orta / Esmer": (140.0, 141.0, 148.0),
    "Bronz":     (118.0, 144.0, 152.0),
    "Koyu":      (86.0, 142.0, 146.0),
}

# Temel manken şablonlarının referans orta beden ölçüleri (cm)
BASE_REF_MEASUREMENTS = {
    "Kadın": {"height": 168.0, "chest": 88.0, "waist": 68.0, "hip": 94.0, "shoulder": 39.0},
    "Erkek": {"height": 178.0, "chest": 99.0, "waist": 84.0, "hip": 99.0, "shoulder": 45.5},
}


def get_base_mannequin_path(gender: str) -> str:
    fname = "male_base.png" if gender == "Erkek" else "female_base.png"
    return os.path.join(MANNEQUIN_DIR, fname)


def _apply_skin_tone(bgr: np.ndarray, skin_tone: str, body_parser=None) -> np.ndarray:
    target_lab = SKIN_TONE_TARGETS.get(skin_tone)
    if target_lab is None or body_parser is None or not getattr(body_parser, "available", False):
        return bgr

    parse_map = body_parser.parse(bgr)
    if parse_map is None:
        return bgr

    # 2: LBL_SKIN, 3: LBL_FACE
    skin_mask = ((parse_map == 2) | (parse_map == 3)).astype(np.uint8)
    if np.sum(skin_mask) < 200:
        return bgr

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cur_pts = lab[skin_mask > 0]
    cur_l = float(np.median(cur_pts[:, 0]))
    cur_a = float(np.median(cur_pts[:, 1]))
    cur_b = float(np.median(cur_pts[:, 2]))

    dl = target_lab[0] - cur_l
    da = target_lab[1] - cur_a
    db = target_lab[2] - cur_b

    alpha = cv2.GaussianBlur(skin_mask.astype(np.float32), (9, 9), 2.5)[:, :, None]
    shifted = lab.copy()
    shifted[:, :, 0] = np.clip(shifted[:, :, 0] + dl * 0.85, 10.0, 245.0)
    shifted[:, :, 1] = np.clip(shifted[:, :, 1] + da * 0.80, 0.0, 255.0)
    shifted[:, :, 2] = np.clip(shifted[:, :, 2] + db * 0.80, 0.0, 255.0)

    shifted_bgr = cv2.cvtColor(shifted.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    out = alpha * shifted_bgr + (1.0 - alpha) * bgr.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_custom_mannequin(
    profile: BodyMeasurements,
    skin_tone: str = "Doğal (Varsayılan)",
    pose_estimator=None,
    body_parser=None,
) -> Tuple[Optional[Image.Image], Dict[str, float]]:
    """
    Kullanıcının profiline göre kişiselleştirilmiş manken görseli üretir.
    Döndürür: (PIL.Image, hesaplanan_ölçüler_dict)
    """
    meas = estimate_measurements_from_anthropometry(profile)
    base_path = get_base_mannequin_path(profile.gender)
    if not os.path.exists(base_path):
        return None, meas

    try:
        base_rgb = np.array(Image.open(base_path).convert("RGB"))
        base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None, meas

    h, w = base_bgr.shape[:2]
    ref = BASE_REF_MEASUREMENTS.get(profile.gender, BASE_REF_MEASUREMENTS["Kadın"])

    # Ölçek oranları (aşırı gerçek dışı bozulmayı önlemek için güvenli aralıkta sınırlı)
    s_sh = float(np.clip(meas["shoulder"] / ref["shoulder"], 0.84, 1.24))
    s_ch = float(np.clip(meas["chest"] / ref["chest"], 0.82, 1.28))
    s_wa = float(np.clip(meas["waist"] / ref["waist"], 0.78, 1.34))
    s_hi = float(np.clip(meas["hip"] / ref["hip"], 0.82, 1.30))
    s_h = float(np.clip(profile.height_cm / ref["height"], 0.90, 1.12))

    # İskelet noktalarından dikey anatomik referansları bul (varsayılan oranlar yedekli)
    y_sh = h * 0.27
    y_hip = h * 0.56
    cx = w * 0.50

    if pose_estimator is not None and getattr(pose_estimator, "available", False):
        res_kp = pose_estimator.get_keypoints(base_bgr)
        if res_kp is not None and res_kp[0] is not None and len(res_kp[0]) >= 25:
            kpts = res_kp[0]
            if kpts[11][2] > 0.3 and kpts[12][2] > 0.3:
                y_sh = float((kpts[11][1] + kpts[12][1]) / 2.0)
                cx = float((kpts[11][0] + kpts[12][0]) / 2.0)
            if kpts[23][2] > 0.3 and kpts[24][2] > 0.3:
                y_hip = float((kpts[23][1] + kpts[24][1]) / 2.0)

    torso_h = max(40.0, y_hip - y_sh)

    # Dikey eksen boyunca pürüzsüz yatay ölçek profili (baş ve boyun sabit 1.0 kalır)
    y_anchors = np.array([
        0.0,
        max(1.0, y_sh - torso_h * 0.18),
        y_sh,
        y_sh + torso_h * 0.25,
        y_sh + torso_h * 0.62,
        y_hip,
        min(float(h - 1), y_hip + torso_h * 0.60),
        float(h - 1),
    ], dtype=np.float32)

    x_scales = np.array([
        1.0,
        1.0,
        s_sh,
        s_ch,
        s_wa,
        s_hi,
        0.5 * (s_hi + 1.0),
        1.0,
    ], dtype=np.float32)

    y_coords = np.arange(h, dtype=np.float32)
    row_scales = np.interp(y_coords, y_anchors, x_scales)
    # Hafif Gaussian yumuşatma ile geçişleri tamamen pürüzsüz yap
    row_scales = cv2.GaussianBlur(row_scales.reshape(-1, 1), (1, 31), 8.0).ravel()

    # Ters haritalama (inverse mapping): dst_x = cx + (src_x - cx) * scale  =>  src_x = cx + (dst_x - cx) / scale
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), y_coords)
    map_x = cx + (grid_x - cx) / row_scales[:, None]

    # Boy farkına göre boyun altı gövde/bacak dikey ölçeklemesi (kafa oranını koruyarak)
    y_neck_anchor = max(10.0, y_sh - torso_h * 0.15)
    map_y = np.where(
        grid_y > y_neck_anchor,
        y_neck_anchor + (grid_y - y_neck_anchor) / s_h,
        grid_y,
    ).astype(np.float32)

    reshaped = cv2.remap(
        base_bgr,
        map_x.astype(np.float32),
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if skin_tone != "Doğal (Varsayılan)":
        reshaped = _apply_skin_tone(reshaped, skin_tone, body_parser=body_parser)

    rgb = cv2.cvtColor(reshaped, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), meas

"""
mesh_warp.py - Faz 2: Vektörize Mesh Warp (cv2.remap), Bükülebilir Eğrisel Kol & Yaw Dönüş Motoru
- Gövde: 8x6 kontrol ızgaralı anatomik mesh + 35°-70° yaw açısında eliptik silindir sarma + yönlü gölge
- Kol  : Omuz -> Dirsek -> Bilek boyunca tek parça eğrisel (Bezier) silindirik mesh (dirsek basamağı yok)
- Yaw  : Omuz/gövde oranı, burun ofseti ve omuz z-farkından dönüş açısı tahmini + >70° yumuşak sönümleme
"""
import cv2
import numpy as np


def estimate_body_yaw(keypoints: np.ndarray, keypoints_z: np.ndarray = None) -> tuple:
    """
    Kişinin kameraya göre yatay dönüş açısını (yaw_deg: 0=tam ön, 90=tam profil)
    ve dönüş yönünü (yaw_dir: -1 sol, +1 sağ) tahmin eder.
    Döndürür: (yaw_deg: float, yaw_dir: float, fade_alpha: float)
    """
    if keypoints is None or len(keypoints) < 25:
        return 0.0, 0.0, 1.0

    ls = keypoints[11, :2]
    rs = keypoints[12, :2]
    lh = keypoints[23, :2]
    rh = keypoints[24, :2]

    sh_w = float(np.linalg.norm(rs - ls))
    y_sh = float((ls[1] + rs[1]) * 0.5)
    y_hip = float((lh[1] + rh[1]) * 0.5)
    torso_h = max(30.0, abs(y_hip - y_sh))

    # 1. Omuz/gövde en-boy oranı: Tam önden ~0.62-0.78, 60° yanda ~0.35, 80° profilde <0.22
    ratio = sh_w / torso_h
    cos_est = float(np.clip(ratio / 0.62, 0.0, 1.0))
    yaw_ratio = float(np.degrees(np.arccos(cos_est)))

    # 2. Burun - omuz ortası yatay kayması (yön + açı desteği)
    sh_cx = float((ls[0] + rs[0]) * 0.5)
    yaw_dir = 0.0
    yaw_nose = 0.0
    if keypoints[0, 2] > 0.25 and sh_w > 10.0:
        nose_off = (float(keypoints[0, 0]) - sh_cx) / max(sh_w, torso_h * 0.35)
        yaw_dir = float(np.clip(nose_off * 1.5, -1.0, 1.0))
        yaw_nose = float(np.clip(abs(nose_off) * 75.0, 0.0, 85.0))

    # 3. Omuz z-derinlik farkı (MediaPipe z)
    yaw_z = 0.0
    if keypoints_z is not None and len(keypoints_z) >= 13:
        dz = float(keypoints_z[12] - keypoints_z[11])
        # MediaPipe z omuz genişliği ölçeğinde normalize edilmiştir
        yaw_z = float(np.clip(abs(dz) * 95.0, 0.0, 85.0))
        if abs(yaw_dir) < 0.15 and abs(dz) > 0.05:
            yaw_dir = 1.0 if dz > 0 else -1.0

    # Ağırlıklı birleşim (ratio en güvenilir, z ve burun destekleyici)
    if keypoints_z is not None:
        yaw_deg = 0.55 * yaw_ratio + 0.25 * yaw_z + 0.20 * yaw_nose
    else:
        yaw_deg = 0.70 * yaw_ratio + 0.30 * yaw_nose

    yaw_deg = float(np.clip(yaw_deg, 0.0, 90.0))

    # Yaw > 68° ise kıyafeti yumuşakça söndür (70° -> 1.0, 85° -> 0.0)
    if yaw_deg <= 68.0:
        fade_alpha = 1.0
    elif yaw_deg >= 84.0:
        fade_alpha = 0.0
    else:
        fade_alpha = float((84.0 - yaw_deg) / 16.0)

    return yaw_deg, yaw_dir, fade_alpha


def _build_grid_remap(
    src_patch_h: int,
    src_patch_w: int,
    dst_grid: np.ndarray,
    out_w: int,
    out_h: int,
    yaw_deg: float = 0.0,
    yaw_dir: float = 0.0,
):
    """
    dst_grid: (rows, cols, 2) hedef görüntü koordinatları (x, y).
    Her hücre (2 üçgen) üzerinde hızlı vektörize ters eşleme (map_x, map_y) kurar.
    """
    rows, cols = dst_grid.shape[:2]
    map_x = np.full((out_h, out_w), -1.0, dtype=np.float32)
    map_y = np.full((out_h, out_w), -1.0, dtype=np.float32)

    # Kaynak grid UV koordinatları; 35°-70° yaw açısında eliptik silindir sarması uygula
    u_lin = np.linspace(0.0, 1.0, cols, dtype=np.float32)
    if yaw_deg > 35.0:
        cyl_strength = float(np.clip((yaw_deg - 35.0) / 35.0, 0.0, 1.0))
        # Eliptik silindir foreshortening: kenarlarda kumaş daha sık sarılır
        u_cyl = 0.5 + 0.5 * np.sin((u_lin - 0.5) * np.pi)
        u_src = (1.0 - cyl_strength * 0.65) * u_lin + (cyl_strength * 0.65) * u_cyl
    else:
        u_src = u_lin
    v_src = np.linspace(0.0, 1.0, rows, dtype=np.float32)

    src_x_vals = u_src * (src_patch_w - 1)
    src_y_vals = v_src * (src_patch_h - 1)

    for r in range(rows - 1):
        for c in range(cols - 1):
            # 4 köşe (tl, tr, br, bl)
            dq = np.array([
                dst_grid[r, c],
                dst_grid[r, c + 1],
                dst_grid[r + 1, c + 1],
                dst_grid[r + 1, c],
            ], dtype=np.float32)
            sq = np.array([
                [src_x_vals[c], src_y_vals[r]],
                [src_x_vals[c + 1], src_y_vals[r]],
                [src_x_vals[c + 1], src_y_vals[r + 1]],
                [src_x_vals[c], src_y_vals[r + 1]],
            ], dtype=np.float32)

            x_min = max(0, int(np.floor(dq[:, 0].min())))
            x_max = min(out_w - 1, int(np.ceil(dq[:, 0].max())))
            y_min = max(0, int(np.floor(dq[:, 1].min())))
            y_max = min(out_h - 1, int(np.ceil(dq[:, 1].max())))
            if x_max <= x_min or y_max <= y_min:
                continue

            # Dörtgenin ters homografisi (dst -> src) yalnızca bu hücre bbox'ı içinde hesaplanır (çok hızlı!)
            try:
                M_inv = cv2.getPerspectiveTransform(dq, sq)
            except cv2.error:
                continue

            sub_w = x_max - x_min + 1
            sub_h = y_max - y_min + 1
            cell_mask = np.zeros((sub_h, sub_w), dtype=np.uint8)
            dq_local = np.round(dq - np.array([x_min, y_min], dtype=np.float32)).astype(np.int32)
            cv2.fillConvexPoly(cell_mask, dq_local, 255)
            ys_l, xs_l = np.where(cell_mask > 0)
            if len(xs_l) == 0:
                continue

            gx = (xs_l + x_min).astype(np.float32)
            gy = (ys_l + y_min).astype(np.float32)
            denom = M_inv[2, 0] * gx + M_inv[2, 1] * gy + M_inv[2, 2]
            denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
            sx = (M_inv[0, 0] * gx + M_inv[0, 1] * gy + M_inv[0, 2]) / denom
            sy = (M_inv[1, 0] * gx + M_inv[1, 1] * gy + M_inv[1, 2]) / denom

            map_x[ys_l + y_min, xs_l + x_min] = sx
            map_y[ys_l + y_min, xs_l + x_min] = sy

    return map_x, map_y


def mesh_warp_torso(
    torso_img: np.ndarray,
    torso_mask: np.ndarray,
    src_rect: tuple,
    dst_tl: np.ndarray,
    dst_tr: np.ndarray,
    dst_br: np.ndarray,
    dst_bl: np.ndarray,
    out_w: int,
    out_h: int,
    yaw_deg: float = 0.0,
    yaw_dir: float = 0.0,
    rows: int = 8,
    cols: int = 6,
):
    """
    Gövdeyi 8x6 anatomik kavisli mesh ile warp eder:
    - Omuz/yaka ve bel kıvrımını yumuşak takip eder (düz karton görünümünü yok eder)
    - 35°-70° yan dönüşte eliptik silindir sarma + yönlü hacim gölgesi uygular.
    """
    sx1, sy1, sx2, sy2 = [int(v) for v in src_rect]
    sx1 = max(0, sx1)
    sy1 = max(0, sy1)
    sx2 = min(torso_img.shape[1], max(sx1 + 2, sx2))
    sy2 = min(torso_img.shape[0], max(sy1 + 2, sy2))

    patch_img = torso_img[sy1:sy2, sx1:sx2]
    patch_msk = torso_mask[sy1:sy2, sx1:sx2]
    ph, pw = patch_img.shape[:2]

    # 8x6 hedef ızgarası oluştur (doğal bel kıvrımı + hafif göğüs/omuz kavisi)
    dst_grid = np.zeros((rows, cols, 2), dtype=np.float32)
    vs = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    us = np.linspace(0.0, 1.0, cols, dtype=np.float32)

    for r, v in enumerate(vs):
        left_pt = (1.0 - v) * dst_tl + v * dst_bl
        right_pt = (1.0 - v) * dst_tr + v * dst_br
        # Doğal anatomik bel daralması (v ~ 0.62 civarı hafif kavis)
        waist_pinch = float(np.sin(v * np.pi) * 0.025)
        span = right_pt - left_pt
        left_pt = left_pt + span * waist_pinch
        right_pt = right_pt - span * waist_pinch

        for c, u in enumerate(us):
            pt = (1.0 - u) * left_pt + u * right_pt
            # Göğüs/omuz orta hattında hafif 3B dışbükeylik
            arch = float(np.sin(u * np.pi) * np.sin(v * np.pi) * 3.0)
            pt[1] += arch
            dst_grid[r, c] = pt

    map_x, map_y = _build_grid_remap(ph, pw, dst_grid, out_w, out_h, yaw_deg=yaw_deg, yaw_dir=yaw_dir)
    valid = (map_x >= 0.0) & (map_y >= 0.0)

    w_img = cv2.remap(patch_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w_msk = cv2.remap(patch_msk, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    w_msk[~valid] = 0
    w_msk = (w_msk > 80).astype(np.uint8) * 255

    # Yan dönüşte (yaw > 30°) uzak kenara doğru hacimli silindir gölgesi ekle
    if yaw_deg > 25.0 and np.any(w_msk > 0):
        ys, xs = np.where(w_msk > 0)
        x_l, x_r = float(xs.min()), float(xs.max())
        if x_r > x_l + 10:
            x_norm = np.clip((np.arange(out_w, dtype=np.float32) - x_l) / (x_r - x_l), 0.0, 1.0)
            cyl_strength = float(np.clip((yaw_deg - 25.0) / 45.0, 0.0, 1.0))
            # Silindirik Lambertian gölge: kenarlar ve dönülen uzak taraf hafif koyulaşır
            cyl_shade = 0.86 + 0.14 * np.sin(x_norm * np.pi)
            if abs(yaw_dir) > 0.1:
                dir_bias = (x_norm if yaw_dir < 0 else (1.0 - x_norm))
                cyl_shade = cyl_shade * (1.0 - cyl_strength * 0.16 * (1.0 - dir_bias))
            w_img_f = w_img.astype(np.float32) * cyl_shade[None, :, None]
            w_img = np.clip(w_img_f, 0, 255).astype(np.uint8)

    w_img = cv2.bitwise_and(w_img, w_img, mask=w_msk)
    return w_img, w_msk


def mesh_warp_curved_arm(
    canon_arm: np.ndarray,
    p_sh: np.ndarray,
    p_el: np.ndarray,
    p_wr: np.ndarray,
    hw_sh: float,
    hw_el: float,
    hw_wr: float,
    out_w: int,
    out_h: int,
    has_forearm: bool = True,
    rows: int = 10,
    cols: int = 4,
):
    """
    Omuz -> Dirsek -> Bilek boyunca tek parça eğrisel (bükülebilir silindir) kol mesh'i.
    Üst kol ve ön kol arasında sert dikdörtgen basamak oluşturmaz; dirsekte yumuşak kavis ve
    hafif kırışıklık/silindir gölgesi uygular.
    """
    ah, aw = canon_arm.shape[:2]
    p0 = np.array(p_sh, dtype=np.float32)
    p1 = np.array(p_el, dtype=np.float32)
    p2 = np.array(p_wr, dtype=np.float32) if has_forearm else p1

    # Eğer ön kol yoksa sadece omuz -> dirsek arası tek segment
    if not has_forearm:
        p2 = p1
        p1 = 0.5 * (p0 + p2)
        hw_wr = hw_el

    # Dirsek bükülme açısını hesapla (kırışıklık gölgesi için)
    v1 = p1 - p0
    v2 = p2 - p1
    l1 = max(1e-4, float(np.linalg.norm(v1)))
    l2 = max(1e-4, float(np.linalg.norm(v2)))
    u1, u2 = v1 / l1, v2 / l2
    bend_cos = float(np.clip(np.dot(u1, u2), -1.0, 1.0))

    # Kavisli merkez omurga noktaları (Quadratic Bezier / yumuşatılmış dirsek)
    ts = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    spine = np.zeros((rows, 2), dtype=np.float32)
    widths = np.zeros(rows, dtype=np.float32)

    for i, t in enumerate(ts):
        # Parçalı doğrusal + Bezier karışımı (%70 gerçek dirsek konumu + %30 yumuşak kavis)
        bez = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
        if t <= 0.5:
            lt = t * 2.0
            lin = (1 - lt) * p0 + lt * p1
            widths[i] = (1 - lt) * hw_sh + lt * hw_el
        else:
            lt = (t - 0.5) * 2.0
            lin = (1 - lt) * p1 + lt * p2
            widths[i] = (1 - lt) * hw_el + lt * hw_wr
        spine[i] = 0.65 * lin + 0.35 * bez

    # Her satır için teğet ve normal vektörü hesapla (tutarlı yönlü)
    dst_grid = np.zeros((rows, cols, 2), dtype=np.float32)
    us = np.linspace(-1.0, 1.0, cols, dtype=np.float32)
    prev_n = None

    for i in range(rows):
        t = ts[i]
        if i == 0:
            tan = spine[1] - spine[0]
        elif i == rows - 1:
            tan = spine[-1] - spine[-2]
        else:
            tan = spine[i + 1] - spine[i - 1]
        tlen = max(1e-4, float(np.linalg.norm(tan)))
        tan = tan / tlen
        n = np.array([-tan[1], tan[0]], dtype=np.float32)
        if prev_n is not None and float(np.dot(n, prev_n)) < 0.0:
            n = -n
        prev_n = n
        # Omuz başını 90° düz kutu yerine anatomik yuvarlak kubbe şeklinde kavisle (t < 0.24)
        cap_factor = max(0.0, 1.0 - t / 0.24)
        w_eff = widths[i] * (1.0 - 0.16 * cap_factor)
        for c, u in enumerate(us):
            cap_drop = (u * u) * widths[0] * 0.58 * cap_factor
            dst_grid[i, c] = spine[i] + n * (u * w_eff) + tan * cap_drop

    map_x, map_y = _build_grid_remap(ah, aw, dst_grid, out_w, out_h, yaw_deg=0.0)
    valid = (map_x >= 0.0) & (map_y >= 0.0)

    w_img = cv2.remap(canon_arm, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w_msk = (valid.astype(np.uint8)) * 255

    # Silindirik kol hacim gölgesi + dirsek bükülme kıvrım gölgesi
    if np.any(valid):
        u_shade = np.clip(map_x / max(float(aw - 1), 1.0), 0.0, 1.0)
        cyl = 0.88 + 0.12 * np.sin(u_shade * np.pi)
        # Dirsek büküldükçe (bend_cos < 0.7) orta bölgede hafif kıvrım gölgesi
        if bend_cos < 0.75:
            v_norm = np.clip(map_y / max(float(ah - 1), 1.0), 0.0, 1.0)
            fold = np.exp(-((v_norm - 0.5) / 0.12) ** 2) * (0.75 - bend_cos) * 0.12
            cyl = cyl * (1.0 - fold)
        w_img = np.clip(w_img.astype(np.float32) * cyl[:, :, None], 0, 255).astype(np.uint8)

    w_img = cv2.bitwise_and(w_img, w_img, mask=w_msk)
    return w_img, w_msk


class OrientationStateMachine:
    """
    Faz 4A.3: Ön / Yan / Arka (FRONT / SIDE / BACK) yön durumu makinesi + histerezis.
    - Arkaya dönüldüğünde (yüz görünürlüğü düşük veya baş bölgesinde saç baskın / yüz ≈ 0)
      kıyafeti tamamen gizler (alfa -> 0), siyah leke veya ön yüz çizimini engeller.
    - 52°–72° yan dönüşte alfayı kademeli düşürür, >=72° tam profilde gizler.
    """
    def __init__(self, hysteresis_frames: int = 2, ramp_step: float = 0.28):
        self.state = "FRONT"
        self._cand_state = "FRONT"
        self._cand_count = 0
        self.hysteresis_frames = int(max(1, hysteresis_frames))
        self.ramp_step = float(ramp_step)
        self.current_alpha = 1.0

    def reset(self):
        self.state = "FRONT"
        self._cand_state = "FRONT"
        self._cand_count = 0
        self.current_alpha = 1.0

    def _detect_back(self, keypoints: np.ndarray, parse_map: np.ndarray = None) -> bool:
        if keypoints is None or len(keypoints) < 13:
            return False
        # 1. Yüz landmark görünürlüğü (burun 0, gözler 2/5, ağız 9/10)
        face_vis = [float(keypoints[i, 2]) for i in (0, 2, 5, 9, 10) if len(keypoints) > i]
        nose_v = float(keypoints[0, 2])
        mean_fv = float(np.mean(face_vis)) if face_vis else 0.0
        low_face_lm = (nose_v < 0.35 and mean_fv < 0.32)

        # 2. BodyParser baş bölgesi kontrolü: saç (1) baskın ve yüz (3) ≈ 0 ise sırt dönük
        hair_dom_back = False
        if parse_map is not None:
            hp, wp = parse_map.shape[:2]
            y_sh = int(np.clip((keypoints[11, 1] + keypoints[12, 1]) * 0.5, 10, hp - 1))
            sh_cx = int(np.clip((keypoints[11, 0] + keypoints[12, 0]) * 0.5, 10, wp - 1))
            sh_w = max(24, int(np.linalg.norm(keypoints[12, :2] - keypoints[11, :2])))
            y1 = max(0, y_sh - int(sh_w * 1.15))
            x1 = max(0, sh_cx - int(sh_w * 0.55))
            x2 = min(wp, sh_cx + int(sh_w * 0.55))
            if y_sh > y1 + 10 and x2 > x1 + 10:
                head_roi = parse_map[y1:y_sh, x1:x2]
                face_px = int(np.sum(head_roi == 3))
                hair_px = int(np.sum(head_roi == 1))
                tot_head = face_px + hair_px
                if tot_head > 60 and (face_px / float(tot_head) < 0.12) and (hair_px > 60):
                    hair_dom_back = True

        return low_face_lm or hair_dom_back

    def update(self, keypoints: np.ndarray, keypoints_z: np.ndarray = None, parse_map: np.ndarray = None):
        yaw_deg, yaw_dir, _ = estimate_body_yaw(keypoints, keypoints_z=keypoints_z)
        is_back = self._detect_back(keypoints, parse_map=parse_map)

        if is_back:
            raw_state = "BACK"
        elif yaw_deg >= 35.0:
            raw_state = "SIDE"
        else:
            raw_state = "FRONT"

        if raw_state == self.state:
            self._cand_state = raw_state
            self._cand_count = 0
        else:
            if raw_state == self._cand_state:
                self._cand_count += 1
            else:
                self._cand_state = raw_state
                self._cand_count = 1
            if self._cand_count >= self.hysteresis_frames:
                self.state = raw_state
                self._cand_count = 0

        # Hedef alfa hesabı
        if self.state == "BACK":
            target_alpha = 0.0
        elif self.state == "SIDE":
            if yaw_deg <= 52.0:
                target_alpha = 1.0
            elif yaw_deg >= 72.0:
                target_alpha = 0.0
            else:
                target_alpha = float((72.0 - yaw_deg) / 20.0)
        else:
            target_alpha = 1.0

        # Yumuşak geçiş (~250 ms)
        diff = target_alpha - self.current_alpha
        if abs(diff) <= self.ramp_step:
            self.current_alpha = target_alpha
        else:
            self.current_alpha += self.ramp_step if diff > 0 else -self.ramp_step
        self.current_alpha = float(np.clip(self.current_alpha, 0.0, 1.0))

        return self.state, yaw_deg, self.current_alpha


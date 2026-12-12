import os
import cv2
import numpy as np


# Windows üzerinde klasör yolunda Türkçe/özel karakter ("ı", "ş" vb.) varsa
# MediaPipe C++ binarypb dosyasını bulamaz ve hata verir.
# Bunu 8.3 kısa yol (short path) ile çözüyoruz:
if os.name == "nt":
    try:
        import ctypes
        import mediapipe.python.solution_base as _sb
        if not getattr(_sb.SolutionBase, "_short_path_patched", False):
            _orig_sb_init = _sb.SolutionBase.__init__
            def _safe_sb_init(self, binary_graph_path=None, graph_config=None, *args, **kwargs):
                root_path = os.sep.join(os.path.abspath(_sb.__file__).split(os.sep)[:-3])
                buf = ctypes.create_unicode_buffer(500)
                if ctypes.windll.kernel32.GetShortPathNameW(root_path, buf, 500) > 0:
                    from mediapipe.python._framework_bindings import resource_util
                    resource_util.set_resource_dir(buf.value)
                return _orig_sb_init(self, binary_graph_path=binary_graph_path, graph_config=graph_config, *args, **kwargs)
            _sb.SolutionBase.__init__ = _safe_sb_init
            _sb.SolutionBase._short_path_patched = True
    except Exception:
        pass

import mediapipe as mp


import math
import time


class OneEuroFilter:
    """
    Canlı video keypoint titremesini önleyen One Euro Filter:
    - Yavaş/sabit duruşta güçlü yumuşatma (titreme sıfıra yakın)
    - Hızlı harekette düşük gecikme (kollar/gövde geriden gelmez)
    - Visibility düşükse son iyi değeri sönümleyerek korur.
    """
    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.015, d_cutoff: float = 1.0, vis_thresh: float = 0.30):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.vis_thresh = float(vis_thresh)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def __call__(self, kps: np.ndarray, t: float = None) -> np.ndarray:
        if t is None:
            t = time.perf_counter()
        kps = kps.astype(np.float32).copy()
        if self.x_prev is None or self.x_prev.shape != kps.shape:
            self.x_prev = kps.copy()
            self.dx_prev = np.zeros_like(kps[:, :2], dtype=np.float32)
            self.t_prev = t
            return kps

        dt = max(1e-3, min(0.25, t - self.t_prev))
        self.t_prev = t

        xy = kps[:, :2]
        vis = kps[:, 2:3]
        prev_xy = self.x_prev[:, :2]

        # Görünürlüğü düşük eklemlerde son güvenilir konuma doğru sönümle
        low_vis = (vis < self.vis_thresh)
        xy_eff = np.where(low_vis, 0.85 * prev_xy + 0.15 * xy, xy)

        dx = (xy_eff - prev_xy) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        xy_hat = a_x * xy_eff + (1.0 - a_x) * prev_xy

        out = kps.copy()
        out[:, :2] = xy_hat
        out[:, 2:3] = 0.6 * vis + 0.4 * self.x_prev[:, 2:3]

        self.x_prev = out.copy()
        self.dx_prev = dx_hat
        return out


class PoseEstimator:
    def __init__(self, static_image_mode=True, model_complexity=None, fast_live=False):
        self.mp_pose = None
        self.pose = None
        self.face_detector = None
        self.mp_drawing = None
        self.available = False
        self.error_message = ""
        self.fast_live = bool(fast_live)
        self.last_z = None

        if model_complexity is None:
            model_complexity = 0 if self.fast_live else 1
        if self.fast_live:
            static_image_mode = False

        try:
            self.mp_pose = mp.solutions.pose
            try:
                self.pose = self.mp_pose.Pose(
                    static_image_mode=static_image_mode,
                    model_complexity=int(model_complexity),
                    smooth_landmarks=(not static_image_mode),
                )
            except Exception:
                # Lite modeli indirilemezse yereldeki model_complexity=1'e otomatik dus
                self.pose = self.mp_pose.Pose(
                    static_image_mode=static_image_mode,
                    model_complexity=1,
                    smooth_landmarks=(not static_image_mode),
                )
            if (not self.fast_live) and hasattr(mp.solutions, "face_detection"):
                self.face_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.4
                )
            self.mp_drawing = mp.solutions.drawing_utils
            self.available = True
        except Exception as exc:
            self.error_message = str(exc)

    def get_keypoints(self, image):
        if not self.available or self.pose is None:
            return None

        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Canlı video modu: tek geçişli Lite Pose (TTA ve face_detector kapalı, ~5-6x daha hızlı)
        if self.fast_live:
            res = self.pose.process(image_rgb)
            if not res.pose_landmarks:
                return None
            kps = self._landmarks_to_array(res.pose_landmarks, w, h)
            self.last_z = np.array([lm.z for lm in res.pose_landmarks.landmark], dtype=np.float32)
            return kps, res.pose_landmarks

        # 1. Öncelikle tam görsel üzerinde iskelet tespiti (kırpma kaynaklı omuz/kalça kaymasını önler)
        kps_full, lms_full = self._process_tta(image_rgb)

        # 2. Kalabalık arka plan kontrolü: Eğer görselde belirgin bir ön plan yüzü varsa
        # ve tam görsel iskeleti bu yüzden çok uzaktaki bir arka plan kişisine kilitlendiyse kırparak odaklan
        if self.face_detector is not None:
            try:
                face_res = self.face_detector.process(image_rgb)
                if face_res.detections and len(face_res.detections) > 1:
                    best_face = None
                    max_area = 0.0
                    for det in face_res.detections:
                        bb = det.location_data.relative_bounding_box
                        area = (bb.width * w) * (bb.height * h)
                        if area > max_area:
                            max_area = area
                            best_face = (int(bb.xmin * w), int(bb.ymin * h), int(bb.width * w), int(bb.height * h))

                    if best_face is not None and max_area > (w * h * 0.003):
                        fx, fy, fw, fh = best_face
                        fcx, fcy = fx + fw * 0.5, fy + fh * 0.5
                        need_crop = (kps_full is None) or (
                            len(kps_full) > 0 and np.hypot(kps_full[0, 0] - fcx, kps_full[0, 1] - fcy) > fw * 1.6
                        )
                        if need_crop:
                            crop_x1 = max(0, int(fcx - fw * 3.0))
                            crop_x2 = min(w, int(fcx + fw * 3.0))
                            crop_y1 = max(0, int(fy - fh * 0.8))
                            crop_y2 = h  # Alt gövdeyi ve kalçayı ASLA kesme
                            crop = image_rgb[crop_y1:crop_y2, crop_x1:crop_x2]
                            if crop.shape[0] > 20 and crop.shape[1] > 20:
                                kps_c, lms_c = self._process_tta(crop)
                                if kps_c is not None:
                                    kps_c[:, 0] += crop_x1
                                    kps_c[:, 1] += crop_y1
                                    if lms_c is not None:
                                        for idx_lm, lm in enumerate(lms_c.landmark):
                                            lm.x = float(kps_c[idx_lm, 0]) / float(w)
                                            lm.y = float(kps_c[idx_lm, 1]) / float(h)
                                    return kps_c, lms_c
            except Exception:
                pass

        if kps_full is None:
            return None
        return kps_full, lms_full

    # MediaPipe 33 nokta için sol/sağ ayna eşleşmeleri (yatay çevirme TTA'sı için)
    _FLIP_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                   (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]

    def _landmarks_to_array(self, landmarks, w, h):
        return np.array([[lm.x * w, lm.y * h, lm.visibility] for lm in landmarks.landmark], dtype=np.float32)

    def _process_tta(self, image_rgb):
        """
        Test-Time Augmentation (TTA): Görüntü hem normal hem yatay çevrilmiş halde
        iskelet modelinden geçirilir; iki tahmin görünürlük ağırlıklı ortalanır.
        Bu, omuz/kalça noktalarındaki titremeyi ve birkaç piksellik sapmayı belirgin şekilde azaltır.
        Döndürür: (keypoints float32 [33,3] (x, y, visibility), pose_landmarks) veya (None, None)
        """
        h, w = image_rgb.shape[:2]
        res = self.pose.process(image_rgb)
        if not res.pose_landmarks:
            return None, None
        kps = self._landmarks_to_array(res.pose_landmarks, w, h)

        try:
            res_f = self.pose.process(np.ascontiguousarray(image_rgb[:, ::-1]))
            if res_f.pose_landmarks:
                kf = self._landmarks_to_array(res_f.pose_landmarks, w, h)
                kf[:, 0] = (w - 1) - kf[:, 0]
                for a, b in self._FLIP_PAIRS:
                    kf[[a, b]] = kf[[b, a]]
                # İki tahmin birbirinden çok farklıysa (yanlış eşleşme) TTA'yı uygulama
                torso = [11, 12, 23, 24]
                sw = max(np.linalg.norm(kps[11, :2] - kps[12, :2]), 1.0)
                if np.mean(np.linalg.norm(kps[torso, :2] - kf[torso, :2], axis=1)) < 0.25 * sw:
                    wa = np.clip(kps[:, 2:3], 0.05, 1.0)
                    wb = np.clip(kf[:, 2:3], 0.05, 1.0)
                    kps[:, :2] = (kps[:, :2] * wa + kf[:, :2] * wb) / (wa + wb)
                    kps[:, 2] = np.maximum(kps[:, 2], kf[:, 2])
        except Exception:
            pass
        return kps, res.pose_landmarks

    def draw_pose(self, image, landmarks=None):
        if not self.available or self.pose is None or self.mp_drawing is None:
            return image

        if landmarks is None:
            results = self.pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            landmarks = results.pose_landmarks
        if landmarks:
            self.mp_drawing.draw_landmarks(image, landmarks, self.mp_pose.POSE_CONNECTIONS)
        return image

    def render_openpose_map(self, image, thickness=6, joint_radius=5, keypoints=None):
        """
        Siyah fonda VITON-HD / OpenPose-18 topolojisi ve renk paletiyle uyumlu iskelet haritası üretir.
        MediaPipe Pose keypointlerini OpenPose-18 (Nose, Neck, R/L Shoulder, Elbow, Wrist, Hip, Knee, Ankle)
        eklem yapısına dönüştürür.
        """
        h, w = image.shape[:2]
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        if keypoints is None:
            keypoints_and_landmarks = self.get_keypoints(image)
            if keypoints_and_landmarks is None:
                return canvas
            keypoints, _ = keypoints_and_landmarks

        if len(keypoints) < 25:
            return canvas

        # OpenPose-18 sanal Neck noktası = sol ve sağ omuz (11, 12) orta noktası
        neck_pt = None
        if keypoints[11][2] >= 0.2 and keypoints[12][2] >= 0.2:
            neck_pt = (
                (keypoints[11][0] + keypoints[12][0]) * 0.5,
                (keypoints[11][1] + keypoints[12][1]) * 0.5,
                min(keypoints[11][2], keypoints[12][2]),
            )

        def _get_pt(idx):
            if idx == "neck":
                return neck_pt
            if len(keypoints) > idx and keypoints[idx][2] >= 0.2:
                return keypoints[idx]
            return None

        # OpenPose-18 bağlantıları ve standart OpenPose BGR renk paleti
        limbs = [
            ("neck", 12, (0, 85, 255)),    # Neck -> RShoulder
            (12, 14, (0, 170, 255)),       # RShoulder -> RElbow
            (14, 16, (0, 255, 255)),       # RElbow -> RWrist
            ("neck", 11, (0, 255, 170)),   # Neck -> LShoulder
            (11, 13, (0, 255, 85)),        # LShoulder -> LElbow
            (13, 15, (0, 255, 0)),         # LElbow -> LWrist
            ("neck", 24, (85, 255, 0)),    # Neck -> RHip
            (24, 26, (170, 255, 0)),       # RHip -> RKnee
            (26, 28, (255, 255, 0)),       # RKnee -> RAnkle
            ("neck", 23, (255, 170, 0)),   # Neck -> LHip
            (23, 25, (255, 85, 0)),        # LHip -> LKnee
            (25, 27, (255, 0, 0)),         # LKnee -> LAnkle
            ("neck", 0, (0, 0, 255)),      # Neck -> Nose
        ]

        for a, b, color in limbs:
            pa = _get_pt(a)
            pb = _get_pt(b)
            if pa is None or pb is None:
                continue
            cv2.line(
                canvas,
                (int(pa[0]), int(pa[1])),
                (int(pb[0]), int(pb[1])),
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )

        joint_colors = [
            (0, (0, 0, 255)),
            ("neck", (0, 85, 255)),
            (12, (0, 170, 255)),
            (14, (0, 255, 255)),
            (16, (0, 255, 170)),
            (11, (0, 255, 85)),
            (13, (0, 255, 0)),
            (15, (85, 255, 0)),
            (24, (170, 255, 0)),
            (26, (255, 255, 0)),
            (28, (255, 170, 0)),
            (23, (255, 85, 0)),
            (25, (255, 0, 0)),
            (27, (255, 0, 85)),
        ]
        for idx, color in joint_colors:
            pt = _get_pt(idx)
            if pt is not None:
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), joint_radius, color, -1, lineType=cv2.LINE_AA)

        return canvas

    def visualize_keypoints(self, image, keypoints, point_names=None):
        image_copy = image.copy()
        important_indices = [11, 12, 23, 24]  # LS, RS, LH, RH
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
        names = ["LS", "RS", "LH", "RH"] if point_names is None else point_names

        for idx, color, name in zip(important_indices, colors, names):
            if keypoints is None or len(keypoints) <= idx:
                continue
            x, y = int(keypoints[idx][0]), int(keypoints[idx][1])
            cv2.circle(image_copy, (x, y), 8, color, -1)
            cv2.putText(image_copy, name, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return image_copy

"""
benchmark_live.py - Faz 0 Cevrimdisi Video/Kare Profil ve Regresyon Test Betigi
Kullanim:
  .\.venv\Scripts\python.exe benchmark_live.py --video klip.mp4 --cloth kiyafet.jpg --out out.mp4
  .\.venv\Scripts\python.exe benchmark_live.py --image kisi.jpg --cloth kiyafet.jpg --frames 15 --out baseline.mp4
"""
import argparse
import os
import time
import cv2
import numpy as np
import torch
from PIL import Image

from posetespiti import PoseEstimator, OneEuroFilter
from vucut_analizi import BodyParser, PersonInstanceSegmenter, LBL_FACE, LBL_CLOTH
from segmentasyon import segment_cloth_auto, detect_cloth_attributes
from kıyafetigiydir import warp_clothes
from mesh_warp import estimate_body_yaw, OrientationStateMachine
from model import TryOnGeneratorV3


def _imread_unicode(path: str):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def _compute_tint_drift(out_bgr: np.ndarray, cloth_bgr: np.ndarray, out_mask: np.ndarray, src_mask: np.ndarray) -> float:
    """Kıyafet bölgesinde final çıktının LAB (a,b) kroması ile ürünün kendi (a,b) kroması farkı."""
    m_o = out_mask > 80
    m_s = src_mask > 80
    if not np.any(m_o) or not np.any(m_s):
        return 0.0
    lab_o = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_s = cv2.cvtColor(cloth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab_o = np.mean(lab_o[m_o][:, 1:3], axis=0)
    ab_s = np.mean(lab_s[m_s][:, 1:3], axis=0)
    return float(np.linalg.norm(ab_o - ab_s))


def _compute_bg_metrics(in_bgr: np.ndarray, out_bgr: np.ndarray, cloth_mask: np.ndarray, pm: np.ndarray = None):
    """bg_sharpness_ratio (hedef >= 0.90) ve ghost_score (arka plan SSIM benzeri, hedef >= 0.97)."""
    bg = (cloth_mask <= 20)
    if pm is not None and pm.shape[:2] == bg.shape:
        bg = bg & (pm != LBL_FACE)
    if np.sum(bg) < 100:
        return 1.0, 1.0
    g_in = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_out = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_in = cv2.Laplacian(g_in, cv2.CV_32F)[bg].var()
    lap_out = cv2.Laplacian(g_out, cv2.CV_32F)[bg].var()
    sharp_ratio = float(lap_out / max(lap_in, 1e-4))
    # Hızlı arka plan SSIM yaklaşımı
    mu_x, mu_y = float(g_in[bg].mean()), float(g_out[bg].mean())
    vx, vy = float(g_in[bg].var()), float(g_out[bg].var())
    cov = float(np.mean((g_in[bg] - mu_x) * (g_out[bg] - mu_y)))
    c1, c2 = 6.5025, 58.5225
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2))
    return sharp_ratio, float(np.clip(ssim, 0.0, 1.0))


def _compute_edge_roughness(mask_u8: np.ndarray) -> float:
    cnts, _ = cv2.findContours((mask_u8 > 80).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 1.0
    c = max(cnts, key=cv2.contourArea)
    p_raw = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 2.5, True)
    p_smooth = cv2.arcLength(approx, True)
    return float(p_raw / max(p_smooth, 1.0))


def run_benchmark(video_path, image_path, cloth_path, out_path, max_frames=20, profile_gan=True, dump_layers_dir=None):
    print("=== FAZ 0: PIPELINE PROFIL & REGRESYON TESTI ===")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")

    cloth_bgr = _imread_unicode(cloth_path)
    if cloth_bgr is None:
        raise FileNotFoundError(f"Kiyafet gorseli okunamadi: {cloth_path}")
    ch, cw = cloth_bgr.shape[:2]
    if max(ch, cw) > 640:
        sc = 640.0 / max(ch, cw)
        cloth_bgr = cv2.resize(cloth_bgr, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)

    pose_static = PoseEstimator(static_image_mode=True)
    pose_live = PoseEstimator(fast_live=True)
    euro_filter = OneEuroFilter(min_cutoff=1.4, beta=0.015)
    body_parser = BodyParser()
    inst_seg = PersonInstanceSegmenter()

    t0 = time.perf_counter()
    iso_cloth, cloth_mask, _ = segment_cloth_auto(cloth_bgr, pose_estimator=pose_static)
    attr = detect_cloth_attributes(cloth_bgr, cloth_mask, pose_estimator=pose_static)
    sleeve_type = attr["sleeve_type"]
    garment_prep_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Kiyafet on-hazirlik (1 kez): {garment_prep_ms:.1f} ms | Kol tipi: {sleeve_type}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gan_model = None
    gan_ckpt = None
    for cand in ["models/generator_v4_ema_epoch_50.pth", "models/generator_v4_epoch_50.pth", "models/generator_v3_epoch_40.pth"]:
        if os.path.exists(cand):
            gan_ckpt = cand
            break
    if profile_gan and gan_ckpt is not None:
        print(f"GAN Checkpoint: {gan_ckpt} ({device})")
        gan_model = TryOnGeneratorV3()
        gan_model.load_state_dict(torch.load(gan_ckpt, map_location=device))
        gan_model.to(device).eval()

    frames = []
    fps_src = 24.0
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video acilamadi: {video_path}")
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 24.0
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        cap.release()
    else:
        base_img = _imread_unicode(image_path)
        if base_img is None:
            raise FileNotFoundError(f"Kisi gorseli okunamadi: {image_path}")
        for i in range(max_frames):
            # Hafif sentetik kamera hareketi (titreme/flicker olcumu icin)
            dx = int(round(np.sin(i * 0.5) * 2.0))
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            frames.append(cv2.warpAffine(base_img, M, (base_img.shape[1], base_img.shape[0]), borderMode=cv2.BORDER_REPLICATE))

    if not frames:
        raise RuntimeError("Islenecek kare bulunamadi.")

    timings = {
        "pose_ms": [],
        "body_parser_ms": [],
        "yolo_ms": [],
        "warp_ms": [],
        "fusion_ms": [],
        "gan_ms": [],
        "live_total_ms": [],
    }
    face_violations = []
    old_cloth_exposed = []
    flicker_vals = []
    tint_drifts = []
    bg_sharp_ratios = []
    ghost_scores = []
    edge_roughs = []
    back_violations = []
    orient_sm = OrientationStateMachine()

    if dump_layers_dir:
        os.makedirs(dump_layers_dir, exist_ok=True)

    writer = None
    prev_out = None
    cached_pm = None

    for idx, frame in enumerate(frames):
        fh, fw = frame.shape[:2]
        if max(fh, fw) > 480:
            sc = 480.0 / max(fh, fw)
            frame = cv2.resize(frame, (int(fw * sc), int(fh * sc)), interpolation=cv2.INTER_AREA)
        h_f, w_f = frame.shape[:2]

        # 1. MediaPipe Pose (Faz 1 fast_live Lite)
        t1 = time.perf_counter()
        kp_res = pose_live.get_keypoints(frame)
        timings["pose_ms"].append((time.perf_counter() - t1) * 1000.0)

        # 2. BodyParser (Faz 1: seyrek - 4 karede 1, 240px)
        t2 = time.perf_counter()
        if body_parser.available and (idx % 4 == 0 or cached_pm is None):
            sm_h, sm_w = 240, int(240 * w_f / max(h_f, 1))
            cached_pm = body_parser.parse(cv2.resize(frame, (sm_w, sm_h)))
        pm = cv2.resize(cached_pm, (w_f, h_f), interpolation=cv2.INTER_NEAREST) if cached_pm is not None else None
        timings["body_parser_ms"].append((time.perf_counter() - t2) * 1000.0)

        # 4. Warp + Live Fusion (Faz 1 fast_live=True)
        out_bgr = frame.copy()
        if kp_res is not None:
            kps, _ = kp_res
            kps = euro_filter(kps)
            kps_z = getattr(pose_live, "last_z", None)

            t4 = time.perf_counter()
            wc, wm = warp_clothes(
                frame, iso_cloth, cloth_mask.astype(np.uint8), kps,
                widen_ratio=0.25, sleeve_type=sleeve_type,
                parse_map=pm, person_instance_mask=None,
                fast_live=True, keypoints_z=kps_z,
            )
            timings["warp_ms"].append((time.perf_counter() - t4) * 1000.0)

            t5 = time.perf_counter()
            if wc is not None and wm is not None and np.any(wm > 0):
                state_ori, yaw_deg, ori_alpha = orient_sm.update(kps, keypoints_z=kps_z, parse_map=pm)
                wm_bin = (wm > 80).astype(np.float32)
                alpha = cv2.GaussianBlur(wm_bin, (9, 9), 1.8) * float(ori_alpha)
                if pm is not None:
                    fh_m = ((pm == LBL_FACE) | (pm == 1)).astype(np.float32)
                    alpha = alpha * (1.0 - fh_m)
                out_bgr = (alpha[:, :, None] * wc.astype(np.float32) + (1.0 - alpha[:, :, None]) * frame.astype(np.float32)).clip(0, 255).astype(np.uint8)
                # ROI-only stabilizer (arka planı asla bozmaz!)
                if prev_out is not None and prev_out.shape == out_bgr.shape:
                    diff_f = np.mean(np.abs(out_bgr.astype(np.float32) - prev_out.astype(np.float32)), axis=2)
                    roi_m = (wm > 80).astype(np.float32)
                    stab_w = (roi_m * np.clip(1.0 - diff_f / 14.0, 0.0, 1.0) * 0.20)[:, :, None]
                    out_bgr = (out_bgr.astype(np.float32) * (1.0 - stab_w) + prev_out.astype(np.float32) * stab_w).clip(0, 255).astype(np.uint8)
                if state_ori == "BACK":
                    back_violations.append(1.0 if float(np.mean(alpha)) > 0.1 else 0.0)
                tint_drifts.append(_compute_tint_drift(out_bgr, iso_cloth, wm, cloth_mask))
                sr, gs = _compute_bg_metrics(frame, out_bgr, wm, pm)
                bg_sharp_ratios.append(sr)
                ghost_scores.append(gs)
                edge_roughs.append(_compute_edge_roughness(wm))
                if dump_layers_dir and idx < 3:
                    cv2.imwrite(os.path.join(dump_layers_dir, f"f{idx:02d}_01_raw.png"), frame)
                    cv2.imwrite(os.path.join(dump_layers_dir, f"f{idx:02d}_02_warp.png"), wc)
                    cv2.imwrite(os.path.join(dump_layers_dir, f"f{idx:02d}_03_alpha.png"), (alpha * 255).astype(np.uint8))
                    cv2.imwrite(os.path.join(dump_layers_dir, f"f{idx:02d}_04_final.png"), out_bgr)
                if pm is not None and pm.shape[:2] == wm.shape[:2]:
                    face_px = (pm == LBL_FACE)
                    if np.any(face_px):
                        face_violations.append(float(np.mean((alpha > 0.2)[face_px])) * 100.0)
                    cloth_px = (pm == LBL_CLOTH)
                    if np.any(cloth_px):
                        old_cloth_exposed.append(float(np.mean((wm <= 80)[cloth_px])) * 100.0)
            timings["fusion_ms"].append((time.perf_counter() - t5) * 1000.0)

        live_ms = timings["pose_ms"][-1] + timings["body_parser_ms"][-1] + (timings["warp_ms"][-1] if timings["warp_ms"] else 0.0) + (timings["fusion_ms"][-1] if timings["fusion_ms"] else 0.0)
        timings["live_total_ms"].append(live_ms)

        # 5. V3 GAN (GPU/CPU olcumu)
        if gan_model is not None and idx < 3:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t6 = time.perf_counter()
            with torch.no_grad():
                ag = torch.zeros(1, 3, 512, 384, device=device)
                cl = torch.zeros(1, 3, 512, 384, device=device)
                cm = torch.ones(1, 1, 512, 384, device=device)
                po = torch.zeros(1, 3, 512, 384, device=device)
                _ = gan_model(ag, cl, cm, po)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings["gan_ms"].append((time.perf_counter() - t6) * 1000.0)

        if prev_out is not None and prev_out.shape == out_bgr.shape:
            flicker_vals.append(float(np.mean(np.abs(out_bgr.astype(np.float32) - prev_out.astype(np.float32)))))
        prev_out = out_bgr

        if out_path:
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps_src, (out_bgr.shape[1], out_bgr.shape[0]))
            writer.write(out_bgr)

    if writer is not None:
        writer.release()

    print("\n--- ASAMA SURELERI (ms) ---")
    for k, vals in timings.items():
        if vals:
            arr = np.array(vals)
            print(f"  {k:16s}: ort={arr.mean():7.1f} ms | p95={np.percentile(arr, 95):7.1f} ms (n={len(vals)})")

    if timings["live_total_ms"]:
        avg_fps = 1000.0 / max(np.mean(timings["live_total_ms"]), 1e-3)
        print(f"\nCanli Mod Tahmini FPS (Pose+Warp+Fusion): {avg_fps:.2f} FPS")
    if face_violations:
        print(f"Yuz Ihlali (yuzde kiyafet pikseli)      : %{np.mean(face_violations):.2f}")
    if old_cloth_exposed:
        print(f"Eski Kiyafet Acikta Kalma Orani         : %{np.mean(old_cloth_exposed):.2f}")
    if flicker_vals:
        print(f"Flicker Skoru (ardisik kare farki)      : {np.mean(flicker_vals):.2f}")
    if tint_drifts:
        print(f"Tint Drift (LAB a,b kroma sapmasi)      : {np.mean(tint_drifts):.2f}")
    if bg_sharp_ratios:
        print(f"BG Sharpness Ratio (hedef >= 0.90)      : {np.mean(bg_sharp_ratios):.3f}")
    if ghost_scores:
        print(f"Ghost Score / BG SSIM (hedef >= 0.97)   : {np.mean(ghost_scores):.4f}")
    if edge_roughs:
        print(f"Edge Roughness (kenar tirtikliligi)     : {np.mean(edge_roughs):.3f}")
    if back_violations:
        print(f"Back State Violation (hedef 0.00%)      : %{np.mean(back_violations) * 100.0:.2f}")
    if device.type == "cuda":
        print(f"Peak CUDA VRAM Kullanimi                : {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    if out_path:
        print(f"Cikti videosu kaydedildi                : {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--image", default="datasets/test/image/00006_00.jpg")
    ap.add_argument("--cloth", default="datasets/test/cloth/00006_00.jpg")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--no-gan", action="store_true")
    ap.add_argument("--dump-layers", default=None)
    args = ap.parse_args()
    run_benchmark(args.video, args.image, args.cloth, args.out, max_frames=args.frames, profile_gan=not args.no_gan, dump_layers_dir=args.dump_layers)

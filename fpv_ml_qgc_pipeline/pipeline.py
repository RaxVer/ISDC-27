#!/usr/bin/env python3
"""
End-to-End Real-Time FPV Drone Video Enhancement (CNN+RNN), Multi-Modal Detection
(YOLOv8 + Geometric Shapes + Spectral Color Anomalies), and Zero-Latency H.264
GStreamer/RTP Output Streamer to QGroundControl.

Usage Examples:
  1. Run with Live Analog FPV Drone Simulator directly into QGroundControl (UDP 5600):
     ./.venv/bin/python pipeline.py --source sim

  2. Run with physical USB Capture Card (/dev/video0) from Zeus 800mW VTX Receiver:
     ./.venv/bin/python pipeline.py --source /dev/video0

  3. Run Dual FPV Cameras (/dev/video0 and /dev/video2) Side-by-Side into QGroundControl:
     ./.venv/bin/python pipeline.py --source /dev/video0 --source2 /dev/video2 --dual-mode sbs

  4. Stream over D-Link LAN Hub to a remote Camera Station Laptop (e.g. 192.168.1.30):
     ./.venv/bin/python pipeline.py --source /dev/video0 --udp-host 192.168.1.30 --udp-port 5600
"""

import argparse
import signal
import sys
import time
from typing import List, Optional
import cv2
import numpy as np

# Use a cache-hot 4-thread OpenCV pool in the 60 FPS main process (avoids 16-thread barrier overhead)
cv2.setNumThreads(4)

from capture import FPVVideoSource
from detector import FPVDetector
from enhancer import FPVEnhancer
from streamer import QGCStreamer


def make_split_comparison(raw_frame: np.ndarray, enhanced_annotated: np.ndarray) -> np.ndarray:
    """
    Creates a split-screen wipe comparison:
      Left 40%: Raw upsampled unenhanced analog VTX feed
      Right 60%: CNN+RNN Super-Resolved + Multi-Modal AI Detection feed
    """
    eh, ew = enhanced_annotated.shape[:2]
    raw_up = cv2.resize(raw_frame, (ew, eh), interpolation=cv2.INTER_NEAREST)
    split_x = int(ew * 0.38)
    out = enhanced_annotated.copy()
    out[34:, :split_x] = raw_up[34:, :split_x]
    cv2.line(out, (split_x, 34), (split_x, eh), (0, 255, 255), 2)
    cv2.rectangle(out, (10, eh - 36), (175, eh - 10), (15, 15, 15), -1)
    cv2.putText(out, "RAW ANALOG VTX", (16, eh - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 180, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (split_x + 10, eh - 36), (split_x + 250, eh - 10), (15, 15, 15), -1)
    cv2.putText(
        out,
        "CNN+RNN 2x SR + AI DETECT",
        (split_x + 16, eh - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time FPV Video Enhancement (CNN+RNN) + YOLO/Shape/Anomaly Detection -> QGroundControl Streamer"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="sim",
        help="Primary video source: '/dev/video0', '0', video file path, or 'sim' for Analog FPV Simulator",
    )
    parser.add_argument(
        "--source2",
        type=str,
        default=None,
        help="Optional secondary video source for Dual FPV Camera mode (e.g. '/dev/video2' or 'sim')",
    )
    parser.add_argument(
        "--dual-mode",
        type=str,
        default="sbs",
        choices=["sbs", "pip", "cam1", "cam2"],
        help="Dual camera layout inside QGC: 'sbs' (Side-by-Side), 'pip' (Picture-in-Picture), 'cam1', 'cam2'",
    )
    parser.add_argument("--input-width", type=int, default=1280, help="Capture width (default: 1280 for 720p)")
    parser.add_argument("--input-height", type=int, default=720, help="Capture height (default: 720 for 720p)")
    parser.add_argument(
        "--upscale",
        type=float,
        default=1.5,
        help="Super-resolution factor: 1.5 (default: 720p -> 1080p Full HD), 2.0 (720p -> 1440p QHD), or 1.0",
    )
    parser.add_argument(
        "--enhancer-mode",
        type=str,
        default="cnn_rnn",
        choices=["cnn_rnn", "fast_hybrid", "passthrough"],
        help="Enhancement engine mode: 'cnn_rnn' (ESPCN + Temporal RNN), 'fast_hybrid', or 'passthrough'",
    )
    parser.add_argument("--fps", type=int, default=60, help="Target output stream framerate (default: 60)")
    parser.add_argument("--udp-host", type=str, default="127.0.0.1", help="Target QGroundControl IP (default: 127.0.0.1)")
    parser.add_argument("--udp-port", type=int, default=5600, help="Target QGroundControl UDP Video Port (default: 5600)")
    parser.add_argument(
        "--extra-targets",
        type=str,
        default="",
        help="Comma-separated additional IP:PORT targets across the D-Link LAN (e.g. '192.168.1.30:5600')",
    )
    parser.add_argument(
        "--stream-format",
        type=str,
        default="rtp",
        choices=["rtp", "mpegts"],
        help="QGC stream protocol: 'rtp' (QGC 'UDP h.264 Video Stream') or 'mpegts' (QGC 'MPEG-TS (h.264)')",
    )
    parser.add_argument("--bitrate", type=int, default=5500, help="H.264 stream bitrate in kbps (default: 5500)")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLOv8s deep objectness proposals")
    parser.add_argument("--no-anomaly", action="store_true", help="Disable terrain foreign-object/anomaly detection")
    parser.add_argument("--split-view", action="store_true", help="Show Raw vs Enhanced split comparison")
    parser.add_argument("--stream-qgc", action="store_true", help="Also stream H.264 RTP to QGroundControl (UDP 5600)")
    parser.add_argument("--no-preview", action="store_true", help="Disable local full-quality preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run continuously)")
    parser.add_argument("--save-sample", type=str, default="", help="Optional path to save a sample output PNG frame")
    return parser.parse_args()


def _apply_orientation(frame: np.ndarray, rot_k: int, flip_h: bool, flip_v: bool) -> np.ndarray:
    """Applies rotate (0/90/180/270) and horizontal/vertical flips before enhancement & YOLO."""
    out = frame
    if rot_k == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot_k == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot_k == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)
    # Keep aspect ratio undistorted inside original (W, H) when rotated 90/270 deg
    if out.shape[:2] != frame.shape[:2]:
        th, tw = frame.shape[:2]
        oh, ow = out.shape[:2]
        scale = min(tw / float(ow), th / float(oh))
        nw, nh = max(2, int(round(ow * scale))), max(2, int(round(oh * scale)))
        resized = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        y0, x0 = (th - nh) // 2, (tw - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas
    return out


def _draw_top_toolbar(
    canvas: np.ndarray,
    rot_k: int,
    flip_h: bool,
    flip_v: bool,
    defish: bool,
    yolo_on: bool,
    anom_on: bool,
    mask_on: bool,
    split_on: bool,
    mode: str,
    reset_flash: int = 0,
) -> List[tuple]:
    """Draws sleek clickable tool buttons across the top strip (y=36..62) and returns hitboxes."""
    reset_lbl = "RESET OK!" if reset_flash > 0 else "RESET [0]"
    buttons = [
        ("rot", f"ROT {rot_k * 90}d [r]", rot_k != 0),
        ("fliph", "FLIP-H [h]", flip_h),
        ("flipv", "FLIP-V [u]", flip_v),
        ("defish", f"DEFISH:{'ON' if defish else 'OFF'} [f]", defish),
        ("yolo", f"YOLO:{'ON' if yolo_on else 'OFF'} [y]", yolo_on),
        ("anom", f"ANOM:{'ON' if anom_on else 'OFF'} [c]", anom_on),
        ("mask", f"MASK:{'ON' if mask_on else 'OFF'} [m]", mask_on),
        ("split", "SPLIT [v]", split_on),
        ("mode", f"MODE:{mode.upper()} [e]", True),
        ("reset", reset_lbl, reset_flash > 0),
    ]
    hitboxes = []
    x = 12
    y1, y2 = 38, 63
    for action, label, active in buttons:
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        bw = tw + 16
        x2 = x + bw
        bg = (32, 62, 46) if active else (24, 26, 32)
        border = (0, 235, 165) if active else (95, 100, 115)
        txt_col = (240, 255, 245) if active else (185, 190, 200)
        cv2.rectangle(canvas, (x, y1), (x2, y2), bg, -1)
        cv2.rectangle(canvas, (x, y1), (x2, y2), border, 1)
        cv2.putText(canvas, label, (x + 8, y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)
        hitboxes.append((action, x, y1, x2, y2))
        x = x2 + 8
    return hitboxes


def main() -> int:
    args = parse_args()
    show_preview = not args.no_preview

    out_w = int(round(args.input_width * args.upscale))
    out_h = int(round(args.input_height * args.upscale))
    out_w += out_w % 2
    out_h += out_h % 2

    print("=" * 78)
    print("  FPV DRONE ML ENHANCEMENT & TERRAIN ANOMALY DETECTION PIPELINE")
    print("=" * 78)

    video_source = FPVVideoSource(
        source1=args.source,
        source2=args.source2,
        width=args.input_width,
        height=args.input_height,
        fps=args.fps,
        dual_mode=args.dual_mode,
    )

    enhancer = FPVEnhancer(
        upscale_factor=args.upscale,
        mode=args.enhancer_mode,
        target_width=out_w,
        target_height=out_h,
    )

    detector = FPVDetector(
        enable_yolo=not args.no_yolo,
        enable_shapes=False,
        enable_color_anomaly=not args.no_anomaly,
    )

    streamer = None
    if args.stream_qgc:
        extra_list: List[str] = [t.strip() for t in args.extra_targets.split(",") if t.strip()]
        streamer = QGCStreamer(
            width=out_w,
            height=out_h,
            fps=args.fps,
            host=args.udp_host,
            port=args.udp_port,
            extra_targets=extra_list,
            stream_format=args.stream_format,
            bitrate_kbps=args.bitrate,
        )

    print(f"  [*] Video Source      : {video_source.source_description} ({args.input_width}x{args.input_height} @ {args.fps}fps)")
    print(f"  [*] ML Enhancer       : {enhancer.backend_name} | Mode: {enhancer.mode} -> {out_w}x{out_h}")
    print(f"  [*] Detection Engine  : {detector.yolo_status} | Anomaly={'ON' if detector.enable_color_anomaly else 'OFF'}")
    print(f"  [*] Local Display     : {'FULL ' + str(out_w) + 'x' + str(out_h) if show_preview else 'DISABLED'}")
    print(f"  [*] QGC Video Output  : {streamer.backend_used if streamer else 'DISABLED (Local Mode — add --stream-qgc to enable)'}")
    print("=" * 78)

    running = True

    def _sig_handler(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    from collections import deque

    frame_count = 0
    fps_ema = 0.0
    frame_times = deque(maxlen=30)
    e2e_delay_ema = 14.0
    split_view = args.split_view
    rot_k = 0
    flip_h = False
    flip_v = False
    reset_flash = 0
    toolbar_hits: List[tuple] = []
    frame_interval = 1.0 / max(1, args.fps)
    sample_saved = False

    def _trigger_action(act: str) -> None:
        nonlocal rot_k, flip_h, flip_v, split_view, reset_flash
        if act == "rot":
            rot_k = (rot_k + 1) % 4
            enhancer.reset_state()
            detector.reset_all()
        elif act == "fliph":
            flip_h = not flip_h
            enhancer.reset_state()
            detector.reset_all()
        elif act == "flipv":
            flip_v = not flip_v
            enhancer.reset_state()
            detector.reset_all()
        elif act == "defish":
            enhancer.enable_defish = not enhancer.enable_defish
            enhancer.reset_state()
            detector.reset_all()
        elif act == "yolo":
            detector.enable_yolo = not detector.enable_yolo
            detector.tracker.purge_disabled_sources(detector.enable_yolo, detector.enable_color_anomaly)
        elif act == "anom":
            detector.enable_color_anomaly = not detector.enable_color_anomaly
            detector.tracker.purge_disabled_sources(detector.enable_yolo, detector.enable_color_anomaly)
        elif act == "mask":
            detector.show_mask_overlay = not detector.show_mask_overlay
        elif act == "split":
            split_view = not split_view
        elif act == "mode":
            modes = ["cnn_rnn", "fast_hybrid", "passthrough"]
            enhancer.mode = modes[(modes.index(enhancer.mode) + 1) % len(modes)]
        elif act == "reset":
            rot_k = 0
            flip_h = False
            flip_v = False
            split_view = args.split_view
            enhancer.mode = args.enhancer_mode
            enhancer.enable_defish = True
            enhancer.reset_state()
            detector.enable_yolo = not args.no_yolo
            detector.enable_color_anomaly = not args.no_anomaly
            detector.show_mask_overlay = False
            detector.reset_all()
            reset_flash = 25

    if show_preview:
        win_name = f"FPV ML Pipeline ({out_w}x{out_h}) [q=Quit]"
        # WINDOW_GUI_NORMAL removes the built-in Qt pan/arrow/zoom toolbar!
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(win_name, min(out_w, 1600), min(out_h, 900))

        def _on_mouse(event, mx, my, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                for act, bx1, by1, bx2, by2 in toolbar_hits:
                    if (bx1 - 4) <= mx <= (bx2 + 4) and (by1 - 4) <= my <= (by2 + 4):
                        _trigger_action(act)
                        break

        cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while running:
            t_loop = time.perf_counter()
            ok, raw_frame = video_source.read()
            if not ok or raw_frame is None:
                time.sleep(0.002)
                continue

            if rot_k != 0 or flip_h or flip_v:
                raw_frame = _apply_orientation(raw_frame, rot_k, flip_h, flip_v)

            t_proc_start = time.perf_counter()

            # Stage 1: Fisheye Defish + 640x360 LK+FFT Homography MFSR + 100% GPU-Fused 2.5K ESPCN -> 1080p
            enhanced_frame, enh_metrics = enhancer.enhance(raw_frame)

            # Stage 2: 60 FPS Homography Box Pinning + Async 1280x720 4-Ch Grid + YOLO11m@1280 FP16 TensorCore
            perf_stats = {
                "fps": fps_ema,
                "enhance_ms": enh_metrics["enhance_ms"],
                "e2e_delay_ms": e2e_delay_ema,
                "enhancer_mode": enhancer.mode,
                "homography_320": enh_metrics.get("homography_320"),
                "defish": enhancer.enable_defish,
            }
            # Copy raw_frame only when split_view is enabled since detect_and_annotate draws onto enhanced_frame
            raw_for_split = raw_frame.copy() if split_view else None
            annotated_frame, detections, det_metrics = detector.detect_and_annotate(
                enhanced_frame, draw_hud=True, perf_stats=perf_stats
            )

            output_frame = (
                make_split_comparison(raw_for_split, annotated_frame)
                if split_view and raw_for_split is not None
                else annotated_frame
            )

            # Stage 3: Optional Non-Blocking QGroundControl H.264 RTP Stream
            if streamer is not None:
                streamer.write(output_frame)

            proc_delay_ms = (time.perf_counter() - t_proc_start) * 1000.0
            e2e_delay_ema = proc_delay_ms if frame_count == 0 else (0.85 * e2e_delay_ema + 0.15 * proc_delay_ms)
            frame_count += 1

            if args.save_sample and not sample_saved and frame_count >= 5:
                cv2.imwrite(args.save_sample, output_frame)
                print(f"  [+] Saved sample output frame to: {args.save_sample}")
                sample_saved = True

            if show_preview:
                if reset_flash > 0:
                    reset_flash -= 1
                toolbar_hits = _draw_top_toolbar(
                    output_frame,
                    rot_k,
                    flip_h,
                    flip_v,
                    enhancer.enable_defish,
                    detector.enable_yolo,
                    detector.enable_color_anomaly,
                    detector.show_mask_overlay,
                    split_view,
                    enhancer.mode,
                    reset_flash=reset_flash,
                )
                cv2.imshow(win_name, output_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("r"):
                    _trigger_action("rot")
                elif key == ord("h"):
                    _trigger_action("fliph")
                elif key == ord("u"):
                    _trigger_action("flipv")
                elif key == ord("0") or key == 8:
                    _trigger_action("reset")
                elif key == ord("m"):
                    _trigger_action("mask")
                elif key == ord("e"):
                    _trigger_action("mode")
                elif key == ord("f"):
                    _trigger_action("defish")
                elif key == ord("y"):
                    _trigger_action("yolo")
                elif key == ord("c"):
                    _trigger_action("anom")
                elif key == ord("v"):
                    _trigger_action("split")
                elif key == ord("1"):
                    video_source.dual_mode = "cam1"
                elif key == ord("2"):
                    video_source.dual_mode = "cam2"
                elif key == ord("b"):
                    video_source.dual_mode = "sbs"

            # Maintain smooth real-time cadence up to args.fps without Linux sleep overshoot
            sleep_rem = frame_interval - (time.perf_counter() - t_loop)
            if sleep_rem > 0.0015:
                time.sleep(sleep_rem - 0.0005)

            now_end = time.perf_counter()
            frame_times.append(now_end)
            if len(frame_times) >= 2:
                fps_ema = (len(frame_times) - 1) / max(1e-5, frame_times[-1] - frame_times[0])

            if frame_count % 60 == 0:
                print(
                    f"  [Stream Active] Frame {frame_count:05d} | {fps_ema:4.1f} FPS | "
                    f"Total Delay: {e2e_delay_ema:4.1f} ms (<120ms OK) "
                    f"[SR: {enh_metrics['enhance_ms']:4.1f}ms, Det: {det_metrics['detect_ms']:4.1f}ms] | "
                    f"Targets: {det_metrics['count']}"
                )

            if 0 < args.max_frames <= frame_count:
                break

    finally:
        detector.close()
        if streamer is not None:
            streamer.close()
        video_source.release()
        if show_preview:
            cv2.destroyAllWindows()
        print("  [*] Pipeline stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

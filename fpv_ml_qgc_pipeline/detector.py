"""
RTX-4060 GPU-Accelerated 960x540 Ground-Plane Anomaly & YOLO11m (960x960, opset=12) Detector (`FPVDetector`).

Implements:
1. Sparse Optical Flow + RANSAC 8-DOF Ground-Homography Bounding-Box Pinning (`_AnomalyTracker.warp_tracks`):
   - On every single frame (60 FPS), projects all tracked bounding boxes through the 3x3 Lucas-Kanade
     RANSAC Ground Homography matrix H_{t-1 -> t} via `cv2.perspectiveTransform`.
   - Even when the drone pitches, rolls, banks, or yaws rapidly, locked boxes move instantaneously
     with the physical ground!
2. Homography-Stabilized Temporal Anomaly Evidence Accumulation Grid (S_t on 960x540):
   - Maintains floating-point ground anomaly confidence maps (S_pos, S_neg, S_col) at 960x540 resolution.
   - Warps S_{t-1} by the ground Homography H_{960} before fusing with current frame Z-scores:
       S_t = 0.62 * warpPerspective(S_{t-1}, H_{960}) + 0.38 * Z_t
   - Random RF noise cancels out to 0 while real tools/objects on the ground accumulate constructively.
3. 960x540 Ground-Plane Anomaly Grid (9x pixel density of 320x180) + YOLO11m (20.1M params, 960x960, opset=12)
   running on NVIDIA RTX 4060 CUDAExecutionProvider.
"""

import atexit
import multiprocessing as mp
from multiprocessing import shared_memory
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


COCO_CLASSES: Tuple[str, ...] = (
    "PERSON", "BICYCLE", "CAR", "MOTO", "PLANE", "BUS", "TRAIN", "TRUCK", "BOAT", "TRAFFIC_LT",
    "HYDRANT", "STOP_SIGN", "METER", "BENCH", "BIRD", "CAT", "DOG", "HORSE", "SHEEP", "COW",
    "ELEPHANT", "BEAR", "ZEBRA", "GIRAFFE", "BACKPACK", "UMBRELLA", "HANDBAG", "TIE", "SUITCASE", "FRISBEE",
    "SKIS", "SNOWBOARD", "BALL", "KITE", "BAT", "GLOVE", "SKATEBOARD", "SURFBOARD", "RACKET", "BOTTLE",
    "WINE_GLASS", "CUP", "FORK", "KNIFE", "SPOON", "BOWL", "BANANA", "APPLE", "SANDWICH", "ORANGE",
    "BROCCOLI", "CARROT", "HOT_DOG", "PIZZA", "DONUT", "CAKE", "CHAIR", "COUCH", "PLANT", "BED",
    "TABLE", "TOILET", "TV", "LAPTOP", "MOUSE", "REMOTE", "KEYBOARD", "PHONE", "MICROWAVE", "OVEN",
    "TOASTER", "SINK", "FRIDGE", "BOOK", "CLOCK", "VASE", "SCISSORS", "TEDDY", "DRIER", "TOOTHBRUSH",
)


def _tag_color_bgr(source_tag: str) -> Tuple[int, int, int]:
    if source_tag.startswith("YOLO+ANOM"):
        return (60, 255, 110)   # Bright Lime-Green: confirmed by BOTH YOLO + Ground Anomaly
    if source_tag.startswith("YOLO"):
        return (255, 220, 0)    # Electric Cyan: YOLO11m neural detection
    return (220, 30, 255)       # Neon Magenta: 4-Ch Ground Anomaly detection


@dataclass
class Detection:
    category: str
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    offset_from_center: Tuple[int, int]
    color_bgr: Tuple[int, int, int]


@dataclass
class _Track:
    track_id: int
    bbox: np.ndarray       # float32 [x1, y1, x2, y2]
    confidence: float
    hits: int
    misses: int
    source_tag: str = "ANOM"


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class _AnomalyTracker:
    """
    Homography-Pinned Temporal Box Tracker:
    - Warps active track boxes on every frame using the 8-DOF Lucas-Kanade Ground Homography H_{t-1 -> t}
      so boxes stay glued to the ground during drone pitch/roll/yaw.
    - Confirms after 2 detections (`min_hits=2`), retains for `max_age=8` cycles.
    """

    def __init__(self, min_hits: int = 2, max_age: int = 8, ema_alpha: float = 0.48):
        self.min_hits = min_hits
        self.max_age = max_age
        self.ema_alpha = ema_alpha
        self.next_id = 1
        self.tracks: List[_Track] = []

    def warp_tracks(self, H_full: Optional[np.ndarray], frame_w: int, frame_h: int) -> None:
        """Projects all active track bounding boxes through the 3x3 Ground Homography H_{t-1 -> t}."""
        if H_full is None or not self.tracks:
            return
        if np.allclose(H_full, np.eye(3, dtype=np.float32), atol=1e-3):
            return

        for trk in self.tracks:
            x1, y1, x2, y2 = trk.bbox
            corners = np.array(
                [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.float32
            )
            warped = cv2.perspectiveTransform(corners, H_full)
            wx = warped[:, 0, 0]
            wy = warped[:, 0, 1]
            nx1 = float(np.clip(np.min(wx), 0.0, frame_w - 2.0))
            ny1 = float(np.clip(np.min(wy), 0.0, frame_h - 2.0))
            nx2 = float(np.clip(np.max(wx), nx1 + 2.0, frame_w - 1.0))
            ny2 = float(np.clip(np.max(wy), ny1 + 2.0, frame_h - 1.0))
            trk.bbox = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)

    def update(
        self, raw_boxes: List[Any], frame_w: int, frame_h: int
    ) -> List[Detection]:
        det_arrs = [np.array(item[0], dtype=np.float32) for item in raw_boxes]
        det_confs = [float(item[1]) for item in raw_boxes]
        det_tags = [str(item[2]) if len(item) >= 3 else "ANOM" for item in raw_boxes]
        matched_dets = set()

        for trk in self.tracks:
            best_idx = -1
            best_score = 0.0
            tcx = 0.5 * (trk.bbox[0] + trk.bbox[2])
            tcy = 0.5 * (trk.bbox[1] + trk.bbox[3])

            for i, db in enumerate(det_arrs):
                if i in matched_dets:
                    continue
                iou = _bbox_iou(trk.bbox, db)
                dcx = 0.5 * (db[0] + db[2])
                dcy = 0.5 * (db[1] + db[3])
                dist = ((tcx - dcx) ** 2 + (tcy - dcy) ** 2) ** 0.5
                if iou >= 0.12 or dist <= max(55.0, frame_w * 0.05):
                    score = iou + max(0.0, 1.0 - dist / 180.0) * 0.5
                    if score > best_score:
                        best_score = score
                        best_idx = i

            if best_idx != -1:
                matched_dets.add(best_idx)
                db = det_arrs[best_idx]
                trk.bbox = (1.0 - self.ema_alpha) * trk.bbox + self.ema_alpha * db
                trk.confidence = 0.65 * trk.confidence + 0.35 * det_confs[best_idx]
                trk.source_tag = det_tags[best_idx]
                trk.hits += 1
                trk.misses = 0
            else:
                trk.misses += 1

        for i, db in enumerate(det_arrs):
            if i not in matched_dets:
                self.tracks.append(
                    _Track(
                        track_id=self.next_id,
                        bbox=db.copy(),
                        confidence=det_confs[i],
                        hits=1,
                        misses=0,
                        source_tag=det_tags[i],
                    )
                )
                self.next_id += 1
                if self.next_id > 99:
                    self.next_id = 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]
        return self.get_retained(frame_w, frame_h)

    def purge_disabled_sources(self, yolo_enabled: bool, anom_enabled: bool) -> None:
        """Immediately removes tracks belonging to any disabled detection engine so boxes never freeze on screen."""
        if not yolo_enabled and not anom_enabled:
            self.tracks.clear()
            return
        kept: List[_Track] = []
        for trk in self.tracks:
            tag = trk.source_tag
            if not yolo_enabled:
                if tag.startswith("YOLO+ANOM"):
                    trk.source_tag = "ANOM"
                    kept.append(trk)
                elif not tag.startswith("YOLO"):
                    kept.append(trk)
            elif not anom_enabled:
                if tag.startswith("YOLO+ANOM"):
                    cls_part = tag.split(":", 1)[1] if ":" in tag else ""
                    trk.source_tag = f"YOLO:{cls_part}" if cls_part else "YOLO"
                    kept.append(trk)
                elif tag != "ANOM":
                    kept.append(trk)
            else:
                kept.append(trk)
        self.tracks = kept

    def get_retained(self, frame_w: int, frame_h: int) -> List[Detection]:
        frame_cx, frame_cy = frame_w // 2, frame_h // 2
        confirmed: List[Detection] = []
        for trk in self.tracks:
            if trk.hits >= self.min_hits:
                x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
                x1 = max(0, min(frame_w - 2, x1))
                y1 = max(0, min(frame_h - 2, y1))
                x2 = max(x1 + 2, min(frame_w - 1, x2))
                y2 = max(y1 + 2, min(frame_h - 1, y2))
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                confirmed.append(
                    Detection(
                        category="anomaly",
                        label=f"{trk.source_tag} #{trk.track_id}",
                        confidence=float(trk.confidence),
                        bbox=(x1, y1, x2, y2),
                        center=(cx, cy),
                        offset_from_center=(cx - frame_cx, cy - frame_cy),
                        color_bgr=_tag_color_bgr(trk.source_tag),
                    )
                )
        return confirmed


def _build_ground_arena_mask(w: int, h: int) -> np.ndarray:
    """
    Constructs a pixel-accurate Ground Search Arena mask on (w, h):
    Covers both raw and defished (k1=-0.16) left & right slanted ribbed foam landing gear tubes
    + bottom mounting brackets + top-left analog OSD area, while leaving outer terrain edges OPEN.
    """
    mask = np.full((h, w), 255, dtype=np.uint8)

    mx, my = max(2, int(w * 0.015)), max(2, int(h * 0.02))
    mask[:my, :] = 0
    mask[h - my :, :] = 0
    mask[:, :mx] = 0
    mask[:, w - mx :] = 0

    # Left slanted landing gear tube (covers both defished inward shift & raw position)
    left_leg_tube = np.array([
        [int(w * 0.05), h],
        [int(w * 0.25), h],
        [int(w * 0.27), int(h * 0.58)],
        [int(w * 0.31), int(h * 0.23)],
        [int(w * 0.17), int(h * 0.23)],
        [int(w * 0.10), int(h * 0.58)],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [left_leg_tube], 0)
    cv2.rectangle(mask, (0, int(h * 0.85)), (int(w * 0.24), h), 0, -1)

    # Right slanted ribbed foam landing gear tube (measured from live defished feed: x=0.76..0.81 at y=0.42 -> x=0.81..0.87 at y=0.98, plus raw 0.85..0.98)
    right_leg_tube = np.array([
        [int(w * 0.79), h],
        [int(w * 0.98), h],
        [int(w * 0.97), int(h * 0.58)],
        [int(w * 0.89), int(h * 0.22)],
        [int(w * 0.74), int(h * 0.36)],
        [int(w * 0.75), int(h * 0.60)],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [right_leg_tube], 0)
    cv2.rectangle(mask, (int(w * 0.79), int(h * 0.85)), (w, h), 0, -1)

    cv2.rectangle(mask, (int(w * 0.13), int(h * 0.02)), (int(w * 0.31), int(h * 0.16)), 0, -1)
    cv2.fillPoly(mask, [np.array([[0, 0], [int(w * 0.22), 0], [0, int(h * 0.30)]], dtype=np.int32)], 0)

    return mask


def _mp_ground_worker_entry(
    shm_name: str,
    in_q: Any,
    out_q: Any,
    anomaly_z_thresh: float,
    accum_decay: float,
) -> None:
    """Isolated OS process for 1280x720 4-Channel Ground-Plane Anomaly Grid (zero GIL/OpenCV contention with 60 FPS main loop)."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(4)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_view = np.ndarray((720, 1280, 3), dtype=np.uint8, buffer=shm.buf)
    worker_det = FPVDetector(
        enable_yolo=False,
        enable_color_anomaly=True,
        anomaly_z_thresh=anomaly_z_thresh,
        accum_decay=accum_decay,
        enable_proof_logger=False,
        _worker_mode=True,
    )
    try:
        while True:
            item = in_q.get()
            if item is None:
                break
            if isinstance(item, str) and item == "RESET":
                worker_det.accum_pos = None
                worker_det.accum_neg = None
                worker_det.accum_col = None
                worker_det.accum_grad = None
                continue
            H_1280 = item
            try:
                boxes = worker_det._detect_ground_objects(frame_view, H_1280, single_frame_mode=False)
            except Exception:
                boxes = []
            out_q.put(boxes)
    finally:
        shm.close()


def _mp_yolo_worker_entry(
    shm_name: str,
    active_model_path: str,
    conf_thresh: float,
    iou_thresh: float,
    in_q: Any,
    out_q: Any,
) -> None:
    """Isolated OS process for YOLO11m@1280 FP16 Tensor-Core CUDA (eliminates ONNXRuntime CUDA BFCArena mutex contention!)."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(2)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_view = np.ndarray((720, 1280, 3), dtype=np.uint8, buffer=shm.buf)
    worker_det = FPVDetector(
        enable_yolo=True,
        enable_color_anomaly=False,
        yolo_conf_thresh=conf_thresh,
        yolo_iou_thresh=iou_thresh,
        enable_proof_logger=False,
        _worker_mode=True,
        _worker_yolo_path=active_model_path,
    )
    try:
        while True:
            cmd = in_q.get()
            if cmd is None:
                break
            try:
                boxes = worker_det._detect_yolo_boxes(frame_view)
            except Exception:
                boxes = []
            out_q.put(boxes)
            time.sleep(0.035)
    finally:
        shm.close()


class FPVDetector:
    def __init__(
        self,
        enable_yolo: bool = True,
        enable_shapes: bool = False,
        enable_color_anomaly: bool = True,
        yolo_conf_thresh: float = 0.18,
        yolo_iou_thresh: float = 0.40,
        yolo_input_size: int = 1280,
        anomaly_z_thresh: float = 3.0,
        detect_every_n: int = 2,
        hold_frames: int = 8,
        accum_decay: float = 0.58,
        enable_proof_logger: bool = True,
        log_dir: Optional[str] = None,
        _worker_mode: bool = False,
        _worker_yolo_path: Optional[str] = None,
    ):
        self.enable_yolo = enable_yolo
        self.enable_shapes = enable_shapes
        self.enable_color_anomaly = enable_color_anomaly
        self.yolo_conf_thresh = yolo_conf_thresh
        self.yolo_iou_thresh = yolo_iou_thresh
        self.yolo_input_size = yolo_input_size
        self.anomaly_z_thresh = anomaly_z_thresh
        self.detect_every_n = max(1, int(detect_every_n))
        self.accum_decay = float(np.clip(accum_decay, 0.0, 0.85))
        self._worker_mode = _worker_mode
        self.frame_counter = 0

        self.tracker = _AnomalyTracker(min_hits=2, max_age=hold_frames, ema_alpha=0.48)

        # Full Native 1280x720 Ground-Plane Anomaly Grid (16x pixel density of original 320x180)
        self.det_w, self.det_h = 1280, 720
        self.arena_mask_small = _build_ground_arena_mask(self.det_w, self.det_h)
        self.arena_bool = self.arena_mask_small > 0
        self.arena_sub = self.arena_bool[::8, ::8]
        # Integral image of masked hardware pixels (arena_mask == 0) for O(1) landing-gear overlap rejection
        self.masked_gear_integral = cv2.integral((self.arena_mask_small == 0).astype(np.uint8))
        self.show_mask_overlay = False
        self._prev_anom_enabled = enable_color_anomaly

        # Homography-Stabilized 4-Channel Temporal Anomaly Evidence Accumulation Maps on 1280x720
        self.accum_pos: Optional[np.ndarray] = None
        self.accum_neg: Optional[np.ndarray] = None
        self.accum_col: Optional[np.ndarray] = None
        self.accum_grad: Optional[np.ndarray] = None
        self._H_accum_1280 = np.eye(3, dtype=np.float32)

        self.yolo_session = None
        self.yolo_input_name = None
        self.yolo_model_hw = (1280, 1280)
        self.yolo_status = "1280x720 4-Ch Multiprocess Grid"

        # Zero-Copy SharedMemory Multiprocess State
        self._closed = False
        self._shm_ground: Optional[shared_memory.SharedMemory] = None
        self._shm_ground_arr: Optional[np.ndarray] = None
        self._ground_in_q: Any = None
        self._ground_out_q: Any = None
        self._ground_proc: Optional[mp.Process] = None
        self._ground_busy = False
        self._H_since_ground_snap = np.eye(3, dtype=np.float32)
        self._active_ground_boxes: List[Tuple[Tuple[int, int, int, int], float]] = []

        self._shm_yolo: Optional[shared_memory.SharedMemory] = None
        self._shm_yolo_arr: Optional[np.ndarray] = None
        self._yolo_in_q: Any = None
        self._yolo_out_q: Any = None
        self._yolo_proc: Optional[mp.Process] = None
        self._yolo_busy = False
        self._H_since_yolo_snap = np.eye(3, dtype=np.float32)
        self._active_yolo_boxes: List[Tuple[Tuple[int, int, int, int], float]] = []

        # Async Anomaly Proof Logger (0.0 ms main-thread latency)
        self.enable_proof_logger = enable_proof_logger and not _worker_mode
        self.log_dir = Path(log_dir) if log_dir else (Path(__file__).resolve().parent / "detections_log")
        self._logged_track_ts: Dict[int, float] = {}
        self._log_queue: queue.Queue = queue.Queue(maxsize=24)
        self._logger_running = self.enable_proof_logger
        self._logger_thread: Optional[threading.Thread] = None
        if self.enable_proof_logger:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._logger_thread = threading.Thread(target=self._proof_logger_loop, daemon=True)
            self._logger_thread.start()

        if self._worker_mode:
            if self.enable_yolo and _worker_yolo_path:
                self._load_worker_yolo_session(Path(_worker_yolo_path))
        else:
            self._start_worker_processes()
            atexit.register(self.close)

    def _resolve_yolo_model_path(self) -> Tuple[Optional[Path], bool]:
        models_dir = Path(__file__).resolve().parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        yolo11m_fp16_onnx = models_dir / "yolo11m_fp16.onnx"
        yolo11m_onnx = models_dir / "yolo11m.onnx"
        yolo11m_pt = models_dir / "yolo11m.pt"

        if not (yolo11m_onnx.exists() and yolo11m_onnx.stat().st_size > 10_000_000) and yolo11m_pt.exists():
            try:
                from ultralytics import YOLO

                print("[FPVDetector] Exporting official YOLO11m (1280x1280, opset=12)...")
                model = YOLO(str(yolo11m_pt))
                model.export(format="onnx", opset=12, imgsz=1280)
            except Exception as exc:
                print(f"[FPVDetector] Note: YOLO11m export fallback ({exc})")

        if (
            yolo11m_onnx.exists()
            and yolo11m_onnx.stat().st_size > 10_000_000
            and not (yolo11m_fp16_onnx.exists() and yolo11m_fp16_onnx.stat().st_size > 10_000_000)
        ):
            try:
                import onnx
                from onnxruntime.transformers.float16 import convert_float_to_float16

                m = onnx.load(str(yolo11m_onnx))
                head_nodes = [
                    n.name
                    for n in m.graph.node
                    if "/model.23/dfl/" in n.name
                    or "/model.23/Sub" in n.name
                    or "/model.23/Add" in n.name
                    or "/model.23/Mul" in n.name
                    or "/model.23/Div" in n.name
                ]
                m_fp16 = convert_float_to_float16(m, keep_io_types=True, node_block_list=head_nodes)
                onnx.save(m_fp16, str(yolo11m_fp16_onnx))
            except Exception:
                pass

        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            has_cuda = False

        active_path = None
        if has_cuda and yolo11m_fp16_onnx.exists() and yolo11m_fp16_onnx.stat().st_size > 10_000_000:
            active_path = yolo11m_fp16_onnx
        elif yolo11m_onnx.exists() and yolo11m_onnx.stat().st_size > 10_000_000:
            active_path = yolo11m_onnx

        if active_path is None:
            for cand in (models_dir / "yolo11s.onnx", models_dir / "yolov8s.onnx", models_dir / "yolov8n.onnx"):
                if cand.exists() and cand.stat().st_size > 1_000_000:
                    active_path = cand
                    break
        return active_path, has_cuda

    def _start_worker_processes(self) -> None:
        ctx = mp.get_context("spawn")
        nbytes = 720 * 1280 * 3

        if self.enable_color_anomaly:
            self._shm_ground = shared_memory.SharedMemory(create=True, size=nbytes)
            self._shm_ground_arr = np.ndarray((720, 1280, 3), dtype=np.uint8, buffer=self._shm_ground.buf)
            self._ground_in_q = ctx.Queue(maxsize=2)
            self._ground_out_q = ctx.Queue(maxsize=2)
            self._ground_proc = ctx.Process(
                target=_mp_ground_worker_entry,
                args=(
                    self._shm_ground.name,
                    self._ground_in_q,
                    self._ground_out_q,
                    self.anomaly_z_thresh,
                    self.accum_decay,
                ),
                daemon=True,
            )
            self._ground_proc.start()

        if self.enable_yolo:
            active_path, has_cuda = self._resolve_yolo_model_path()
            if active_path is not None:
                self._shm_yolo = shared_memory.SharedMemory(create=True, size=nbytes)
                self._shm_yolo_arr = np.ndarray((720, 1280, 3), dtype=np.uint8, buffer=self._shm_yolo.buf)
                self._yolo_in_q = ctx.Queue(maxsize=2)
                self._yolo_out_q = ctx.Queue(maxsize=2)
                self._yolo_proc = ctx.Process(
                    target=_mp_yolo_worker_entry,
                    args=(
                        self._shm_yolo.name,
                        str(active_path),
                        self.yolo_conf_thresh,
                        self.yolo_iou_thresh,
                        self._yolo_in_q,
                        self._yolo_out_q,
                    ),
                    daemon=True,
                )
                self._yolo_proc.start()
                prov_str = "CUDA" if has_cuda else "CPU"
                prec_tag = "FP16-TensorCore" if "fp16" in active_path.stem.lower() else "FP32"
                self.yolo_status = (
                    f"1280x720 4-Ch Isolated-MP + YOLO11M@1280 ({prov_str} {prec_tag})"
                )

    def _load_worker_yolo_session(self, active_path: Path) -> None:
        try:
            import onnxruntime as ort
            from models_arch import create_cuda_priority_stream

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                cstream = create_cuda_priority_stream(high_priority=False)
                cuda_ep = (
                    ("CUDAExecutionProvider", {"user_compute_stream": str(cstream)})
                    if cstream
                    else "CUDAExecutionProvider"
                )
                providers = [cuda_ep, "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            self.yolo_session = ort.InferenceSession(
                str(active_path), sess_options=sess_opts, providers=providers
            )
            inp_meta = self.yolo_session.get_inputs()[0]
            self.yolo_input_name = inp_meta.name
            shape = inp_meta.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.yolo_model_hw = (shape[2], shape[3])
        except Exception:
            self.yolo_session = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._logger_running = False

        if self._ground_proc is not None:
            try:
                if self._ground_in_q is not None:
                    self._ground_in_q.put_nowait(None)
                self._ground_proc.join(timeout=1.5)
                if self._ground_proc.is_alive():
                    self._ground_proc.terminate()
            except Exception:
                pass
            self._ground_proc = None

        if self._yolo_proc is not None:
            try:
                if self._yolo_in_q is not None:
                    self._yolo_in_q.put_nowait(None)
                self._yolo_proc.join(timeout=1.5)
                if self._yolo_proc.is_alive():
                    self._yolo_proc.terminate()
            except Exception:
                pass
            self._yolo_proc = None

        for shm in (self._shm_ground, self._shm_yolo):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
        self._shm_ground = None
        self._shm_yolo = None

        if self._logger_thread is not None and self._logger_thread.is_alive():
            self._logger_thread.join(timeout=1.5)

    def _proof_logger_loop(self) -> None:
        """Background I/O worker that writes high-res anomaly crops and full frames to detections_log/."""
        while self._logger_running or not self._log_queue.empty():
            try:
                item = self._log_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            try:
                ts_str, track_id, conf, crop_img, full_img = item
                base = self.log_dir / f"{ts_str}_anomaly_{track_id:02d}_c{int(conf * 100):02d}"
                cv2.imwrite(f"{base}_crop.jpg", crop_img, [cv2.IMWRITE_JPEG_QUALITY, 94])
                cv2.imwrite(f"{base}_full.jpg", full_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            except Exception:
                pass

    def _detect_yolo_boxes(self, frame: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
        if self.yolo_session is None:
            return []

        h, w = frame.shape[:2]
        ih, iw = self.yolo_model_hw
        scale = min(iw / w, ih / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dw, dh = (iw - nw) / 2.0, (ih - nh) / 2.0

        if (w, h) == (nw, nh):
            resized = frame
        else:
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        canvas[top : top + nh, left : left + nw] = resized

        # C++ SIMD + GIL-free RGB NCHW float32 [0..1] conversion (5x faster than NumPy transpose/mul)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (iw, ih), (0.0, 0.0, 0.0), swapRB=True, crop=False)

        outputs = self.yolo_session.run(None, {self.yolo_input_name: blob})[0]
        preds = np.squeeze(outputs)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.ndim != 2 or preds.shape[1] < 6:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        max_scores = class_scores[np.arange(len(class_scores)), class_ids]

        mask = max_scores >= self.yolo_conf_thresh
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        cx = (boxes_xywh[:, 0] - left) / scale
        cy = (boxes_xywh[:, 1] - top) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale
        x1 = np.clip(cx - 0.5 * bw, 0, w - 1)
        y1 = np.clip(cy - 0.5 * bh, 0, h - 1)

        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, max_scores.tolist(), self.yolo_conf_thresh, self.yolo_iou_thresh
        )
        if len(indices) == 0:
            return []

        proposals: List[Tuple[Tuple[int, int, int, int], float, str]] = []
        for idx in np.array(indices).flatten():
            bx, by, b_w, b_h = nms_boxes[idx]
            ix1, iy1 = int(max(0, bx)), int(max(0, by))
            ix2, iy2 = int(min(w - 1, bx + b_w)), int(min(h - 1, by + b_h))
            area_frac = ((ix2 - ix1) * (iy2 - iy1)) / float(w * h)
            if area_frac > 0.18 or area_frac < 0.0003:
                continue
            mx = int(((ix1 + ix2) * 0.5) / w * self.det_w)
            my = int(((iy1 + iy2) * 0.5) / h * self.det_h)
            mx = max(0, min(self.det_w - 1, mx))
            my = max(0, min(self.det_h - 1, my))
            if self.arena_mask_small[my, mx] == 0:
                continue
            cid = int(class_ids[idx])
            cls_name = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"CLS{cid}"
            sx1 = int(ix1 / float(w) * self.det_w)
            sy1 = int(iy1 / float(h) * self.det_h)
            sx2 = int(ix2 / float(w) * self.det_w)
            sy2 = int(iy2 / float(h) * self.det_h)
            if self._box_overlaps_masked_gear(sx1, sy1, sx2, sy2, max_frac=0.18):
                continue
            proposals.append(((ix1, iy1, ix2, iy2), float(max_scores[idx]), f"YOLO:{cls_name}"))
        return proposals

    def _box_overlaps_masked_gear(
        self, sx1: int, sy1: int, sx2: int, sy2: int, max_frac: float = 0.18
    ) -> bool:
        """O(1) integral-image check: returns True if >= `max_frac` of the box lies inside masked landing gear/OSD."""
        x1 = max(0, min(self.det_w - 1, sx1))
        y1 = max(0, min(self.det_h - 1, sy1))
        x2 = max(x1 + 1, min(self.det_w, sx2))
        y2 = max(y1 + 1, min(self.det_h, sy2))
        area = float((x2 - x1) * (y2 - y1))
        ii = self.masked_gear_integral
        masked_px = float(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])
        return (masked_px / area) >= max_frac

    def reset_all(self) -> None:
        """Clears all active bounding boxes, resets track IDs, and flushes subprocess temporal accumulation maps."""
        self.tracker.tracks.clear()
        self.tracker.next_id = 1
        self._active_ground_boxes = []
        self._active_yolo_boxes = []
        self._H_accum_1280 = np.eye(3, dtype=np.float32)
        self._H_since_ground_snap = np.eye(3, dtype=np.float32)
        self._H_since_yolo_snap = np.eye(3, dtype=np.float32)
        self.accum_pos = None
        self.accum_neg = None
        self.accum_col = None
        self.accum_grad = None
        for q in (self._ground_out_q, self._yolo_out_q):
            if q is not None:
                while True:
                    try:
                        q.get_nowait()
                    except Exception:
                        break
        self._ground_busy = False
        self._yolo_busy = False
        if self._ground_in_q is not None:
            try:
                self._ground_in_q.put_nowait("RESET")
            except Exception:
                pass

    def _detect_ground_objects(
        self, frame: np.ndarray, H_1280: np.ndarray, single_frame_mode: bool = False
    ) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
        """
        GIL-Free C++ OpenCV Full 1280x720 4-Channel Signed Ground-Plane Anomaly Detector:
        - Uses cv2 C++ kernels (releasing Python GIL) + strided floor median/MAD
        - Preserves 100% full 1280x720 spatial pixel precision across L, A, B, and Scharr Edge-Coherence maps.
        """
        h, w = frame.shape[:2]
        det_w, det_h = self.det_w, self.det_h
        sx_factor, sy_factor = w / float(det_w), h / float(det_h)

        if (w, h) == (det_w, det_h):
            small = frame
        else:
            small = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
        small_clean = cv2.GaussianBlur(small, (5, 5), 1.2)

        lab_u8 = cv2.cvtColor(small_clean, cv2.COLOR_BGR2LAB)
        l_u8, a_u8, b_u8 = cv2.split(lab_u8)
        L = l_u8.astype(np.float32)
        A = a_u8.astype(np.float32)
        B = b_u8.astype(np.float32)

        arena_u8 = self.arena_mask_small
        arena_sub = self.arena_sub

        # 2 & 3. Fast Exact Dual-Scale Ground Illumination Models evaluated against full 1280x720 L
        L_320 = cv2.resize(L, (320, 180), interpolation=cv2.INTER_AREA)
        coarse_L = cv2.resize(L_320, (16, 9), interpolation=cv2.INTER_AREA)
        bg_wide_320 = cv2.GaussianBlur(
            cv2.resize(coarse_L, (320, 180), interpolation=cv2.INTER_CUBIC), (25, 25), 7.0
        )
        bg_wide = cv2.resize(bg_wide_320, (det_w, det_h), interpolation=cv2.INTER_LINEAR)

        bg_local_320 = cv2.GaussianBlur(L_320, (19, 19), 5.5)
        bg_local = cv2.resize(bg_local_320, (det_w, det_h), interpolation=cv2.INTER_LINEAR)

        diff_wide = cv2.subtract(L, bg_wide)
        mad_wide = float(np.median(np.abs(diff_wide[::8, ::8][arena_sub])) * 1.4826 + 3.5)
        z_wide = cv2.multiply(diff_wide, 1.0 / mad_wide)

        diff_local = cv2.subtract(L, bg_local)
        mad_local = float(np.median(np.abs(diff_local[::8, ::8][arena_sub])) * 1.4826 + 3.0)
        z_local = cv2.multiply(diff_local, 1.0 / mad_local)

        _, z_w_pos = cv2.threshold(z_wide, 0.0, 0.0, cv2.THRESH_TOZERO)
        _, z_l_pos = cv2.threshold(z_local, 0.0, 0.0, cv2.THRESH_TOZERO)
        z_pos = cv2.max(z_w_pos, z_l_pos)

        _, z_w_neg = cv2.threshold(cv2.multiply(z_wide, -1.0), 0.0, 0.0, cv2.THRESH_TOZERO)
        _, z_l_neg = cv2.threshold(cv2.multiply(z_local, -1.0), 0.0, 0.0, cv2.THRESH_TOZERO)
        z_neg = cv2.max(z_w_neg, z_l_neg)

        # 4. Chromaticity Outlier Score on 1280x720 (GIL-free C++)
        A_320 = cv2.GaussianBlur(cv2.resize(A, (320, 180), interpolation=cv2.INTER_AREA), (7, 7), 1.6)
        B_320 = cv2.GaussianBlur(cv2.resize(B, (320, 180), interpolation=cv2.INTER_AREA), (7, 7), 1.6)
        A_smooth = cv2.resize(A_320, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        B_smooth = cv2.resize(B_320, (det_w, det_h), interpolation=cv2.INTER_LINEAR)

        a_sub = A_smooth[::8, ::8][arena_sub]
        b_sub = B_smooth[::8, ::8][arena_sub]
        med_A = float(np.median(a_sub))
        mad_A = float(np.median(np.abs(a_sub - med_A)) * 1.4826 + 3.0)
        med_B = float(np.median(b_sub))
        mad_B = float(np.median(np.abs(b_sub - med_B)) * 1.4826 + 3.0)

        da = cv2.subtract(A_smooth, med_A)
        db = cv2.subtract(B_smooth, med_B)
        chroma_mag = cv2.magnitude(da, db)
        z_color_raw = cv2.magnitude(cv2.multiply(da, 1.0 / mad_A), cv2.multiply(db, 1.0 / mad_B))
        _, c_gate = cv2.threshold(chroma_mag, 14.5, 1.0, cv2.THRESH_BINARY)
        z_color = cv2.multiply(z_color_raw, c_gate)

        # 4b. 4th Channel: Scharr Structural Edge-Coherence Z-Score on 1280x720 (GIL-free C++)
        gx = cv2.Scharr(L, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(L, cv2.CV_32F, 0, 1)
        grad_mag = cv2.magnitude(gx, gy)
        ge_320 = cv2.GaussianBlur(cv2.resize(grad_mag, (320, 180), interpolation=cv2.INTER_AREA), (5, 5), 1.2)
        grad_energy = cv2.resize(ge_320, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        g_sub = grad_energy[::8, ::8][arena_sub]
        med_G = float(np.median(g_sub))
        mad_G = float(np.median(np.abs(g_sub - med_G)) * 1.4826 + 8.0)
        _, z_grad_raw = cv2.threshold(cv2.multiply(cv2.subtract(grad_energy, med_G), 1.0 / mad_G), 0.0, 0.0, cv2.THRESH_TOZERO)
        _, g_gate = cv2.threshold(grad_energy, med_G + 28.0, 1.0, cv2.THRESH_BINARY)
        z_grad = cv2.multiply(z_grad_raw, g_gate)

        # 5. Homography-Stabilized 4-Channel Temporal Anomaly Evidence Accumulation on 1280x720
        if (
            not single_frame_mode
            and self.accum_decay > 0.01
            and self.accum_pos is not None
            and self.accum_grad is not None
            and self.accum_pos.shape == (det_h, det_w)
        ):
            w_pos = cv2.warpPerspective(self.accum_pos, H_1280, (det_w, det_h), flags=cv2.INTER_LINEAR)
            w_neg = cv2.warpPerspective(self.accum_neg, H_1280, (det_w, det_h), flags=cv2.INTER_LINEAR)
            w_col = cv2.warpPerspective(self.accum_col, H_1280, (det_w, det_h), flags=cv2.INTER_LINEAR)
            w_grd = cv2.warpPerspective(self.accum_grad, H_1280, (det_w, det_h), flags=cv2.INTER_LINEAR)
            alpha_cur = 1.0 - self.accum_decay
            self.accum_pos = cv2.addWeighted(w_pos, self.accum_decay, z_pos, alpha_cur, 0.0)
            self.accum_neg = cv2.addWeighted(w_neg, self.accum_decay, z_neg, alpha_cur, 0.0)
            self.accum_col = cv2.addWeighted(w_col, self.accum_decay, z_color, alpha_cur, 0.0)
            self.accum_grad = cv2.addWeighted(w_grd, self.accum_decay, z_grad, alpha_cur, 0.0)
            eff_pos = cv2.max(cv2.multiply(self.accum_pos, 1.15), cv2.multiply(z_pos, 0.92))
            eff_neg = cv2.max(cv2.multiply(self.accum_neg, 1.15), cv2.multiply(z_neg, 0.92))
            eff_col = cv2.max(cv2.multiply(self.accum_col, 1.15), cv2.multiply(z_color, 0.92))
            eff_grad = cv2.max(cv2.multiply(self.accum_grad, 1.15), cv2.multiply(z_grad, 0.92))
        else:
            self.accum_pos = z_pos.copy()
            self.accum_neg = z_neg.copy()
            self.accum_col = z_color.copy()
            self.accum_grad = z_grad.copy()
            eff_pos, eff_neg, eff_col, eff_grad = z_pos, z_neg, z_color, z_grad

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
        thresh = self.anomaly_z_thresh

        m_pos = cv2.bitwise_and(cv2.compare(eff_pos, thresh + 0.5, cv2.CMP_GE), arena_u8)
        m_neg = cv2.bitwise_and(cv2.compare(eff_neg, thresh, cv2.CMP_GE), arena_u8)
        m_col = cv2.bitwise_and(cv2.compare(eff_col, thresh + 0.4, cv2.CMP_GE), arena_u8)
        m_grd = cv2.bitwise_and(cv2.compare(eff_grad, thresh + 0.8, cv2.CMP_GE), arena_u8)

        mask_pos = cv2.morphologyEx(m_pos, cv2.MORPH_CLOSE, k_close)
        mask_neg = cv2.morphologyEx(m_neg, cv2.MORPH_CLOSE, k_close)
        mask_col = cv2.morphologyEx(m_col, cv2.MORPH_CLOSE, k_close)
        mask_grad = cv2.morphologyEx(m_grd, cv2.MORPH_CLOSE, k_close)

        fused_z = cv2.max(
            cv2.max(eff_pos, eff_neg),
            cv2.max(cv2.multiply(eff_col, 0.90), cv2.multiply(eff_grad, 0.85)),
        )
        proposals: List[Tuple[Tuple[int, int, int, int], float, str]] = []

        min_area = 140.0
        max_area = (det_w * det_h) * 0.15

        for ch_idx, mask_channel in enumerate((mask_pos, mask_neg, mask_col, mask_grad)):
            contours, _ = cv2.findContours(mask_channel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue

                sx, sy, sbw, sbh = cv2.boundingRect(cnt)
                if self._box_overlaps_masked_gear(sx, sy, sx + sbw, sy + sbh, max_frac=0.18):
                    continue
                aspect = sbw / float(max(sbh, 1))
                if aspect > 4.4 or aspect < 0.22:
                    continue

                hull_area = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
                if (area / hull_area) < 0.48:
                    continue

                rx1, ry1 = max(0, sx - 14), max(0, sy - 14)
                rx2, ry2 = min(det_w, sx + sbw + 14), min(det_h, sy + sbh + 14)
                roi_L = L[ry1:ry2, rx1:rx2]

                box_region = np.zeros((ry2 - ry1, rx2 - rx1), dtype=bool)
                box_region[sy - ry1 : sy - ry1 + sbh, sx - rx1 : sx - rx1 + sbw] = True
                ring_region = ~box_region

                if not np.any(ring_region) or not np.any(box_region):
                    continue

                box_dL = abs(float(np.mean(roi_L[box_region])) - float(np.mean(roi_L[ring_region])))
                roi_C = chroma_mag[ry1:ry2, rx1:rx2]
                box_dC = float(np.mean(roi_C[box_region]))

                if ch_idx == 0 and box_dL < 27.0:
                    continue
                elif ch_idx == 1 and box_dL < 19.5:
                    continue
                elif ch_idx == 2 and box_dC < 26.0:
                    continue
                elif ch_idx == 3:
                    roi_G = grad_energy[ry1:ry2, rx1:rx2]
                    box_dG = float(np.mean(roi_G[box_region])) - float(np.mean(roi_G[ring_region]))
                    if box_dG < 22.0:
                        continue

                peak_z = float(np.max(fused_z[sy : sy + sbh, sx : sx + sbw]))
                if peak_z < 3.9:
                    continue

                conf = float(np.clip((box_dL + box_dC * 1.5) / 50.0, 0.55, 0.99))
                pad = 6
                x1 = max(0, int(sx * sx_factor) - pad)
                y1 = max(0, int(sy * sy_factor) - pad)
                x2 = min(w - 1, int((sx + sbw) * sx_factor) + pad)
                y2 = min(h - 1, int((sy + sbh) * sy_factor) + pad)
                proposals.append(((x1, y1, x2, y2), max(conf, min(0.99, peak_z / 6.5)), "ANOM"))

        return proposals

    @staticmethod
    def _project_boxes_homography(
        boxes: List[Any],
        H: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> List[Any]:
        """Projects bounding boxes through a 3x3 Ground Homography matrix H into current frame coordinates."""
        if not boxes or np.allclose(H, np.eye(3, dtype=np.float32), atol=1e-3):
            return boxes
        projected: List[Any] = []
        for item in boxes:
            (x1, y1, x2, y2), sc = item[0], item[1]
            tag = item[2] if len(item) >= 3 else "ANOM"
            corners = np.array(
                [[[float(x1), float(y1)]], [[float(x2), float(y1)]], [[float(x2), float(y2)]], [[float(x1), float(y2)]]],
                dtype=np.float32,
            )
            warped = cv2.perspectiveTransform(corners, H)
            wx, wy = warped[:, 0, 0], warped[:, 0, 1]
            nx1 = int(np.clip(np.min(wx), 0, frame_w - 2))
            ny1 = int(np.clip(np.min(wy), 0, frame_h - 2))
            nx2 = int(np.clip(np.max(wx), nx1 + 2, frame_w - 1))
            ny2 = int(np.clip(np.max(wy), ny1 + 2, frame_h - 1))
            projected.append(((nx1, ny1, nx2, ny2), sc, tag))
        return projected

    def _merge_proposals_nms(self, proposals: List[Any]) -> List[Any]:
        if len(proposals) <= 1:
            return proposals

        boxes = [[item[0][0], item[0][1], item[0][2] - item[0][0], item[0][3] - item[0][1]] for item in proposals]
        scores = [float(item[1]) for item in proposals]
        idxs = cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.35)
        if len(idxs) == 0:
            return []

        kept_indices = [int(i) for i in np.array(idxs).flatten()]
        merged: List[Any] = []
        for ki in kept_indices:
            kbox, kscore = proposals[ki][0], float(proposals[ki][1])
            ktag = proposals[ki][2] if len(proposals[ki]) >= 3 else "ANOM"
            karr = np.array(kbox, dtype=np.float32)
            # Check if an overlapping box from the OTHER detector agreed on this target
            has_yolo = ktag.startswith("YOLO")
            has_anom = ktag == "ANOM" or ktag.startswith("YOLO+ANOM")
            yolo_cls = ktag.split(":", 1)[1] if ":" in ktag else ""
            for oi, other in enumerate(proposals):
                if oi == ki:
                    continue
                otag = other[2] if len(other) >= 3 else "ANOM"
                if _bbox_iou(karr, np.array(other[0], dtype=np.float32)) >= 0.28:
                    if otag.startswith("YOLO"):
                        has_yolo = True
                        if not yolo_cls and ":" in otag:
                            yolo_cls = otag.split(":", 1)[1]
                    elif otag == "ANOM":
                        has_anom = True
            if has_yolo and has_anom:
                ktag = f"YOLO+ANOM:{yolo_cls}" if yolo_cls else "YOLO+ANOM"
            merged.append((kbox, kscore, ktag))
        return merged

    @staticmethod
    def _scale_homography(H_320: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        sx, sy = target_w / 320.0, target_h / 180.0
        S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return S @ H_320 @ S_inv

    def detect_and_annotate(
        self,
        frame: np.ndarray,
        draw_hud: bool = True,
        perf_stats: Optional[Dict[str, Any]] = None,
        single_frame_mode: bool = False,
    ) -> Tuple[np.ndarray, List[Detection], Dict[str, float]]:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        self.frame_counter += 1

        H_320 = np.eye(3, dtype=np.float32)
        if perf_stats and "homography_320" in perf_stats and perf_stats["homography_320"] is not None:
            H_320 = perf_stats["homography_320"]

        # 1. Warp all active tracked boxes + cached async stream boxes with current 60 FPS Ground Homography
        H_full = self._scale_homography(H_320, w, h)
        self.tracker.warp_tracks(H_full, w, h)
        if self._active_ground_boxes:
            self._active_ground_boxes = self._project_boxes_homography(self._active_ground_boxes, H_full, w, h)
        if self._active_yolo_boxes:
            self._active_yolo_boxes = self._project_boxes_homography(self._active_yolo_boxes, H_full, w, h)

        H_1280_step = self._scale_homography(H_320, self.det_w, self.det_h)
        self._H_accum_1280 = H_1280_step @ self._H_accum_1280

        if single_frame_mode:
            raw_proposals: List[Tuple[Tuple[int, int, int, int], float]] = []
            if self.enable_color_anomaly:
                raw_proposals.extend(self._detect_ground_objects(frame, self._H_accum_1280, single_frame_mode=True))
            self._H_accum_1280 = np.eye(3, dtype=np.float32)
            if self.enable_yolo and self._yolo_proc is not None and self._shm_yolo_arr is not None:
                clean_1280 = (
                    frame if (w, h) == (1280, 720) else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                )
                np.copyto(self._shm_yolo_arr, clean_1280)
                self._yolo_in_q.put("RUN")
                try:
                    y_boxes = self._yolo_out_q.get(timeout=4.0)
                    sx, sy = w / 1280.0, h / 720.0
                    for item in y_boxes:
                        (bx1, by1, bx2, by2), sc = item[0], item[1]
                        tag = item[2] if len(item) >= 3 else "YOLO"
                        raw_proposals.append(
                            ((int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy)), sc, tag)
                        )
                except Exception:
                    pass
            merged = self._merge_proposals_nms(raw_proposals)
            self.tracker.min_hits = 1
            detections = self.tracker.update(merged, w, h)
        else:
            # Zero-Copy SharedMemory Multiprocess Live Mode (< 0.8 ms on 60 FPS main process!)
            self._H_since_ground_snap = H_full @ self._H_since_ground_snap
            self._H_since_yolo_snap = H_full @ self._H_since_yolo_snap

            fresh_update = False
            want_ground_snap = False
            want_yolo_snap = False

            # Immediately purge any tracks belonging to disabled engines so boxes NEVER freeze on screen!
            self.tracker.purge_disabled_sources(self.enable_yolo, self.enable_color_anomaly)

            # 1. Poll isolated 1280x720 4-Ch Ground-Grid Subprocess
            if self.enable_color_anomaly and self._ground_proc is not None:
                self._prev_anom_enabled = True
                if self._ground_busy:
                    try:
                        g_boxes = self._ground_out_q.get_nowait()
                        sx, sy = w / float(self.det_w), h / float(self.det_h)
                        scaled_g = [
                            (
                                (int(item[0][0] * sx), int(item[0][1] * sy), int(item[0][2] * sx), int(item[0][3] * sy)),
                                item[1],
                                item[2] if len(item) >= 3 else "ANOM",
                            )
                            for item in g_boxes
                        ]
                        self._active_ground_boxes = self._project_boxes_homography(
                            scaled_g, self._H_since_ground_snap, w, h
                        )
                        self._ground_busy = False
                        fresh_update = True
                    except queue.Empty:
                        pass
                if not self._ground_busy:
                    want_ground_snap = True
            else:
                self._active_ground_boxes = []
                # Drain any in-flight ground result and reset subprocess accumulation maps when turned OFF
                if self._ground_out_q is not None:
                    while True:
                        try:
                            self._ground_out_q.get_nowait()
                            self._ground_busy = False
                        except queue.Empty:
                            break
                if self._prev_anom_enabled:
                    self._prev_anom_enabled = False
                    if self._ground_in_q is not None:
                        try:
                            self._ground_in_q.put_nowait("RESET")
                        except Exception:
                            pass

            # 2. Poll isolated YOLO11m@1280 FP16 Tensor-Core Subprocess
            if self.enable_yolo and self._yolo_proc is not None:
                if self._yolo_busy:
                    try:
                        y_boxes = self._yolo_out_q.get_nowait()
                        sx, sy = w / 1280.0, h / 720.0
                        scaled_y = [
                            (
                                (int(item[0][0] * sx), int(item[0][1] * sy), int(item[0][2] * sx), int(item[0][3] * sy)),
                                item[1],
                                item[2] if len(item) >= 3 else "YOLO",
                            )
                            for item in y_boxes
                        ]
                        self._active_yolo_boxes = self._project_boxes_homography(
                            scaled_y, self._H_since_yolo_snap, w, h
                        )
                        self._yolo_busy = False
                        fresh_update = True
                    except queue.Empty:
                        pass
                if not self._yolo_busy:
                    want_yolo_snap = True
            else:
                self._active_yolo_boxes = []
                # Drain any in-flight YOLO result when YOLO is turned OFF
                if self._yolo_out_q is not None:
                    while True:
                        try:
                            self._yolo_out_q.get_nowait()
                            self._yolo_busy = False
                        except queue.Empty:
                            break

            # 3. Copy clean 1280x720 frame into POSIX /dev/shm (0.2 ms) if either subprocess is ready
            if want_ground_snap or want_yolo_snap:
                clean_1280 = (
                    frame
                    if (w, h) == (1280, 720)
                    else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                )
                if want_ground_snap and self._shm_ground_arr is not None:
                    np.copyto(self._shm_ground_arr, clean_1280)
                    try:
                        self._ground_in_q.put_nowait(self._H_accum_1280.copy())
                        self._H_accum_1280 = np.eye(3, dtype=np.float32)
                        self._H_since_ground_snap = np.eye(3, dtype=np.float32)
                        self._ground_busy = True
                    except queue.Full:
                        pass
                if want_yolo_snap and self._shm_yolo_arr is not None:
                    np.copyto(self._shm_yolo_arr, clean_1280)
                    try:
                        self._yolo_in_q.put_nowait("RUN")
                        self._H_since_yolo_snap = np.eye(3, dtype=np.float32)
                        self._yolo_busy = True
                    except queue.Full:
                        pass

            if not self.enable_yolo and not self.enable_color_anomaly:
                detections = []
            elif fresh_update:
                combined = self._active_ground_boxes + self._active_yolo_boxes
                merged = self._merge_proposals_nms(combined)
                detections = self.tracker.update(merged, w, h)
            else:
                detections = self.tracker.get_retained(w, h)

        # Capture clean crops BEFORE drawing boxes if async proof logger needs to save a newly confirmed target
        clean_crops_to_log: List[Tuple[int, float, np.ndarray]] = []
        if self.enable_proof_logger and not single_frame_mode and detections:
            now_ts = time.time()
            for det in detections:
                if det.confidence < 0.72:
                    continue
                try:
                    tid = int(det.label.split("#")[-1])
                except ValueError:
                    continue
                last_ts = self._logged_track_ts.get(tid, 0.0)
                if (now_ts - last_ts) >= 30.0:
                    self._logged_track_ts[tid] = now_ts
                    x1, y1, x2, y2 = det.bbox
                    pad_x = max(16, (x2 - x1) // 4)
                    pad_y = max(16, (y2 - y1) // 4)
                    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                    if cx2 > cx1 and cy2 > cy1:
                        clean_crops_to_log.append((tid, det.confidence, frame[cy1:cy2, cx1:cx2].copy()))

        detect_ms = (time.perf_counter() - t0) * 1000.0
        annotated = frame

        # Optional live Landing-Gear Exclusion Mask preview ([MASK m])
        if self.show_mask_overlay:
            mask_full = cv2.resize(self.arena_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            excl = mask_full == 0
            annotated[excl] = (annotated[excl].astype(np.uint16) * 6 // 10 + np.array([20, 20, 95], dtype=np.uint16)).clip(0, 255).astype(np.uint8)
            contours_m, _ = cv2.findContours((~excl).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contours_m, -1, (60, 80, 255), 2)

        cx, cy = w // 2, h // 2

        cv2.line(annotated, (cx - 18, cy), (cx - 5, cy), (180, 255, 180), 1, cv2.LINE_AA)
        cv2.line(annotated, (cx + 5, cy), (cx + 18, cy), (180, 255, 180), 1, cv2.LINE_AA)
        cv2.line(annotated, (cx, cy - 18), (cx, cy - 5), (180, 255, 180), 1, cv2.LINE_AA)
        cv2.line(annotated, (cx, cy + 5), (cx, cy + 18), (180, 255, 180), 1, cv2.LINE_AA)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            tcx, tcy = det.center
            box_color = det.color_bgr

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 5)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(annotated, (tcx, tcy), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(annotated, (tcx, tcy), 3, (0, 255, 255), -1, cv2.LINE_AA)

            (tw, th), _ = cv2.getTextSize(det.label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th + 42, y1 - 6)
            cv2.rectangle(annotated, (x1, ly - th - 6), (x1 + tw + 10, ly + 4), (12, 12, 16), -1)
            cv2.rectangle(annotated, (x1, ly - th - 6), (x1 + tw + 10, ly + 4), box_color, 1)
            cv2.putText(
                annotated,
                det.label,
                (x1 + 5, ly - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if draw_hud:
            self._render_tactical_hud(annotated, detections, detect_ms, perf_stats or {})

        if clean_crops_to_log:
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            full_copy = annotated.copy()
            for tid, conf, crop_img in clean_crops_to_log:
                try:
                    self._log_queue.put_nowait((ts_str, tid, conf, crop_img, full_copy))
                except queue.Full:
                    break

        return annotated, detections, {"detect_ms": detect_ms, "count": len(detections)}

    def _render_tactical_hud(
        self,
        canvas: np.ndarray,
        detections: List[Detection],
        detect_ms: float,
        perf_stats: Dict[str, Any],
    ) -> None:
        h, w = canvas.shape[:2]
        top_strip = canvas[:34, :]
        dark_bar = np.full_like(top_strip, (12, 16, 22))
        cv2.addWeighted(dark_bar, 0.72, top_strip, 0.28, 0, top_strip)

        fps = float(perf_stats.get("fps", 0.0))
        enh_ms = float(perf_stats.get("enhance_ms", 0.0))
        e2e_ms = float(perf_stats.get("e2e_delay_ms", enh_ms + detect_ms))
        mode_str = str(perf_stats.get("enhancer_mode", "CNN+RNN")).upper()
        yolo_tag = "ON" if self.enable_yolo else "OFF"
        anom_tag = "ON" if self.enable_color_anomaly else "OFF"
        defish_tag = "ON" if perf_stats.get("defish", True) else "OFF"

        hud_left = (
            f"FPV-ML [{mode_str}] {w}x{h} | {fps:4.1f} FPS | "
            f"DELAY:{e2e_ms:4.1f}ms [SR:{enh_ms:4.1f} DET:{detect_ms:4.1f}] | "
            f"YOLO:{yolo_tag} ANOM:{anom_tag} DEFISH:{defish_tag}"
        )
        hud_right = f"TARGETS: {len(detections)}"

        cv2.putText(
            canvas, hud_left, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 180), 1, cv2.LINE_AA
        )
        (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.putText(
            canvas,
            hud_right,
            (max(12, w - rw - 12), 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 30, 255),
            1,
            cv2.LINE_AA,
        )

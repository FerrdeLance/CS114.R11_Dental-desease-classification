#!/usr/bin/env python3
"""
Local Inference Bridge v2 cho model_tester-v2.html
Hỗ trợ:
  1. Quét tự động các file mô hình (.pth, .pt, .joblib, .pkl) & ClassID (.xlsx, .csv, .yaml, .json, .txt) trên máy để chọn trực tiếp từ Web
  2. Mô hình .pth Classification (ResNet18 / ResNet50 / MobileNetV3 từ dental-deseasse.ipynb)
  3. Mô hình .joblib Classification (OpenCV Color-Only 101d, KNN, SVM 273d)
  4. Mô hình .pth Object Detection (Faster R-CNN ResNet50-FPN v2 / v1 / MobileNetV3)

Chạy:
  python server-v2.py
Sau đó mở http://127.0.0.1:8000 trên trình duyệt.
"""

import base64
import hashlib
import io
import json
import os
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from torchvision import models, transforms
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

HOST = "127.0.0.1"
PORT = 8000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_CACHE = {}  # cache_key -> loaded bundle

MODEL_EXTS = {".pth", ".pt", ".joblib", ".pkl"}
CLASSID_EXTS = {".xlsx", ".xls", ".csv", ".yaml", ".yml", ".json", ".txt"}
IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules", ".ipynb_checkpoints", ".idea", ".vscode"}
IGNORE_CLASS_FILES = {"requirements.txt", "package.json", "package-lock.json", "tsconfig.json"}


# ==============================================================================
# 0. QUÉT FILE MODEL & CLASSID TRÊN THƯ MỤC LOCAL
# ==============================================================================
def scan_local_workspace(scan_dir: str | None = None, max_depth: int = 4) -> dict:
    root = BASE_DIR
    if scan_dir and scan_dir.strip() and scan_dir.strip() != ".":
        cand = os.path.expanduser(scan_dir.strip())
        if not os.path.isabs(cand):
            cand = os.path.abspath(os.path.join(BASE_DIR, cand))
        if os.path.isdir(cand):
            root = cand
        else:
            raise FileNotFoundError(f"Không tìm thấy thư mục: {cand}")

    models_found = []
    classids_found = []
    root_depth = root.rstrip(os.sep).count(os.sep)

    for cur_dir, dirs, files in os.walk(root):
        cur_depth = cur_dir.rstrip(os.sep).count(os.sep) - root_depth
        dirs[:] = [d for d in sorted(dirs) if d not in IGNORE_DIRS and not d.startswith(".")]
        if cur_depth >= max_depth:
            dirs[:] = []

        for fname in sorted(files):
            if fname.startswith("."):
                continue
            ext = os.path.splitext(fname)[1].lower()
            full_path = os.path.join(cur_dir, fname)
            rel_path = os.path.relpath(full_path, root).replace("\\", "/")

            if ext in MODEL_EXTS:
                try:
                    st = os.stat(full_path)
                    models_found.append(
                        {
                            "name": fname,
                            "rel_path": rel_path,
                            "abs_path": full_path,
                            "ext": ext,
                            "size_mb": round(st.st_size / (1024 * 1024), 2),
                            "mtime": st.st_mtime,
                        }
                    )
                except OSError:
                    pass
            elif ext in CLASSID_EXTS and fname.lower() not in IGNORE_CLASS_FILES:
                try:
                    st = os.stat(full_path)
                    if st.st_size <= 10 * 1024 * 1024:  # <= 10MB
                        classids_found.append(
                            {
                                "name": fname,
                                "rel_path": rel_path,
                                "abs_path": full_path,
                                "ext": ext,
                                "size_kb": round(st.st_size / 1024, 1),
                            }
                        )
                except OSError:
                    pass

    models_found.sort(key=lambda x: (-x["mtime"], x["rel_path"]))
    return {
        "scan_dir": root,
        "models": models_found,
        "classid_files": classids_found,
    }


# ==============================================================================
# 1. PARSE CLASS ID FILES (.xlsx, .csv, .yaml, .json, .txt)
# ==============================================================================
def parse_classid_bytes(raw_bytes: bytes, filename: str) -> dict[int, str]:
    ext = os.path.splitext(filename)[1].lower()
    class_map: dict[int, str] = {}

    if ext in {".xlsx", ".xls"}:
        import pandas as pd

        df = pd.read_excel(io.BytesIO(raw_bytes))
        cols = list(df.columns)
        id_col = None
        name_col = None
        for c in cols:
            cl = str(c).lower()
            if id_col is None and ("id" in cl or "stt" in cl or "index" in cl):
                id_col = c
            elif name_col is None and any(k in cl for k in ["en", "name", "class", "label", "vi", "tên"]):
                name_col = c
        if name_col is None:
            name_col = cols[-1]
        for idx, row in df.iterrows():
            cid = int(row[id_col]) if (id_col is not None and pd.notna(row[id_col])) else int(idx)
            cname = str(row[name_col]).strip()
            class_map[cid] = cname

    elif ext == ".csv":
        import pandas as pd

        df = pd.read_csv(io.BytesIO(raw_bytes))
        cols = list(df.columns)
        if len(cols) >= 2 and str(cols[0]).lower() in {"id", "class_id", "index"}:
            for _, row in df.iterrows():
                class_map[int(row[cols[0]])] = str(row[cols[-1]]).strip()
        else:
            for idx, row in df.iterrows():
                class_map[int(idx)] = str(row[cols[-1]]).strip()

    elif ext in {".yaml", ".yml"}:
        import yaml

        meta = yaml.safe_load(raw_bytes.decode("utf-8", errors="ignore"))
        names = meta.get("names", []) if isinstance(meta, dict) else []
        if isinstance(names, list):
            for i, n in enumerate(names):
                class_map[i] = str(n)
        elif isinstance(names, dict):
            for k, v in names.items():
                class_map[int(k)] = str(v)

    elif ext == ".json":
        obj = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
        if isinstance(obj, list):
            for i, n in enumerate(obj):
                class_map[i] = str(n)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                class_map[int(k)] = str(v)

    else:
        lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
        for line in lines:
            s = line.strip()
            if not s:
                continue
            parts = s.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                class_map[int(parts[0])] = parts[1].strip()
            else:
                class_map[len(class_map)] = s

    return class_map


# ==============================================================================
# 2. TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG OPENCV (KHỚP 100% DENTAL-DESEASSE.IPYNB)
# ==============================================================================
def preprocess_dental_image(img_bgr, img_size=224, crop_ratio=0.90):
    h, w = img_bgr.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    cropped = img_bgr[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)


def _safe_channel_stats(vals):
    vals_f = vals.astype(np.float32)
    mean_v = float(vals_f.mean())
    std_v = float(vals_f.std())
    skew_v = float(np.nan_to_num(skew(vals_f), nan=0.0)) if vals_f.size > 2 and std_v > 1e-6 else 0.0
    return np.array([mean_v, std_v, skew_v], dtype=np.float32)


def extract_color_features(img_bgr, glare_l_thresh=245):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    valid_mask = (L <= glare_l_thresh).astype(np.uint8) * 255
    valid_bool = valid_mask > 0
    if valid_bool.mean() < 0.20:
        valid_mask = None
        valid_bool = np.ones_like(L, dtype=bool)

    feats = []
    for ch_idx, bins, rng in [(0, 16, [0, 180]), (1, 8, [0, 256]), (2, 8, [0, 256])]:
        hist = cv2.calcHist([hsv], [ch_idx], valid_mask, [bins], rng).ravel()
        hist = hist / (hist.sum() + 1e-7)
        feats.append(hist)
        feats.append(_safe_channel_stats(hsv[:, :, ch_idx][valid_bool]))

    for ch_idx in range(3):
        hist = cv2.calcHist([lab], [ch_idx], valid_mask, [16], [0, 256]).ravel()
        hist = hist / (hist.sum() + 1e-7)
        feats.append(hist)
        feats.append(_safe_channel_stats(lab[:, :, ch_idx][valid_bool]))

    denom = float(valid_bool.sum()) + 1e-7
    feats.append(
        np.array(
            [
                np.sum((L < 60) & valid_bool) / denom,
                np.sum((a > 145) & valid_bool) / denom,
                np.sum((b > 145) & valid_bool) / denom,
            ],
            dtype=np.float32,
        )
    )
    return np.concatenate(feats).astype(np.float32)


def extract_full_features(img_bgr, glare_l_thresh=245):
    color_vec = extract_color_features(img_bgr, glare_l_thresh=glare_l_thresh)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    lbp = local_binary_pattern(gray_eq, P=16, R=2, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 19), range=(0, 18))
    lbp_hist = lbp_hist.astype(np.float32) / (lbp_hist.sum() + 1e-7)

    gray_q = (gray_eq >> 3).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_vec = np.concatenate(
        [
            graycoprops(glcm, prop).mean(axis=1)
            for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
        ]
    ).astype(np.float32)

    hog_vec = hog(
        gray_eq,
        orientations=9,
        pixels_per_cell=(64, 64),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([color_vec, lbp_hist, glcm_vec, hog_vec]).astype(np.float32)


def generate_cielab_masks(img_bgr, img_size=224, crop_ratio=0.90, glare_l_thresh=245):
    roi_bgr = preprocess_dental_image(img_bgr, img_size=img_size, crop_ratio=crop_ratio)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    valid = L <= glare_l_thresh

    m_dark = ((L < 60) & valid).astype(np.uint8) * 255
    m_red = np.zeros_like(roi_bgr)
    m_red[(a > 145) & valid] = (40, 40, 235)
    m_yellow = np.zeros_like(roi_bgr)
    m_yellow[(b > 145) & valid] = (30, 210, 245)

    items = [
        (m_dark, f"Vùng tối L<60 ({(m_dark > 0).mean()*100:.1f}%)"),
        (m_red, f"Vùng đỏ a>145 ({((a > 145) & valid).mean()*100:.1f}%)"),
        (m_yellow, f"Vùng vàng b>145 ({((b > 145) & valid).mean()*100:.1f}%)"),
    ]
    out = []
    for mat, title in items:
        ok, buf = cv2.imencode(".png", mat)
        if ok:
            out.append({"title": title, "b64": base64.b64encode(buf.tobytes()).decode("ascii")})
    return out


# ==============================================================================
# 3. NẠP & TỰ ĐỘNG NHẬN DIỆN KIẾN TRÚC MÔ HÌNH (.pth / .joblib)
# ==============================================================================
def _strip_prefix(state_dict):
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def _load_bundle_from_filepath(file_path: str, filename: str, cache_key: str):
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    ext = os.path.splitext(filename)[1].lower()

    if ext in {".joblib", ".pkl"}:
        artifact = joblib.load(file_path)
        if isinstance(artifact, dict) and "model" in artifact:
            clf = artifact["model"]
            classes = list(artifact.get("classes", []))
            feature_set = str(artifact.get("feature_set", "Full (273d)"))
            img_size = int(artifact.get("img_size", 224))
            crop_ratio = float(artifact.get("crop_ratio", 0.90))
            glare_l_thresh = int(artifact.get("glare_l_thresh", 245))
        else:
            clf = artifact
            classes = list(getattr(clf, "classes_", []))
            n_in = getattr(clf, "n_features_in_", 273)
            feature_set = "101d" if n_in == 101 else f"{n_in}d"
            img_size, crop_ratio, glare_l_thresh = 224, 0.90, 245

        arch_name = type(clf[-1] if hasattr(clf, "__getitem__") else clf).__name__
        bundle = {
            "kind": "joblib",
            "task_type": "classification",
            "arch": f"{arch_name} ({feature_set})",
            "model": clf,
            "classes": [str(c) for c in classes],
            "num_classes": len(classes) if classes else None,
            "feature_set": feature_set,
            "img_size": img_size,
            "crop_ratio": crop_ratio,
            "glare_l_thresh": glare_l_thresh,
        }
        MODEL_CACHE[cache_key] = bundle
        return bundle

    # PyTorch .pth / .pt
    ckpt = torch.load(file_path, map_location=DEVICE, weights_only=False)
    classes = []
    img_size = None
    crop_ratio = None
    arch_hint = ""

    if isinstance(ckpt, dict):
        classes = [str(c) for c in ckpt.get("classes", [])]
        img_size = ckpt.get("img_size", None)
        crop_ratio = ckpt.get("crop_ratio", None)
        arch_hint = str(ckpt.get("arch", ""))
        state_dict = (
            ckpt.get("state_dict")
            or ckpt.get("model_state_dict")
            or ckpt.get("model")
            or ckpt
        )
    else:
        state_dict = ckpt.state_dict() if hasattr(ckpt, "state_dict") else ckpt

    state_dict = _strip_prefix(state_dict)
    keys = list(state_dict.keys())

    # Case A: Object Detection (Faster R-CNN)
    if any("roi_heads.box_predictor" in k or k.startswith("rpn.") for k in keys):
        cls_w = state_dict["roi_heads.box_predictor.cls_score.weight"]
        num_classes = int(cls_w.shape[0])

        if any("backbone.body.0." in k or "backbone.body.1." in k for k in keys):
            if any("backbone.body.16." in k for k in keys):
                net = fasterrcnn_mobilenet_v3_large_fpn(weights=None)
                arch_name = "FasterRCNN-MobileNetV3-Large-FPN"
            else:
                net = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None)
                arch_name = "FasterRCNN-MobileNetV3-320-FPN"
        elif any("roi_heads.box_head.fc6" in k for k in keys):
            net = fasterrcnn_resnet50_fpn(weights=None)
            arch_name = "FasterRCNN-ResNet50-FPN (v1)"
        else:
            net = fasterrcnn_resnet50_fpn_v2(weights=None)
            arch_name = "FasterRCNN-ResNet50-FPN-v2"

        in_f = net.roi_heads.box_predictor.cls_score.in_features
        net.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
        net.load_state_dict(state_dict, strict=True)
        net.to(DEVICE).eval()

        bundle = {
            "kind": "pth",
            "task_type": "detection",
            "arch": arch_name,
            "model": net,
            "classes": classes,
            "num_classes": num_classes,
            "img_size": int(img_size) if img_size else 640,
            "crop_ratio": float(crop_ratio) if crop_ratio is not None else 1.0,
        }
        MODEL_CACHE[cache_key] = bundle
        return bundle

    # Case B: Image Classification (ResNet18 / ResNet50)
    if "fc.1.weight" in state_dict or "fc.weight" in state_dict:
        fc_key = "fc.1.weight" if "fc.1.weight" in state_dict else "fc.weight"
        num_classes = int(state_dict[fc_key].shape[0])
        in_features = int(state_dict[fc_key].shape[1])

        if "resnet50" in arch_hint.lower() or in_features == 2048:
            net = models.resnet50(weights=None)
            arch_name = "ResNet50"
        else:
            net = models.resnet18(weights=None)
            arch_name = "ResNet18"

        if fc_key == "fc.1.weight":
            net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, num_classes))
        else:
            net.fc = nn.Linear(net.fc.in_features, num_classes)

        net.load_state_dict(state_dict, strict=True)
        net.to(DEVICE).eval()

        bundle = {
            "kind": "pth",
            "task_type": "classification",
            "arch": arch_name,
            "model": net,
            "classes": classes,
            "num_classes": num_classes,
            "img_size": int(img_size) if img_size else 224,
            "crop_ratio": float(crop_ratio) if crop_ratio is not None else 0.90,
        }
        MODEL_CACHE[cache_key] = bundle
        return bundle

    raise ValueError("Không nhận diện được kiến trúc từ state_dict của file .pth.")


def resolve_model_bundle(payload: dict):
    # Ưu tiên model_path (chọn trực tiếp từ danh sách trên web, không cần upload lại file)
    model_path = payload.get("model_path")
    if model_path:
        abs_path = model_path if os.path.isabs(model_path) else os.path.abspath(os.path.join(BASE_DIR, model_path))
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {abs_path}")
        st = os.stat(abs_path)
        cache_key = f"path::{abs_path}::{st.st_mtime_ns}::{st.st_size}"
        return _load_bundle_from_filepath(abs_path, os.path.basename(abs_path), cache_key)

    # Fallback: model_b64 (kéo thả file từ trình duyệt)
    if payload.get("model_b64") and payload.get("model_filename"):
        raw_bytes = base64.b64decode(payload["model_b64"])
        digest = hashlib.sha256(raw_bytes).hexdigest()
        cache_key = f"b64::{digest}"
        if cache_key in MODEL_CACHE:
            return MODEL_CACHE[cache_key]
        ext = os.path.splitext(payload["model_filename"])[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name
        try:
            return _load_bundle_from_filepath(tmp_path, payload["model_filename"], cache_key)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    raise ValueError("Chưa chọn hoặc tải lên file mô hình.")


# ==============================================================================
# 4. THỰC THI SUY LUẬN
# ==============================================================================
def run_prediction(payload: dict) -> dict:
    t0 = time.perf_counter()
    bundle = resolve_model_bundle(payload)

    # Resolve class_map
    class_map: dict[int, str] = {}
    if payload.get("class_map"):
        class_map = {int(k): str(v) for k, v in payload["class_map"].items()}
    elif payload.get("classid_path"):
        cpath = payload["classid_path"]
        abs_cpath = cpath if os.path.isabs(cpath) else os.path.abspath(os.path.join(BASE_DIR, cpath))
        with open(abs_cpath, "rb") as fc:
            parsed = parse_classid_bytes(fc.read(), os.path.basename(abs_cpath))
        if payload.get("prepend_bg"):
            class_map = {0: "__background__"}
            for k, v in parsed.items():
                class_map[int(k) + 1] = v
        else:
            class_map = parsed
    elif payload.get("classid_b64") and payload.get("classid_filename"):
        raw_cls = base64.b64decode(payload["classid_b64"])
        parsed = parse_classid_bytes(raw_cls, payload["classid_filename"])
        if payload.get("prepend_bg"):
            class_map = {0: "__background__"}
            for k, v in parsed.items():
                class_map[int(k) + 1] = v
        else:
            class_map = parsed
    elif bundle.get("classes"):
        class_map = {i: c for i, c in enumerate(bundle["classes"])}

    def get_name(cid: int) -> str:
        return class_map.get(cid, f"Class_{cid}")

    img_bytes = base64.b64decode(payload["image_b64"])
    np_buf = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Không thể giải mã ảnh đầu vào.")

    img_size = int(payload.get("img_size") or bundle.get("img_size") or 224)
    crop_ratio = float(
        payload.get("crop_ratio") if payload.get("crop_ratio") is not None else bundle.get("crop_ratio", 0.90)
    )
    conf_thresh = float(payload.get("conf_thresh", 0.50))
    top_k = int(payload.get("top_k", 5))
    show_masks = bool(payload.get("show_masks", False))

    masks = []
    if show_masks and bundle["task_type"] == "classification":
        masks = generate_cielab_masks(
            img_bgr,
            img_size=img_size,
            crop_ratio=crop_ratio,
            glare_l_thresh=bundle.get("glare_l_thresh", 245),
        )

    # Branch 1: Joblib (OpenCV + Sklearn)
    if bundle["kind"] == "joblib":
        roi_bgr = preprocess_dental_image(img_bgr, img_size=img_size, crop_ratio=crop_ratio)
        f_vec = extract_full_features(roi_bgr, glare_l_thresh=bundle.get("glare_l_thresh", 245))
        clf = bundle["model"]
        n_expected = getattr(clf, "n_features_in_", None)
        if "101d" in bundle.get("feature_set", "") or n_expected == 101:
            x_in = f_vec[:101].reshape(1, -1)
        else:
            x_in = f_vec.reshape(1, -1)

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(x_in)[0]
        else:
            pred_idx = int(clf.predict(x_in)[0])
            n_cls = max(len(class_map), pred_idx + 1)
            probs = np.zeros(n_cls, dtype=np.float32)
            probs[pred_idx] = 1.0

        order = np.argsort(-probs)[:top_k]
        preds = [
            {"class_id": int(i), "class_name": get_name(int(i)), "score": float(probs[i])}
            for i in order
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "task_type": "classification",
            "arch": bundle["arch"],
            "predictions": preds,
            "masks": masks,
            "latency_ms": latency_ms,
        }

    # Branch 2: PyTorch Object Detection (Faster R-CNN)
    if bundle["task_type"] == "detection":
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = transforms.ToTensor()(Image.fromarray(img_rgb)).to(DEVICE)
        with torch.no_grad():
            out = bundle["model"]([tensor_in])[0]

        boxes = out["boxes"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].cpu().numpy()

        detections = []
        for box, cid, sc in zip(boxes, labels, scores):
            if float(sc) < conf_thresh:
                continue
            detections.append(
                {
                    "box": [float(v) for v in box],
                    "class_id": int(cid),
                    "class_name": get_name(int(cid)),
                    "score": float(sc),
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "task_type": "detection",
            "arch": bundle["arch"],
            "detections": detections,
            "latency_ms": latency_ms,
        }

    # Branch 3: PyTorch Classification (ResNet)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    if crop_ratio < 0.999:
        w, h = pil_img.size
        cw, ch = int(w * crop_ratio), int(h * crop_ratio)
        left, top = (w - cw) // 2, (h - ch) // 2
        pil_img = pil_img.crop((left, top, left + cw, top + ch))

    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    tensor_in = tf(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = bundle["model"](tensor_in)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    order = np.argsort(-probs)[:top_k]
    preds = [
        {"class_id": int(i), "class_name": get_name(int(i)), "score": float(probs[i])}
        for i in order
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "task_type": "classification",
        "arch": bundle["arch"],
        "predictions": preds,
        "masks": masks,
        "latency_ms": latency_ms,
    }


# ==============================================================================
# 5. HTTP SERVER (HỖ TRỢ CORS + SERVE LUÔN MODEL_TESTER-V2.HTML)
# ==============================================================================
class InferenceHandler(BaseHTTPRequestHandler):
    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, data: dict, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "device": str(DEVICE), "base_dir": BASE_DIR})
            return

        if self.path == "/list_models":
            try:
                self._send_json(scan_local_workspace())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if self.path in {"/", "/index.html", "/model_tester.html", "/model_tester-v2.html"}:
            for candidate_html in ["model_tester-v2.html", "model_tester.html"]:
                html_path = os.path.join(BASE_DIR, candidate_html)
                if os.path.isfile(html_path):
                    with open(html_path, "rb") as f:
                        content = f.read()
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if self.path == "/list_models":
                res = scan_local_workspace(payload.get("scan_dir"))
                self._send_json(res)
            elif self.path == "/inspect_model":
                info = resolve_model_bundle(payload)
                self._send_json(
                    {
                        "kind": info["kind"],
                        "task_type": info["task_type"],
                        "arch": info["arch"],
                        "num_classes": info["num_classes"],
                        "classes": info.get("classes", []),
                        "img_size": info.get("img_size"),
                        "crop_ratio": info.get("crop_ratio"),
                    }
                )
            elif self.path == "/parse_classid":
                if payload.get("classid_path"):
                    cpath = payload["classid_path"]
                    abs_cpath = cpath if os.path.isabs(cpath) else os.path.abspath(os.path.join(BASE_DIR, cpath))
                    with open(abs_cpath, "rb") as fc:
                        cmap = parse_classid_bytes(fc.read(), os.path.basename(abs_cpath))
                else:
                    b = base64.b64decode(payload["classid_b64"])
                    cmap = parse_classid_bytes(b, payload["classid_filename"])
                self._send_json({"class_map": cmap})
            elif self.path == "/predict":
                res = run_prediction(payload)
                self._send_json(res)
            else:
                self._send_json({"error": "Unknown endpoint"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def log_message(self, format, *args):
        print(f"[Server] {self.address_string()} - {format % args}")


if __name__ == "__main__":
    print(f"Đang khởi động Local Inference Server v2 tại http://{HOST}:{PORT} (Thiết bị: {DEVICE})")
    print(f"Thư mục gốc quét model: {BASE_DIR}")
    print("Mở trình duyệt tại http://127.0.0.1:8000 để chọn model trực tiếp trên web!")
    server = ThreadingHTTPServer((HOST, PORT), InferenceHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")

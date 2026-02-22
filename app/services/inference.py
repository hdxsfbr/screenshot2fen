from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from app.core.config import settings

CLASS_NAMES = ["bb", "bk", "bn", "bp", "bq", "br", "empty", "wb", "wk", "wn", "wp", "wq", "wr"]
FEN_MAP = {
    "empty": "",
    "wp": "P", "wn": "N", "wb": "B", "wr": "R", "wq": "Q", "wk": "K",
    "bp": "p", "bn": "n", "bb": "b", "br": "r", "bq": "q", "bk": "k",
}
MAX_COUNTS = {"wk": 1, "bk": 1, "wp": 8, "bp": 8, "wn": 2, "bn": 2, "wb": 2, "bb": 2, "wr": 2, "br": 2, "wq": 1, "bq": 1}


@lru_cache(maxsize=1)
def get_yolo() -> YOLO:
    return YOLO(settings.yolo_model_path)


@lru_cache(maxsize=1)
def get_tf() -> tf.keras.Model:
    return tf.keras.models.load_model(settings.tf_model_path)


def _crop_largest_board(img: np.ndarray) -> tuple[np.ndarray, list[int], float]:
    yolo = get_yolo()
    r = yolo.predict(source=img, conf=settings.yolo_conf, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        raise ValueError("No board detected")
    xyxy = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    i = int(np.argmax(areas))
    x1, y1, x2, y2 = xyxy[i].astype(int)
    crop = img[y1:y2, x1:x2]
    return crop, [int(x1), int(y1), int(x2), int(y2)], float(confs[i])


def _split_squares(crop: np.ndarray) -> list[list[np.ndarray]]:
    h, w = crop.shape[:2]
    s = min(h, w)
    y = (h - s) // 2
    x = (w - s) // 2
    board = crop[y:y + s, x:x + s]
    q = s // 8
    if q < 4:
        raise ValueError("Board crop too small")
    return [[board[r * q:(r + 1) * q, c * q:(c + 1) * q] for c in range(8)] for r in range(8)]


def _probs_grid(squares: list[list[np.ndarray]]) -> np.ndarray:
    clf = get_tf()
    probs = np.zeros((8, 8, len(CLASS_NAMES)), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            x = cv2.resize(squares[r][c], (96, 96))
            p = clf.predict(np.expand_dims(x, 0), verbose=0)[0]
            probs[r, c] = p
    return probs


def _topk_grid(probs: np.ndarray, k: int) -> list[list[list[tuple[str, float]]]]:
    out: list[list[list[tuple[str, float]]]] = [[[] for _ in range(8)] for _ in range(8)]
    for r in range(8):
        for c in range(8):
            p = probs[r, c]
            idx = np.argsort(-p)[:k]
            out[r][c] = [(CLASS_NAMES[i], float(p[i])) for i in idx]
    return out


def _decode_with_constraints(topk: list[list[list[tuple[str, float]]]]) -> tuple[list[list[str]], list[list[float]], list[str]]:
    pred = [[topk[r][c][0][0] for c in range(8)] for r in range(8)]
    conf = [[topk[r][c][0][1] for c in range(8)] for r in range(8)]
    warnings: list[str] = []

    def counts(board: list[list[str]]) -> dict[str, int]:
        d: dict[str, int] = {}
        for row in board:
            for cls in row:
                d[cls] = d.get(cls, 0) + 1
        return d

    def candidates(target: str) -> list[tuple[float, int, int]]:
        cells = []
        for r in range(8):
            for c in range(8):
                if pred[r][c] == target:
                    top1 = topk[r][c][0][1]
                    top2 = topk[r][c][1][1] if len(topk[r][c]) > 1 else 0.0
                    cells.append((top1 - top2, r, c))
        return sorted(cells)

    # Reduce over-counts
    for cls, mx in MAX_COUNTS.items():
        cnt = counts(pred).get(cls, 0)
        if cnt <= mx:
            continue
        warnings.append(f"{cls} over limit ({cnt}>{mx}), attempting repair")
        excess = cnt - mx
        for _, r, c in candidates(cls)[:excess]:
            for alt_cls, alt_p in topk[r][c][1:]:
                if alt_cls in ("wk", "bk") and counts(pred).get(alt_cls, 0) >= 1:
                    continue
                pred[r][c] = alt_cls
                conf[r][c] = alt_p
                break

    # Ensure kings exist
    for king in ("wk", "bk"):
        if counts(pred).get(king, 0) == 1:
            continue
        warnings.append(f"{king} missing or duplicated, attempting repair")
        best: tuple[float, int, int] | None = None
        for r in range(8):
            for c in range(8):
                for cls, p in topk[r][c]:
                    if cls == king:
                        if best is None or p > best[0]:
                            best = (p, r, c)
        if best:
            _, rr, cc = best
            pred[rr][cc] = king

    return pred, conf, warnings


def _to_fen(pred: list[list[str]], orientation: str) -> str:
    board = pred if orientation == "white" else [list(reversed(r)) for r in reversed(pred)]
    ranks = []
    for row in board:
        out, empty = "", 0
        for cls in row:
            ch = FEN_MAP.get(cls, "")
            if ch == "":
                empty += 1
            else:
                if empty:
                    out += str(empty)
                    empty = 0
                out += ch
        if empty:
            out += str(empty)
        ranks.append(out if out else "8")
    return "/".join(ranks)


def infer_fen_from_image(img_bgr: np.ndarray) -> dict[str, Any]:
    crop, bbox, det_conf = _crop_largest_board(img_bgr)
    squares = _split_squares(crop)
    probs = _probs_grid(squares)
    topk = _topk_grid(probs, settings.top_k)
    pred, conf, warnings = _decode_with_constraints(topk)

    orientation = settings.orientation_default
    fen = _to_fen(pred, orientation)

    flat_conf = np.array(conf).reshape(-1)
    piece_counts: dict[str, int] = {}
    for row in pred:
        for cls in row:
            piece_counts[cls] = piece_counts.get(cls, 0) + 1

    if piece_counts.get("wk", 0) != 1 or piece_counts.get("bk", 0) != 1:
        warnings.append("Board still potentially invalid (king count)")

    confidence_summary = {
        "detector_confidence": det_conf,
        "mean_square_confidence": float(np.mean(flat_conf)),
        "min_square_confidence": float(np.min(flat_conf)),
        "low_conf_squares": int(np.sum(flat_conf < settings.low_conf_threshold)),
    }

    return {
        "fen": fen,
        "orientation": orientation,
        "board_bbox": bbox,
        "confidence_summary": confidence_summary,
        "warnings": list(dict.fromkeys(warnings)),
        "piece_counts": piece_counts,
    }

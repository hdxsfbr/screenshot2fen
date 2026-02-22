#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np

CLASSES = ["bb", "bk", "bn", "bp", "bq", "br", "empty", "wb", "wk", "wn", "wp", "wq", "wr"]


def class_from_piece(piece: chess.Piece | None) -> str:
    if piece is None:
        return "empty"
    prefix = "w" if piece.color == chess.WHITE else "b"
    m = {
        chess.PAWN: "p",
        chess.KNIGHT: "n",
        chess.BISHOP: "b",
        chess.ROOK: "r",
        chess.QUEEN: "q",
        chess.KING: "k",
    }
    return prefix + m[piece.piece_type]


def board_square_from_image_rc(r: int, c: int, orientation_white_bottom: bool) -> chess.Square:
    # Image row r: top->bottom, col c: left->right
    if orientation_white_bottom:
        file_idx = c
        rank_idx = 7 - r
    else:
        file_idx = 7 - c
        rank_idx = r
    return chess.square(file_idx, rank_idx)


def random_board(max_plies: int, rng: random.Random) -> chess.Board:
    b = chess.Board()
    plies = rng.randint(0, max_plies)
    for _ in range(plies):
        if b.is_game_over():
            break
        moves = list(b.legal_moves)
        b.push(rng.choice(moves))
    return b


def render_board_png(board: chess.Board, size: int, orientation_white_bottom: bool, light: str, dark: str) -> np.ndarray:
    svg = chess.svg.board(
        board,
        size=size,
        coordinates=False,
        orientation=chess.WHITE if orientation_white_bottom else chess.BLACK,
        colors={"square light": light, "square dark": dark},
    )
    png_bytes = cairosvg.svg2png(bytestring=svg.encode("utf-8"))
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def split_and_save(board_img: np.ndarray, board_state: chess.Board, orientation_white_bottom: bool, out_root: Path, prefix: str):
    h, w = board_img.shape[:2]
    s = min(h, w)
    board_img = board_img[:s, :s]
    q = s // 8

    for r in range(8):
        for c in range(8):
            y1, y2 = r * q, (r + 1) * q
            x1, x2 = c * q, (c + 1) * q
            crop = board_img[y1:y2, x1:x2]

            sq = board_square_from_image_rc(r, c, orientation_white_bottom)
            label = class_from_piece(board_state.piece_at(sq))

            cls_dir = out_root / label
            cls_dir.mkdir(parents=True, exist_ok=True)
            out = cls_dir / f"{prefix}_r{r}c{c}.png"
            cv2.imwrite(str(out), crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-boards", type=int, default=500)
    ap.add_argument("--max-plies", type=int, default=40)
    ap.add_argument("--out", type=str, default="/home/hdx/code/notebooks/chess-piece-data/data_synth")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        (out_root / c).mkdir(parents=True, exist_ok=True)

    # A few color themes
    themes = [
        ("#EEEED2", "#769656"),
        ("#F0D9B5", "#B58863"),
        ("#DEE3E6", "#8CA2AD"),
        ("#EEEED2", "#B5C99A"),
    ]

    for i in range(args.num_boards):
        b = random_board(args.max_plies, rng)
        orientation_white_bottom = rng.choice([True, False])
        size = rng.choice([320, 384, 448, 512, 640])
        light, dark = rng.choice(themes)

        img = render_board_png(b, size=size, orientation_white_bottom=orientation_white_bottom, light=light, dark=dark)

        # Optional mild blur/compression artifacts
        if rng.random() < 0.25:
            k = rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)

        prefix = f"b{i:05d}_{'w' if orientation_white_bottom else 'b'}"
        split_and_save(img, b, orientation_white_bottom, out_root, prefix)

        if (i + 1) % 50 == 0:
            print(f"Generated {i+1}/{args.num_boards} boards")

    # Print class counts
    print("\nDone. Class counts:")
    for c in CLASSES:
        n = len(list((out_root / c).glob("*.png")))
        print(f"  {c}: {n}")


if __name__ == "__main__":
    main()

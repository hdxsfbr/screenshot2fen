# screenshot2fen

HTTP API that accepts a screenshot image and returns a best-effort FEN.

Pipeline:
1. YOLO detects boards -> largest board selected
2. Square crop + 8x8 split
3. TensorFlow classifier predicts each square (top-k)
4. Constrained decoder repairs invalid piece counts where possible
5. API returns FEN + warnings + confidence summary

## Endpoints
- `GET /health`
- `POST /fen` (multipart `file`)
- `POST /fen/base64`

## Run locally (host)
```bash
cd ~/code/screenshot2fen
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export YOLO_MODEL_PATH=notebooks/runs/detect/fen-yolo/chessboard_v1/weights/best.pt
export TF_MODEL_PATH=notebooks/chess-piece-data/tf13_merged_best.keras
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Run with Docker (LAN accessible)
```bash
cd ~/code/screenshot2fen
docker compose up --build -d
```

From your Mac on same LAN:
```bash
curl http://<HOST_LAN_IP>:8000/health
curl -X POST http://<HOST_LAN_IP>:8000/fen \
  -F "file=@/path/to/screenshot.png"
```

## Example response
```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
  "orientation": "black",
  "board_bbox": [1110,220,2418,1514],
  "confidence_summary": {
    "detector_confidence": 0.93,
    "mean_square_confidence": 0.89,
    "min_square_confidence": 0.42,
    "low_conf_squares": 5
  },
  "warnings": ["bp over limit (10>8), attempting repair"],
  "piece_counts": {"empty": 30, "bp": 8, "wp": 8}
}
```

## Notes
- If board is still invalid after repairs, API returns best-effort FEN + warnings.
- Tune thresholds with env vars in `docker-compose.yml`.

## Tests
```bash
pytest -q
```

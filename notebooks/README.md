# Notebooks

## chess_board_detector_public.ipynb

Full development notebook for the Screenshot → FEN pipeline.

### Setup

You'll need to provide your own chess screenshot images:
- Place them as `chess_screenshot_sample_1.png`, `chess_screenshot_sample_2.png`, etc. in this directory.
- Any chess.com (or similar) screenshot with a visible board will work.

### Large files not in git

Model weights and training data are excluded from the repo due to size. 
The notebook will train/generate them when you run the relevant cells:
- `chess-piece-data/` — training images and trained `.keras` models
- `fen-data/` — YOLO training data  
- `runs/` — YOLO weights (`.pt`)

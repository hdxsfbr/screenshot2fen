from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "screenshot2fen"
    yolo_model_path: str = "/home/hdx/code/notebooks/runs/detect/fen-yolo/chessboard_v1/weights/best.pt"
    tf_model_path: str = "/home/hdx/code/notebooks/chess-piece-data/tf13_merged_best.keras"
    yolo_conf: float = 0.25
    top_k: int = 3
    orientation_default: str = "black"
    low_margin_threshold: float = 0.08
    low_conf_threshold: float = 0.55

    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()

from pydantic import BaseModel


class FenResponse(BaseModel):
    fen: str
    orientation: str
    board_bbox: list[int]
    confidence_summary: dict
    warnings: list[str]
    piece_counts: dict

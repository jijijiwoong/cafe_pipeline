"""데이터 계약 — 다운스트림은 FrameResult만 구독한다."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Detection:
    """YOLO 감지 1개 (사람/짐 공통)."""
    xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str


@dataclass
class Track:
    """BoT-SORT 단기 추적 + OSNet 임베딩."""
    track_id: int
    xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int = 0
    cls_name: str = "person"
    persistent_id: int | None = None     # Identity Layer 발급 ID (Gallery 연동용)
    embedding: np.ndarray | None = None  # L2 정규화 OSNet 벡터; with_reid=False면 None


@dataclass
class FrameResult:
    """매 프레임 다운스트림으로 가는 단일 출력 — 이 계약을 깨지 마라."""
    frame_idx: int
    timestamp: float          # frame_idx / fps (누적 시간)
    tracks: list[Track]
    luggage: list[Detection]  # 좌석 ROI 짐 유무 판정용
    new_track_ids: list[int]
    lost_track_ids: list[int]

    def track_by_id(self, track_id: int) -> Track | None:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

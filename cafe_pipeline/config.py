"""모든 튜닝 노브를 한 곳에 모은다."""
from __future__ import annotations
from dataclasses import dataclass, field

# 아이템 카테고리 — verify.py 색상 분류용
DRINK_KEYWORDS  = ("cup", "mug", "coffee", "tea", "bottle", "water",
                   "drink", "glass", "bowl", "tray", "food")
BAG_KEYWORDS    = ("bag", "backpack", "handbag", "suitcase", "luggage", "umbrella")
DEVICE_KEYWORDS = ("laptop", "phone", "computer", "keyboard", "mouse",
                   "headphone", "tablet", "monitor")


@dataclass
class Config:
    # ─── YOLO-World ──────────────────────────────────────────────
    weights:     str  = "yolov8x-worldv2.pt"   # s/m/l/x 선택 가능
    imgsz:       int  = 1280
    person_conf: float = 0.25   # 작은/먼 사람도 잡도록 낮춤
    item_conf:   float = 0.15   # 작은 물건 recall 우선
    device:      str  = "cuda:0"
    half:        bool = True

    # ─── 탐지 어휘 (자유롭게 수정) ───────────────────────────────
    # "person"은 반드시 첫 번째 — 내부적으로 cls_id=0 으로 고정됨
    person_class: str = "person"
    item_classes: list = field(default_factory=lambda: [
        # 음료·음식
        "cup", "coffee cup", "tumbler",
        "bottle",
        "food tray",
        # 전자기기
        "laptop computer",
        "smartphone",
        "earphones",
        # 가방·짐
        "backpack", "handbag",
        # 문구류 (중간 크기 객체 — 구체적 이름이 중요)
        "notebook", "spiral notebook",
        "book", "textbook",
        "pencil case",
        # 기타
        "umbrella",
    ])

    # ─── ReID ────────────────────────────────────────────────────
    reid_weights:  str   = "osnet_x0_25_msmt17.pt"
    with_reid:     bool  = True

    # ─── BoT-SORT ────────────────────────────────────────────────
    track_high_thresh:  float = 0.35  # 낮춰서 작은 객체도 1차 매칭
    track_low_thresh:   float = 0.05  # 2차 매칭(저신뢰 감지)까지 활용
    new_track_thresh:   float = 0.40  # 새 tracklet 생성 임계값 완화
    match_thresh:       float = 0.8
    proximity_thresh:   float = 0.5
    appearance_thresh:  float = 0.25
    track_buffer:       int   = 45    # 작은 객체가 잠깐 사라져도 유지
    cmc_method:         str   = "ecc"

    # ─── Lifecycle ───────────────────────────────────────────────
    # lost_patience >= track_buffer: BoT-SORT refind과 충돌 방지
    lost_patience_frames: int = 30

    # ─── ROI ─────────────────────────────────────────────────────
    rois: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lost_patience_frames < self.track_buffer:
            self.lost_patience_frames = self.track_buffer

    def to_cpu(self) -> "Config":
        """GPU 없는 환경에서 한 줄 전환."""
        self.device = "cpu"
        self.half   = False
        return self

    def botsort_evolve_dict(self) -> dict:
        return {
            "track_high_thresh": self.track_high_thresh,
            "track_low_thresh":  self.track_low_thresh,
            "new_track_thresh":  self.new_track_thresh,
            "match_thresh":      self.match_thresh,
            "proximity_thresh":  self.proximity_thresh,
            "appearance_thresh": self.appearance_thresh,
            "track_buffer":      self.track_buffer,
            "cmc_method":        self.cmc_method,
        }

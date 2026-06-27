"""Identity 레이어 — BoT-SORT 단기 track_id ↔ persistent_id 연결.

현재 역할 (Gallery 없는 단독 동작):
  - 새 tracklet → 순번 persistent_id 발급
  - 매 프레임   → last_seat ROI 갱신 + OSNet 임베딩 누적(평균)
  - tracklet 소멸 → last_seat ROI 짐 유무 확인 → AWAY/LEFT 판정

Gallery 연동 시 TODO 위치:
  - on_new_tracklet(): Gallery 임베딩 비교 → 복귀 or 신규 등록
  - on_lost_tracklet(): gallery.update_state(pid, state) 호출
"""
from __future__ import annotations
import numpy as np
from .schema import Track


def _overlap_ratio(inner: tuple, outer: tuple) -> float:
    """inner bbox 면적 중 outer와 겹치는 비율 (0~1)."""
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area  = (ax2 - ax1) * (ay2 - ay1)
    return inter / area if area > 0 else 0.0


class IdentityLayer:
    def __init__(
        self,
        rois: dict[str, tuple[int, int, int, int]],
        seat_overlap_thresh: float = 0.30,
        reid_sim_thresh: float     = 0.70,  # Gallery 연동 시 사용
    ) -> None:
        self._rois           = rois
        self._seat_thresh    = seat_overlap_thresh
        self._reid_thresh    = reid_sim_thresh   # TODO: Gallery.find_match() 에 전달

        self._next_pid: int                          = 1
        self._track_to_pid:   dict[int, int]         = {}  # track_id → persistent_id
        self._track_last_seat: dict[int, str]        = {}  # track_id → 좌석명
        self._track_embedding: dict[int, np.ndarray] = {}  # track_id → 누적 임베딩

    # ── 내부 헬퍼 ─────────────────────────────────────────────────────────

    def _find_seat(self, xyxy: tuple) -> str | None:
        """사람 bbox와 가장 많이 겹치는 좌석 ROI. 임계값 미만이면 None."""
        best_name, best_ratio = None, self._seat_thresh
        for name, roi in self._rois.items():
            r = _overlap_ratio(xyxy, roi)
            if r > best_ratio:
                best_ratio, best_name = r, name
        return best_name

    def _luggage_in_roi(self, seat_name: str, item_tracks: list[Track]) -> bool:
        """seat_name ROI 안에 아이템이 하나라도 있으면 True."""
        roi = self._rois.get(seat_name)
        if roi is None:
            return False
        x1, y1, x2, y2 = roi
        for item in item_tracks:
            cx = (item.xyxy[0] + item.xyxy[2]) / 2
            cy = (item.xyxy[1] + item.xyxy[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return True
        return False

    # ── 매 프레임 호출 ────────────────────────────────────────────────────

    def update_frame(self, tracks: list[Track]) -> None:
        """last_seat 갱신 + 임베딩 누적 (사람 track만)."""
        for t in tracks:
            if t.cls_id != 0:
                continue
            seat = self._find_seat(t.xyxy)
            if seat:
                self._track_last_seat[t.track_id] = seat
            if t.embedding is not None:
                prev = self._track_embedding.get(t.track_id)
                # 지수이동평균으로 임베딩 누적 (α=0.1)
                self._track_embedding[t.track_id] = (
                    t.embedding if prev is None
                    else (0.9 * prev + 0.1 * t.embedding)
                )

    # ── 이벤트 훅 ─────────────────────────────────────────────────────────

    def on_new_tracklet(self, track_id: int, embedding: np.ndarray | None) -> int:
        """새 tracklet 등장 → persistent_id 반환.

        Gallery 연동 시 이 자리에 추가:
            pid = gallery.find_match(embedding, thresh=self._reid_thresh)
            if pid is not None:          # 동일인 복귀
                gallery.set_state(pid, "SEATED")
            else:                        # 신규
                pid = gallery.register(embedding)
            self._track_to_pid[track_id] = pid
            return pid
        """
        pid = self._next_pid
        self._next_pid += 1
        self._track_to_pid[track_id] = pid
        if embedding is not None:
            self._track_embedding[track_id] = embedding
        return pid

    def on_lost_tracklet(
        self,
        track_id: int,
        item_tracks: list[Track],
    ) -> dict:
        """tracklet 소멸 → 상태 판정 dict 반환.

        반환값:
            pid       : persistent_id
            last_seat : 마지막 좌석명 (ROI 없으면 None)
            state     : "AWAY" | "LEFT"

        Gallery 연동 시 이 자리에 추가:
            gallery.update_state(result["pid"], result["state"],
                                 last_seat=result["last_seat"])
        """
        pid       = self._track_to_pid.get(track_id)
        last_seat = self._track_last_seat.get(track_id)
        has_luggage = (self._luggage_in_roi(last_seat, item_tracks)
                       if last_seat else False)
        state = "AWAY" if has_luggage else "LEFT"

        return {"pid": pid, "last_seat": last_seat, "state": state}

    # ── 조회 ──────────────────────────────────────────────────────────────

    def get_pid(self, track_id: int) -> int | None:
        return self._track_to_pid.get(track_id)

    def get_last_seat(self, track_id: int) -> str | None:
        return self._track_last_seat.get(track_id)

    def get_embedding(self, track_id: int) -> np.ndarray | None:
        return self._track_embedding.get(track_id)

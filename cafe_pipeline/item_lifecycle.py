"""아이템-사람 연관 추적 및 LEFT_BEHIND / TAKEN 판정.

연관 기준 (우선순위):
  1. IoU > held_iou_thresh  → 손에 들고 있음 (직접 겹침)
  2. 아이템 중심이 확장 bbox 내  → 테이블 위 등 근처에 있음

판정 로직:
  - 사람 LOST 이벤트 발생 시, 그 사람과 마지막으로 연관된 아이템을 pending에 등록
  - pending 아이템이 still active  → LEFT_BEHIND (즉시 확정)
  - pending 아이템이 taken_tolerance_frames 내에 사라짐 → 유보
  - taken_tolerance_frames 초과해도 미등장 → TAKEN
"""
from __future__ import annotations
from .schema import Track, ItemVerdict


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def _center_in_expanded_bbox(
    item_xyxy: tuple,
    person_xyxy: tuple,
    h_expand: float,
    v_expand: float,
) -> bool:
    px1, py1, px2, py2 = person_xyxy
    pw, ph = px2 - px1, py2 - py1
    ex1 = px1 - pw * h_expand
    ey1 = py1 - ph * h_expand
    ex2 = px2 + pw * h_expand
    ey2 = py2 + ph * v_expand   # 아래쪽(테이블 방향) 더 넓게
    cx = (item_xyxy[0] + item_xyxy[2]) / 2
    cy = (item_xyxy[1] + item_xyxy[3]) / 2
    return ex1 <= cx <= ex2 and ey1 <= cy <= ey2


class ItemLifecycleManager:
    def __init__(
        self,
        held_iou_thresh: float = 0.10,
        nearby_h_expand: float = 0.30,
        nearby_v_expand: float = 0.50,  # 아래로 50%: 앉은 사람 앞 테이블 커버
        taken_tolerance_frames: int = 90,  # ~3초(30fps 기준)
    ) -> None:
        self._held_iou   = held_iou_thresh
        self._h_expand   = nearby_h_expand
        self._v_expand   = nearby_v_expand
        self._tolerance  = taken_tolerance_frames

        self._item_last_person: dict[int, int] = {}   # item_id → 마지막 연관 person_id
        self._item_last_seen:   dict[int, int] = {}   # item_id → 마지막 감지 frame_idx
        self._item_cls:         dict[int, str] = {}   # item_id → cls_name
        self._pending:          dict[int, list[int]] = {}  # person_id → [item_ids]
        self._person_lost_frame: dict[int, int] = {}  # person_id → LOST 발생 frame
        self._current_held:     dict[int, int] = {}   # item_id → person_id (이번 프레임)

    def _find_holder(self, item: Track, persons: list[Track]) -> int | None:
        # 1순위: IoU 겹침 (손에 든 상태)
        best_pid, best_iou = None, self._held_iou
        for p in persons:
            iou = _iou(item.xyxy, p.xyxy)
            if iou > best_iou:
                best_iou, best_pid = iou, p.track_id
        if best_pid is not None:
            return best_pid
        # 2순위: 확장 bbox 포함 (테이블 위 근처)
        for p in persons:
            if _center_in_expanded_bbox(item.xyxy, p.xyxy,
                                        self._h_expand, self._v_expand):
                return p.track_id
        return None

    @property
    def current_held(self) -> dict[int, int]:
        """이번 프레임에서 사람과 연관된 아이템. {item_track_id: person_track_id}"""
        return dict(self._current_held)

    def update(
        self,
        tracks: list[Track],
        lost_person_ids: list[int],
        frame_idx: int,
    ) -> list[ItemVerdict]:
        person_tracks = [t for t in tracks if t.cls_id == 0]
        item_tracks   = [t for t in tracks if t.cls_id != 0]
        active_items  = {t.track_id for t in item_tracks}

        # 이번 프레임 연관 계산
        self._current_held = {}
        for item in item_tracks:
            self._item_last_seen[item.track_id] = frame_idx
            self._item_cls[item.track_id]        = item.cls_name
            pid = self._find_holder(item, person_tracks)
            if pid is not None:
                self._item_last_person[item.track_id] = pid
                self._current_held[item.track_id]     = pid

        # 사람 LOST → 연관 아이템 pending 등록
        for pid in lost_person_ids:
            associated = [
                iid for iid, holder in self._item_last_person.items()
                if holder == pid
            ]
            if associated:
                self._pending[pid]            = associated
                self._person_lost_frame[pid]  = frame_idx

        # pending 아이템 판정
        verdicts: list[ItemVerdict] = []
        resolved: list[int] = []

        for pid, item_ids in self._pending.items():
            all_done = True
            for iid in item_ids:
                if iid in active_items:
                    # 여전히 화면에 있음 → 두고 갔음
                    verdicts.append(ItemVerdict(
                        item_track_id  =iid,
                        cls_name       =self._item_cls.get(iid, "item"),
                        person_track_id=pid,
                        result         ="LEFT_BEHIND",
                    ))
                elif frame_idx - self._item_last_seen.get(iid, 0) <= self._tolerance:
                    # tolerance 내 — 아직 판정 유보
                    all_done = False
                else:
                    # tolerance 초과해도 안 보임 → 들고 갔음
                    verdicts.append(ItemVerdict(
                        item_track_id  =iid,
                        cls_name       =self._item_cls.get(iid, "item"),
                        person_track_id=pid,
                        result         ="TAKEN",
                    ))
            if all_done:
                resolved.append(pid)

        for pid in resolved:
            del self._pending[pid]
            del self._person_lost_frame[pid]

        return verdicts

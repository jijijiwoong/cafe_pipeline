"""tracklet 등장/소멸 이벤트 생성 (debounce).

설계 원칙:
  - lost_patience_frames >= track_buffer: BoT-SORT가 버퍼 내에서 같은 id로
    refind하는 것과 LOST 이벤트가 충돌하지 않도록 보장한다.
  - lost는 id당 단 한 번만 방출한다.
"""
from __future__ import annotations


class LifecycleManager:
    def __init__(self, lost_patience_frames: int) -> None:
        self.lost_patience_frames = lost_patience_frames
        self._seen_ids:      set[int]       = set()
        self._lost_cands:    dict[int, int] = {}   # id → 연속 부재 프레임 수
        self._emitted_lost:  set[int]       = set() # 중복 방출 방지

    def update(self, active_ids: set[int]) -> tuple[list[int], list[int]]:
        """
        active_ids: 이번 프레임의 활성 track id 집합
        반환: (new_ids, lost_ids)
        """
        new_ids:  list[int] = []
        lost_ids: list[int] = []

        # 신규 등장 & BoT-SORT refind 후보 정리
        for tid in active_ids:
            if tid not in self._seen_ids:
                self._seen_ids.add(tid)
                new_ids.append(tid)
            if tid in self._lost_cands:
                del self._lost_cands[tid]   # 되살아남 → 후보 취소

        # seen이지만 active하지 않은 id의 부재 카운트 갱신
        for tid in self._seen_ids:
            if tid not in active_ids and tid not in self._emitted_lost:
                self._lost_cands[tid] = self._lost_cands.get(tid, 0) + 1

        # patience 초과 → LOST 방출 (id당 1회)
        to_emit = [
            tid for tid, cnt in self._lost_cands.items()
            if cnt >= self.lost_patience_frames
        ]
        for tid in to_emit:
            lost_ids.append(tid)
            self._emitted_lost.add(tid)
            del self._lost_cands[tid]

        return new_ids, lost_ids

    @property
    def all_seen(self) -> frozenset[int]:
        return frozenset(self._seen_ids)

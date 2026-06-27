"""감지 → 추적 → Lifecycle 오케스트레이션."""
from __future__ import annotations
from typing import Iterator
import cv2
import numpy as np
from pathlib import Path

from .config import Config
from .detector import Detector
from .tracker import Tracker
from .lifecycle import LifecycleManager
from .identity import IdentityLayer
from .schema import FrameResult


class Pipeline:
    def __init__(self, cfg: Config) -> None:
        self.cfg       = cfg
        self.detector  = Detector(cfg)
        self.tracker   = Tracker(cfg, classes=self.detector.classes)
        self.lifecycle = LifecycleManager(cfg.lost_patience_frames)
        self.identity  = IdentityLayer(cfg.rois)

    def run(
        self,
        video_path:  str | Path,
        start_frame: int       = 0,
        max_frames:  int | None = None,
        stride:      int       = 1,
    ) -> Iterator[tuple[FrameResult, np.ndarray]]:
        """
        yield (FrameResult, BGR frame)

        stride > 1: 빠른 검증 전용 — 추적 모션 모델 정확도 저하 감수.
        max_frames: 처리할 최대 프레임 수 (스트라이드 적용 후 기준).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"영상을 열 수 없음: {video_path}")

        fps       = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        processed = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx < start_frame:
                    frame_idx += 1
                    continue

                if max_frames is not None and processed >= max_frames:
                    break

                if (frame_idx - start_frame) % stride == 0:
                    persons, luggage = self.detector.detect(frame)
                    dets             = Detector.all_to_dets(persons, luggage)
                    tracks           = self.tracker.update(dets, frame)

                    # lifecycle: 사람 tracklet만
                    active_ids        = {t.track_id for t in tracks if t.cls_id == 0}
                    new_ids, lost_ids = self.lifecycle.update(active_ids)

                    # Identity Layer: 매 프레임 갱신
                    self.identity.update_frame(tracks)

                    # 새 tracklet → persistent_id 발급
                    for tid in new_ids:
                        t = next((t for t in tracks if t.track_id == tid), None)
                        self.identity.on_new_tracklet(tid, t.embedding if t else None)

                    # 소멸 tracklet → AWAY/LEFT 판정 (Gallery 연동 훅)
                    item_tracks = [t for t in tracks if t.cls_id != 0]
                    for tid in lost_ids:
                        self.identity.on_lost_tracklet(tid, item_tracks)

                    # 사람 track에 persistent_id 부착
                    for t in tracks:
                        if t.cls_id == 0:
                            t.persistent_id = self.identity.get_pid(t.track_id)

                    yield FrameResult(
                        frame_idx     =frame_idx,
                        timestamp     =frame_idx / fps,
                        tracks        =tracks,
                        luggage       =luggage,
                        new_track_ids =new_ids,
                        lost_track_ids=lost_ids,
                    ), frame
                    processed += 1

                frame_idx += 1
        finally:
            cap.release()

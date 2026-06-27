"""YOLO-World 감지 래퍼.

YOLOv8-World는 텍스트 어휘(set_classes)로 임의 객체를 감지한다.
"person"을 항상 cls_id=0 으로 고정하고, 나머지는 item_classes 순서대로 1, 2, ...
"""
from __future__ import annotations
import numpy as np
from .schema import Detection
from .config import Config


class Detector:
    def __init__(self, cfg: Config) -> None:
        from ultralytics import YOLOWorld
        self.cfg = cfg

        self.model = YOLOWorld(cfg.weights)

        # person=0, item_classes=1,2,... 순서로 고정
        self._classes: list[str] = [cfg.person_class] + list(cfg.item_classes)
        self.model.set_classes(self._classes)

    @property
    def classes(self) -> list[str]:
        return self._classes

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """
        반환:
          persons  — 추적기에 넘길 사람 감지 목록
          luggage  — 좌석 ROI 점유 판정용 물건 목록
        """
        results = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=min(self.cfg.person_conf, self.cfg.item_conf),
            agnostic_nms=False,   # 클래스별 NMS: 사람 bbox가 컵 등을 억제하지 않도록
            device=self.cfg.device,
            half=self.cfg.half,
            verbose=False,
        )
        persons: list[Detection] = []
        luggage: list[Detection] = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                xyxy   = tuple(float(v) for v in box.xyxy[0])
                name   = (self._classes[cls_id]
                          if cls_id < len(self._classes) else str(cls_id))
                det = Detection(xyxy=xyxy, conf=conf, cls_id=cls_id, cls_name=name)

                if cls_id == 0 and conf >= self.cfg.person_conf:
                    persons.append(det)
                elif cls_id != 0 and conf >= self.cfg.item_conf:
                    luggage.append(det)

        return persons, luggage

    @staticmethod
    def persons_to_dets(persons: list[Detection]) -> np.ndarray:
        """추적기 입력 형식 (N,6): [x1,y1,x2,y2,conf,cls=0]."""
        if not persons:
            return np.empty((0, 6), dtype=np.float32)
        rows = [[*p.xyxy, p.conf, 0.0] for p in persons]
        return np.array(rows, dtype=np.float32)

    @staticmethod
    def all_to_dets(persons: list[Detection], luggage: list[Detection]) -> np.ndarray:
        """사람 + 아이템 전체를 추적기 입력 형식 (N,6)으로 변환."""
        all_dets = list(persons) + list(luggage)
        if not all_dets:
            return np.empty((0, 6), dtype=np.float32)
        rows = [[*d.xyxy, d.conf, float(d.cls_id)] for d in all_dets]
        return np.array(rows, dtype=np.float32)

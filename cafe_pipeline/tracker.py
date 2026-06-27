"""BoT-SORT + OSNet 추적 래퍼.

boxmot 19.x API 기준:
  - create_tracker / get_tracker_config: boxmot.trackers.tracker_zoo
  - update(dets, frame) -> ndarray (N,8): x1,y1,x2,y2,id,conf,cls,det_ind
  - active_tracks: 각 STrack에 .smooth_feat / .curr_feat (OSNet 임베딩)
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from .schema import Track
from .config import Config


class Tracker:
    def __init__(self, cfg: Config, classes: list[str] | None = None) -> None:
        self.cfg      = cfg
        self._classes = classes or ["person"]
        self._tracker = self._build(cfg)

    @staticmethod
    def _build(cfg: Config):
        try:
            from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config
        except ImportError as exc:
            raise ImportError(
                "boxmot를 설치하세요: pip install boxmot>=19.0.0\n"
                f"원본 오류: {exc}"
            ) from exc

        evolve_dict = cfg.botsort_evolve_dict()
        # with_reid는 BotSort 생성자 파라미터 — evolve_dict에 포함해 전달
        evolve_dict["with_reid"] = cfg.with_reid

        # with_reid=False 시 reid_weights=None → create_tracker가 ReID 로딩을 건너뜀
        # (ReID 로딩 시 gdrive rate-limit 오류 방지)
        reid_path = Path(cfg.reid_weights) if cfg.with_reid else None

        tracker = create_tracker(
            tracker_type     ="botsort",
            tracker_config   =get_tracker_config("botsort"),
            reid_weights     =reid_path,
            device           =cfg.device,
            half             =cfg.half,
            per_class        =False,
            evolve_param_dict=evolve_dict,
        )
        return tracker

    def update(self, dets: np.ndarray, frame: np.ndarray) -> list[Track]:
        """
        dets: (N,6) [x1,y1,x2,y2,conf,cls]; 감지 없으면 np.empty((0,6))
        반환: Track 목록 (임베딩 포함)
        """
        results = self._tracker.update(dets, frame)

        # active_tracks에서 id → embedding 맵 구성
        feat_map: dict[int, np.ndarray] = {}
        if hasattr(self._tracker, "active_tracks"):
            for st in self._tracker.active_tracks:
                smooth = getattr(st, "smooth_feat", None)
                curr   = getattr(st, "curr_feat",   None)
                feat   = smooth if smooth is not None else curr
                if feat is not None:
                    feat_map[int(st.track_id)] = np.asarray(feat, dtype=np.float32)

        if results is None or len(results) == 0:
            return []

        tracks: list[Track] = []
        for row in results:
            # 컬럼: x1,y1,x2,y2,id,conf,cls,det_ind
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid    = int(row[4])
            conf   = float(row[5])
            cls_id = int(row[6]) if len(row) > 6 else 0
            cls_name = (self._classes[cls_id]
                        if cls_id < len(self._classes) else str(cls_id))
            tracks.append(Track(
                track_id =tid,
                xyxy     =(x1, y1, x2, y2),
                conf     =conf,
                cls_id   =cls_id,
                cls_name =cls_name,
                embedding=feat_map.get(tid),
            ))
        return tracks

    @staticmethod
    def inspect_boxmot() -> None:
        """boxmot API 불일치 시 소스 경로 출력 (디버그용)."""
        import boxmot, os
        pkg = os.path.dirname(boxmot.__file__)
        print(f"boxmot 경로: {pkg}")
        zoo = os.path.join(pkg, "trackers", "tracker_zoo.py")
        if os.path.exists(zoo):
            with open(zoo) as f:
                print(f.read(3000))

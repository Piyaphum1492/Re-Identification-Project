"""Appearance based identity matching for tracks within one video session."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IdentityRecord:
    embeddings: list[Any] = field(default_factory=list)
    last_seen_frame: int = -1


class AppearanceReIdentifier:
    """Assigns persistent in-session person IDs using a pretrained OSNet encoder.

    The gallery is held in memory for the duration of one processed video. It is
    intentionally not a face or biometric identity system and is not persisted.
    """

    def __init__(
        self,
        *,
        device: str = "cpu",
        model_name: str = "osnet_x1_0_msmt17_combineall",
        similarity_threshold: float = 0.78,
        ambiguity_margin: float = 0.04,
        inactive_frames: int = 60,
        min_box_height: int = 80,
        min_box_width: int = 40,
        min_detection_confidence: float = 0.50,
        sample_interval_frames: int = 30,
        max_embeddings_per_person: int = 6,
        min_gallery_samples_for_match: int = 2,
        aggregate_tracklets: bool = False,
    ) -> None:
        if not 0.0 < similarity_threshold < 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if ambiguity_margin < 0 or inactive_frames < 0:
            raise ValueError("ambiguity_margin and inactive_frames must be non-negative")

        try:
            import numpy as np
            import supervision as sv
            from reid import ReIDModel
        except ImportError as exc:
            raise RuntimeError(
                "Re-ID dependencies are missing. Install them with "
                "'.venv\\Scripts\\python.exe -m pip install -r backend\\requirements.txt'."
            ) from exc

        self._np = np
        self._sv = sv
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.ambiguity_margin = ambiguity_margin
        self.inactive_frames = inactive_frames
        self.min_box_height = min_box_height
        self.min_box_width = min_box_width
        self.min_detection_confidence = min_detection_confidence
        self.sample_interval_frames = sample_interval_frames
        self.max_embeddings_per_person = max_embeddings_per_person
        self.min_gallery_samples_for_match = min_gallery_samples_for_match
        self.aggregate_tracklets = aggregate_tracklets
        self.model = ReIDModel.from_pretrained(model_name, device=device)

        self.next_person_id = 1
        self.local_to_person: dict[int, int] = {}
        self.records: dict[int, IdentityRecord] = {}
        self.last_sample_frame: dict[int, int] = {}
        self.pending_track_embeddings: dict[int, list[Any]] = {}
        self.reidentification_events: list[dict[str, int | float | str]] = []

    def _embed(self, frame: Any, box: tuple[int, int, int, int], confidence: float) -> Any | None:
        x1, y1, x2, y2 = box
        height, width = frame.shape[:2]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if (
            confidence < self.min_detection_confidence
            or x2 - x1 < self.min_box_width
            or y2 - y1 < self.min_box_height
        ):
            return None

        detections = self._sv.Detections(
            xyxy=self._np.asarray([[x1, y1, x2, y2]], dtype=self._np.float32)
        )
        embeddings = self.model.extract_embeddings(detections, frame)
        vector = self._np.asarray(embeddings, dtype=self._np.float32).reshape(-1)
        norm = float(self._np.linalg.norm(vector))
        if not self._np.isfinite(vector).all() or norm == 0.0:
            return None
        return vector / norm

    def _add_embedding(self, person_id: int, embedding: Any) -> None:
        record = self.records[person_id]
        if len(record.embeddings) < self.max_embeddings_per_person:
            record.embeddings.append(embedding)
            return
        # Keep a spread of examples instead of allowing a long, easy segment to
        # dominate the gallery. The latest sample replaces the oldest one.
        record.embeddings.pop(0)
        record.embeddings.append(embedding)

    def _match_dormant_person(
        self, embedding: Any, frame_index: int
    ) -> tuple[int | None, float | None, bool]:
        scores: list[tuple[int, float]] = []
        for person_id, record in self.records.items():
            if frame_index - record.last_seen_frame < self.inactive_frames:
                continue
            if len(record.embeddings) < self.min_gallery_samples_for_match:
                continue
            # Compare against each stored appearance and average the best few,
            # which is less sensitive to one unusual viewpoint than a single crop.
            similarities = sorted(
                (float(self._np.dot(embedding, sample)) for sample in record.embeddings),
                reverse=True,
            )
            top = similarities[: min(3, len(similarities))]
            scores.append((person_id, sum(top) / len(top)))

        if not scores:
            return None, None, False
        scores.sort(key=lambda item: item[1], reverse=True)
        best_id, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else -1.0
        if best_score < self.similarity_threshold:
            return best_id, best_score, False
        if len(scores) > 1 and best_score - second_score < self.ambiguity_margin:
            return best_id, best_score, False
        return best_id, best_score, True

    def resolve(
        self,
        *,
        local_track_id: int,
        frame: Any,
        box: tuple[int, int, int, int],
        confidence: float,
        frame_index: int,
    ) -> tuple[int, float | None, str, int | None]:
        """Return (person_id, similarity, event, candidate_id) for one detector track."""
        person_id = self.local_to_person.get(local_track_id)
        if person_id is not None:
            record = self.records[person_id]
            record.last_seen_frame = frame_index
            last_sample = self.last_sample_frame.get(local_track_id, -1)
            if frame_index - last_sample >= self.sample_interval_frames:
                embedding = self._embed(frame, box, confidence)
                if embedding is not None:
                    self._add_embedding(person_id, embedding)
                    self.last_sample_frame[local_track_id] = frame_index
                    if self.aggregate_tracklets and local_track_id in self.pending_track_embeddings:
                        pending = self.pending_track_embeddings[local_track_id]
                        pending.append(embedding)
                        if len(pending) > self.max_embeddings_per_person:
                            pending.pop(0)
                        if len(pending) >= 2:
                            query = self._np.mean(pending, axis=0)
                            norm = float(self._np.linalg.norm(query))
                            if norm > 0:
                                query = query / norm
                                candidate_id, similarity, accepted = self._match_dormant_person(query, frame_index)
                                if accepted and candidate_id is not None and candidate_id != person_id:
                                    target = self.records[candidate_id]
                                    for sample in pending:
                                        self._add_embedding(candidate_id, sample)
                                    target.last_seen_frame = frame_index
                                    self.local_to_person[local_track_id] = candidate_id
                                    del self.pending_track_embeddings[local_track_id]
                                    if not any(pid == person_id for pid in self.local_to_person.values()):
                                        self.records.pop(person_id, None)
                                    self.reidentification_events.append({
                                        "frame": frame_index,
                                        "local_track_id": local_track_id,
                                        "person_id": candidate_id,
                                        "similarity": round(float(similarity), 5),
                                        "matching_mode": "multi_frame_tracklet",
                                    })
                                    return candidate_id, similarity, "reidentified", candidate_id
            return person_id, None, "tracked", None

        embedding = self._embed(frame, box, confidence)
        candidate_id, similarity, accepted = (None, None, False)
        if embedding is not None:
            candidate_id, similarity, accepted = self._match_dormant_person(embedding, frame_index)

        if not accepted or candidate_id is None:
            person_id = self.next_person_id
            self.next_person_id += 1
            self.records[person_id] = IdentityRecord()
            event = "new_identity"
        else:
            person_id = candidate_id
            event = "reidentified"
            self.reidentification_events.append(
                {
                    "frame": frame_index,
                    "local_track_id": local_track_id,
                    "person_id": person_id,
                    "similarity": round(float(similarity), 5),
                }
            )

        self.local_to_person[local_track_id] = person_id
        record = self.records[person_id]
        record.last_seen_frame = frame_index
        if embedding is not None:
            self._add_embedding(person_id, embedding)
            self.last_sample_frame[local_track_id] = frame_index
        if self.aggregate_tracklets and event == "new_identity":
            self.pending_track_embeddings[local_track_id] = [embedding] if embedding is not None else []
        return person_id, similarity, event, candidate_id

    @property
    def identity_count(self) -> int:
        return len(self.records)


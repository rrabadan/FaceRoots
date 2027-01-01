"""Ephemeral in-memory orchestrator comparing subjects against reference relatives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from face_roots.config import MAX_PHOTOS_PER_PERSON, MIN_FACE_PX
from face_roots.models.align import align_face_112
from face_roots.scoring.calibration import load_calibration_profile
from face_roots.scoring.metrics import aggregate_embeddings, l2_normalize, score_relatives
from face_roots.types import (
    CalibrationProfile,
    ComparisonResult,
    FaceDetector,
    FaceEmbedder,
    PersonEmbedding,
    PersonInput,
    QualityWarning,
)


class FamilySimilarityPipeline:
    """Detect, align, embed, aggregate, and score family photos strictly in RAM."""

    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        calibration: CalibrationProfile | None = None,
        min_face_px: float = MIN_FACE_PX,
        max_photos_per_person: int = MAX_PHOTOS_PER_PERSON,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.calibration = (
            calibration
            if calibration is not None
            else load_calibration_profile(embedder.model_id)
        )
        if self.calibration.model_id != self.embedder.model_id:
            raise ValueError(
                f"Calibration profile model_id mismatch: embedder is '{self.embedder.model_id}', "
                f"got calibration for '{self.calibration.model_id}'"
            )
        self.min_face_px = min_face_px
        self.max_photos_per_person = max_photos_per_person

    def embed_person(self, person: PersonInput) -> PersonEmbedding:
        """Compute an aggregated L2-normalized embedding for a person from 1..N RGB photos."""
        total_input = len(person.images_rgb)
        if total_input == 0:
            raise ValueError(f"At least one photo is required for {person.label}")

        warnings: list[str] = []
        images = person.images_rgb
        if total_input > self.max_photos_per_person:
            warnings.append(
                f"{person.label}: using first {self.max_photos_per_person} of {total_input} photos"
            )
            images = images[: self.max_photos_per_person]

        usable_embeddings: list[np.ndarray] = []
        aligned_crops: list[np.ndarray] = []

        for idx, image_rgb in enumerate(images, start=1):
            faces = self.detector.detect(image_rgb)
            if not faces:
                warnings.append(f"{person.label} photo #{idx}: {QualityWarning.NO_FACE}")
                continue

            if len(faces) > 1:
                warnings.append(
                    f"{person.label} photo #{idx}: {QualityWarning.MULTIPLE_FACES} "
                    f"({len(faces)} detected, using largest)"
                )

            selected = max(faces, key=lambda f: f.area)
            if selected.face_size_px < self.min_face_px:
                warnings.append(
                    f"{person.label} photo #{idx}: {QualityWarning.SMALL_FACE} "
                    f"({selected.face_size_px:.0f}px < {self.min_face_px:.0f}px)"
                )

            try:
                crop = align_face_112(image_rgb, selected.landmarks_5)
                embedding = l2_normalize(self.embedder.embed(crop))
            except ValueError as exc:
                warnings.append(
                    f"{person.label} photo #{idx}: alignment/embedding failed ({exc})"
                )
                continue

            aligned_crops.append(crop)
            usable_embeddings.append(embedding)

        if not usable_embeddings:
            raise ValueError(f"No detectable faces found for {person.label}")

        aggregated = aggregate_embeddings(usable_embeddings)
        return PersonEmbedding(
            person_id=person.person_id,
            label=person.label,
            embedding=aggregated,
            num_photos_used=len(usable_embeddings),
            num_photos_input=total_input,
            warnings=tuple(warnings),
            aligned_crops=tuple(aligned_crops),
            photo_embeddings=tuple(usable_embeddings),
        )

    def _embed_people_resilient(
        self,
        people: Sequence[PersonInput],
    ) -> tuple[list[PersonEmbedding], list[str]]:
        """Embed a group of people, skipping individuals with zero usable photos."""
        embedded: list[PersonEmbedding] = []
        skipped_warnings: list[str] = []
        errors: list[str] = []

        for person in people:
            try:
                embedded.append(self.embed_person(person))
            except ValueError as exc:
                skipped_warnings.append(f"{person.label}: skipped ({exc})")
                errors.append(str(exc))

        if not embedded:
            raise ValueError("; ".join(errors))

        return embedded, skipped_warnings

    def compare(
        self,
        subject: PersonInput,
        relatives: Sequence[PersonInput],
    ) -> ComparisonResult:
        """Compare one subject against one or more relatives."""
        if not relatives:
            raise ValueError("At least one relative is required for comparison")

        subject_emb = self.embed_person(subject)
        relative_embs, rel_skipped = self._embed_people_resilient(relatives)
        result = score_relatives(subject_emb, relative_embs, self.calibration)
        if rel_skipped:
            result = replace(result, warnings=(*result.warnings, *rel_skipped))
        return result

    def compare_many(
        self,
        subjects: Sequence[PersonInput],
        relatives: Sequence[PersonInput],
    ) -> list[ComparisonResult]:
        """Embed relatives once and compare multiple subjects against them."""
        if not subjects:
            raise ValueError("At least one subject is required for comparison")
        if not relatives:
            raise ValueError("At least one relative is required for comparison")

        relative_embs, rel_skipped = self._embed_people_resilient(relatives)
        subject_embs, subject_skipped = self._embed_people_resilient(subjects)

        results = [
            score_relatives(subject_emb, relative_embs, self.calibration)
            for subject_emb in subject_embs
        ]
        if rel_skipped:
            results = [
                replace(res, warnings=(*res.warnings, *rel_skipped)) for res in results
            ]
        if subject_skipped:
            results[0] = replace(results[0], warnings=(*results[0].warnings, *subject_skipped))
        return results

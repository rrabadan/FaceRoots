"""Ephemeral in-memory orchestrator comparing children against reference relatives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from familiar_faces.config import MAX_PHOTOS_PER_PERSON, MIN_FACE_PX
from familiar_faces.models.align import align_face_112
from familiar_faces.scoring.calibration import default_calibration_profile
from familiar_faces.scoring.metrics import aggregate_embeddings, score_relatives
from familiar_faces.types import (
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
            else default_calibration_profile(embedder.model_id)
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

            crop = align_face_112(image_rgb, selected.landmarks_5)
            embedding = self.embedder.embed(crop)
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
        )

    def compare(
        self,
        child: PersonInput,
        relatives: Sequence[PersonInput],
    ) -> ComparisonResult:
        """Compare one child against one or more relatives."""
        if not relatives:
            raise ValueError("At least one relative is required for comparison")

        child_emb = self.embed_person(child)
        relative_embs = [self.embed_person(rel) for rel in relatives]
        return score_relatives(child_emb, relative_embs, self.calibration)

    def compare_many(
        self,
        children: Sequence[PersonInput],
        relatives: Sequence[PersonInput],
    ) -> list[ComparisonResult]:
        """Embed relatives once and compare multiple children against them."""
        if not children:
            raise ValueError("At least one child is required for comparison")
        if not relatives:
            raise ValueError("At least one relative is required for comparison")

        relative_embs = [self.embed_person(rel) for rel in relatives]
        results: list[ComparisonResult] = []
        for child in children:
            child_emb = self.embed_person(child)
            results.append(score_relatives(child_emb, relative_embs, self.calibration))
        return results

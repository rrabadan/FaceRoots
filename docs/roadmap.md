# FamiliarFaces — Deferred Blueprint Roadmap (Next-Step Jobs)

This document preserves the full architectural scope from the initial `/grill-me` design blueprint that was intentionally trimmed to keep the first PoC lean and fast. Execute these jobs incrementally once the PoC is validated on real family photos.

---

## JOB-01: Public Kinship Benchmark Suite (`KinFaceW-I/II` + `TSKinFace` / `FIW` Triads)

- **Why deferred from PoC**: Academic registration gates and multiple custom dataset parsers delay first visual feedback on real family photos.
- **Scope**:
  - Add download helpers + local drop-in directory adapters for datasets requiring registration.
  - Benchmark **KinFaceW-I & KinFaceW-II** pairwise kinship ROC-AUC & EER overall and split by **F-S, F-D, M-S, M-D** to quantify same-sex bias.
  - Benchmark **TSKinFace / FIW** full **Mom + Dad + Child** triads for parent-vs-stranger retrieval accuracy, relative-split stability, and balanced/low-match band thresholds.
  - Emit structured JSON/Markdown benchmark & calibration comparison reports across `auraface_v1`, `buffalo_l`, and any future backbones.
- **Trigger**: Immediately after the Lean PoC works cleanly on local family photos.

---

## JOB-02: Gender & Age Subspace Debiasing (UTKFace Orthogonal Projection)

- **Why deferred from PoC**: Requires embedding ~20k labeled UTKFace images, tuning projection rank/strength so genuine kinship signal is not removed, and maintaining dual calibration profiles per model.
- **Scope**:
  - Standard ArcFace embeddings encode gender and age, which can skew sons toward Dad and daughters toward Mom.
  - Fit linear gender and age directions on labeled reference embeddings (UTKFace).
  - Orthogonally project them out of each embedding, L2 re-normalize, and recalibrate on LFW.
  - Expose an experimental **Raw vs. Debiased** toggle in the CLI evaluator and Gradio UI so both metrics can be compared head-to-head.
- **Trigger**: If JOB-01 or user testing confirms noticeable same-sex skew (`F-S`/`M-D` >> `F-D`/`M-S`).

---

## JOB-03: AdaFace IR-50 Quality-Adaptive Backbone

- **Why deferred from PoC**: Pulls in PyTorch (~2+ GB) and separate checkpoint-to-ONNX export plumbing.
- **Scope**:
  - Integrate **AdaFace IR-50** as a third backbone in `MODEL_SPECS` alongside `auraface_v1` and `buffalo_l`.
  - Export weights to ONNX ahead of time so runtime inference remains PyTorch-free.
  - Benchmark specifically on low-resolution, noisy, and scanned childhood photos.
- **Trigger**: If `auraface_v1` / `buffalo_l` degrade noticeably on blurry, scanned, or childhood parent photos.

---

## JOB-04: Two-Stage Facial-Region Breakdown (MediaPipe 478 Landmarks)

- **Why deferred from PoC**: Adds MediaPipe as a second CV framework, semantic landmark masks, ~5× occluded forward passes per face, and per-region calibration baselines.
- **Scope**:
  - Avoid feeding raw degraded crops directly into ArcFace.
  - Use **MediaPipe 478-point Face Landmarker** to build semantic region masks: **eyes/brows**, **nose**, **mouth**, and **jawline/face shape**.
  - Map region masks onto backbone spatial/occlusion sensitivity to produce interpretable per-region attributions (e.g., eyes leaning toward Mom, smile leaning toward Dad).
  - Gate behind an optional UI toggle due to higher compute latency.
- **Trigger**: Once holistic calibrated scoring is validated and explainability features are desired.

---

## JOB-05: Advanced Multi-Photo Aggregation & Rich Quality Gating

- **Why deferred from PoC**: Quality-weighted centroids, soft-max best-pair matching, blur/pose estimators, and infant-age detectors add heuristics and tuning knobs not needed to validate core embeddings.
- **Scope**:
  - Upgrade from simple unweighted L2 mean to **quality-weighted mean embedding** per person.
  - Add a toggleable **soft-max / best-pair matching** mode across photo pairs (useful when parents upload both adult and childhood photos of themselves).
  - Add soft quality warnings for **blur** (Laplacian variance), **extreme head pose** (yaw/pitch), and **infant/toddler age** without hard-blocking unless zero faces are detected.
- **Trigger**: When users actively mix adult + childhood photos or submit noisy mobile snapshots.

---

## JOB-06: Production Service & Consumer Web App (FastAPI + Containerization)

- **Why deferred from PoC**: Gradio offers a faster feedback loop while iterating on CV accuracy and calibration.
- **Scope**:
  - Wrap `familiar_faces.pipeline.FamilySimilarityPipeline` in a **FastAPI** REST API with strict ephemeral in-memory request handling and HTTPS termination guidance.
  - Package with a **Podman/Docker** container image.
  - Build a dedicated lightweight consumer web frontend (or API-first mobile integration) on top of the validated pipeline and calibration profiles.
- **Trigger**: Once model selection, calibration, and UX are proven in the Gradio prototype.

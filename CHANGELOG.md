# Changelog

## 0.3.0 — Direct Pin Editing (2026-12-13)

- Added Direct dragging with a live radius control, fixed cameras and smooth local deformation for regular and silhouette pins.
- Preserved local edits across multi-view fitting and saved sessions. Added protection for earlier regular handles and a command to clear local edits.
- Kept the original optimization workflow under Fit. Existing 0.2.0 sessions use the same head topology.
- Added projection, falloff, neighboring handle, contour and Blender integration checks.

## 0.2.0 — Anatomical Reconstruction

- Replaced the procedural head with a CC0 HM08 head and neck, 103 MPFB-derived modes and reproducible asset compilation.
- Added explicit lid, lip, nostril and facial landmark mappings, profile silhouette pins, a pose prior and a lip separation penalty.
- Added independent eye guides and a reflected detector retry for difficult profiles.
- Preserved CPU fitting, the standalone JSON CLI, viewport editing, .blend persistence and mesh-only export. Start a new session for the new topology.
- Added anatomical, contour and Blender round-trip checks. Profile accuracy, rim contact and likeness require visual review.

## 0.1.0 — 2026-12-12

- Added an independent procedural neutral mesh, 21 deformation modes and a CPU multi-view perspective solver.
- Added a JSON CLI, robust weighting, camera locks, visibility checks and per-view error measurements.
- Added a Blender 5.3 extension with reference cameras, projected pins, drag previews, local background refinement and .blend persistence.
- Added optional MediaPipe detection, geometry checks, OBJ and FBX export.
- Added Windows and Linux CI, a Blender integration test and allowlisted ZIP packaging.

Known limitations include simplified facial anatomy, fixed focal length during optimization, approximate anatomical correspondences and unverified production likeness.

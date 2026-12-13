# Architecture

The solver uses NumPy and has no Blender imports. A neutral mesh in metres and a fixed set of smooth displacement fields define the shape space. Shared coefficients preserve vertex correspondence. Cameras use perspective projection and per-image extrinsics. Fixed base dimensions and a fixed focal length anchor scale.

The objective combines robust pixel residuals, confidence weights, a shape prior and a separate penalty for asymmetry. The solver alternates pose and shape steps before joint refinement. Synthetic tests measure both pixel and geometry error.

Blender owns images, camera objects, interaction, persistence and export. Only numeric snapshots cross the fitting boundary. The CLI uses the same projection, shape and fitting functions. Local photographs, camera data and meshes are private inputs.

## Standalone session

The CLI reads a JSON object with the following fields. Relative paths resolve from the session file. Use full-resolution pixels with origin at the top left. The CLI uses the image dimensions and supplied observations, with no automatic image inference.

```json
{
  "locked": false,
  "stiffness": 1.0,
  "symmetry": 1.0,
  "views": [{
    "image": "front.png",
    "focal": 1650.0,
    "pose": [0, 0, 0, 0, 0, 0.55],
    "weight": 1.0,
    "enabled": true,
    "pins": [{"id": 1, "vertex": 2688, "xy": [510, 604], "weight": 1, "enabled": true}]
  }]
}
```

This fragment illustrates one pin. Add distinct observed vertices for pose fitting. The optional top-level mesh field selects an OBJ instead of the HM08 base. Vertex indices start at zero. Focal length is in pixels with square pixels, zero distortion and a centred principal point. Pose stores yaw, elevation, roll in radians and camera-space translation X, Y, depth in metres. Output adds 103 shape coefficients, camera-to-world matrices, image sizes, per-pin pixel errors, use flags and per-view RMS. Retain the original base for subsequent fits.

## Optimization

The neutral head comes from CC0 MPFB HM08. A flood from the crown stops at the 42-edge neck ring. The compiler aligns adult macros at eye level, normalizes crown-to-chin height and uses a 65/35 blend of the two aligned templates as the reference. Opposing source morphs form signed half-difference fields, scaled by a bounded gain. The 103 fields comprise one build contrast, 95 regional modes and seven asymmetric modes. This is a linearized subset of MPFB. For a registered custom OBJ the solver transfers the fields from four nearby reference vertices. It cannot infer arbitrary anatomy from an unaligned mesh.

The optimizer has no global scale mode. It regularizes major changes to jaw and skull shape and relative displacement at opposing lip rim samples. Minimize confidence-weighted soft L1 on radial pixel error with a four-pixel transition and quadratic coefficient priors. Bound each mode to ±1.6. Pose refinement uses numerical derivatives and shape updates use analytic perspective derivatives. A damped least-squares step is accepted only when the objective decreases.

Visibility is sampled at the beginning of each fit by testing projected vertices against perspective-correct triangle depth. Review occluding contours after large pose changes. The optional detector supplies sparse vertex matches and a soft yaw prior. Its subject-independent anatomical mapping is approximate. Manual pins retain their vertex IDs across fits.

In Fit mode Blender previews two fixed-camera iterations during a drag. A local Python worker handles refinement and optional landmark inference. Numeric snapshots use a temporary directory, NumPy archives without pickle and JSON. The UI applies results on the main thread. The .blend holds RNA properties, meshes, cameras and image links. Keep external files accessible for repeated detection.

## Direct editing in Blender

Direct mode back-projects a pixel displacement into the camera plane at the selected vertex depth. Distance in 3D controls a compact cubic falloff (1 - t)^2 (1 + 2t), where t is distance divided by the effective radius, clamped to [0, 1]. The radius is at least twice the displacement to bound the gradient. A regular handle moves up to 35 mm. Earlier regular handles limit influence near their vertices with complementary falloffs. A moving contour uses interpolated support and up to three resampling passes.

Each edited pin stores its target, radius and edit order. Drag previews start from an immutable snapshot, excluding the previous contribution of the current handle. The global worker adds the local displacement field as a fixed offset while optimizing the original basis. Blender replays enabled handles on the resulting parametric surface in chronological order. A camera-only fit leaves the mesh unchanged. Refreshing errors rebuilds active handles with the current cameras. Direct displacement does not use the coefficient stiffness or symmetry priors. Conflicting views of the same vertex require manual review.

## Moving silhouette constraints

For a fixed pin, set vertex to the zero-based output mesh index. A silhouette pin instead carries xy and side. Use -1 for left, 1 for right, -2 for crown and 2 for chin. The vertex field is ignored for silhouette samples. The worker gathers front-facing boundary edges, intersects the scan line, selects an extremum and interpolates the two 3D endpoints with perspective correction. The chin search is restricted to the lower front face to exclude the open neck. Each of five outer iterations refreshes correspondences. The inner solve penalizes normal displacement and leaves tangential motion free. Diagnostics report pixel distances, so they differ from the robust objective. Pose fitting still requires four distinct regular anchors. The expression stays neutral.

The detector uses HM08 source IDs remapped to cropped indices, with left/right correspondence from the source mirror table. Face oval predictions are excluded from fixed landmarks because the apparent contour changes with pose. A failed detection triggers a second inference with reversed pixel order and restoration of the input coordinate system. Blender stores the coefficient vector as JSON in a scene property to avoid the RNA vector length limit.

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

This fragment illustrates one pin. Add distinct observed vertices for pose fitting. The optional top-level mesh field selects an OBJ instead of the procedural base. Vertex indices start at zero. Focal length is in pixels with square pixels, zero distortion and a centred principal point. Pose stores yaw, elevation, roll in radians and camera-space translation X, Y, depth in metres. Output adds 21 shape coefficients, camera-to-world matrices, image sizes, per-pin pixel errors, use flags and per-view RMS. Retain the original base for subsequent fits.

## Optimization

The 21 smooth displacement fields include five asymmetry modes. The generator fixes skull height and has no global scale mode. Minimize confidence-weighted soft L1 on radial pixel error with a four-pixel transition and quadratic coefficient priors. Bound each mode to ±1.6. Pose refinement uses numerical derivatives and shape updates use analytic perspective derivatives. A damped least-squares step is accepted only when the objective decreases.

Visibility is sampled at the beginning of each fit by testing projected vertices against perspective-correct triangle depth. Review occluding contours after large pose changes. The optional detector supplies sparse vertex matches and a soft yaw prior. Its subject-independent anatomical mapping is approximate. Manual pins retain their vertex IDs across fits.

Blender previews two fixed-camera iterations during a drag. A local Python worker handles refinement and optional landmark inference. Numeric snapshots use a temporary directory, NumPy archives without pickle and JSON. The UI applies results on the main thread. The .blend holds RNA properties, meshes, cameras and image links. Keep external files accessible for repeated detection.

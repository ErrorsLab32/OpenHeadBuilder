# Architecture

The solver uses NumPy and has no Blender imports. A neutral mesh in metres and a fixed set of smooth displacement fields define the shape space. Shared coefficients preserve vertex correspondence. Cameras use perspective projection and per-image extrinsics. Fixed base dimensions and a fixed focal length anchor scale.

The objective combines robust pixel residuals, confidence weights, a shape prior and a separate penalty for asymmetry. The solver alternates pose and shape steps before joint refinement. Synthetic tests measure both pixel and geometry error.

Blender owns images, camera objects, interaction, persistence and export. Only numeric snapshots cross the fitting boundary. The CLI uses the same projection, shape and fitting functions. Local photographs, camera data and meshes are private inputs.

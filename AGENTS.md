# Development instructions

- Keep the implementation independent. Do not inspect or reuse proprietary source, binaries, assets or models.
- Keep numerical modules independent of Blender. Use CPU tests with synthetic data and fixed seeds.
- Use English comments and documentation. Update the changelog and numerical assumptions when behavior changes.
- Review licenses before introducing dependencies. Do not publish local paths, private images, project files or secrets.
- Run the test suite before committing a milestone. Build release archives from an explicit allowlist.

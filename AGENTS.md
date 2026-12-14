# Repository Agent Rules

## Always Keep `README.md` Up to Date

- **Mandatory on every user-facing change or release:** Before finishing any task that changes features, supported models, CLI flags, default settings, platform/OS support, installation steps, or benchmark numbers (and always before tagging a release), review and update `README.md` so it stays accurate, concise, and beginner-friendly.
- **Keep `start.sh` and `README.md` in sync:** Whenever defaults, environment variables, or model recipes change in `start.sh` or `src/main.rs`, update both files together.
- **Be explicit about platforms:** Clearly state supported OS/architectures (Linux `aarch64` DGX Spark `sm_121`, Linux `x86_64` Blackwell `sm_120`, and WSL2 for Windows — no native Windows binary unless one is actually added).

# DeepShield

AI-powered deepfake and synthetic-media forensics for images and video.
Single local Streamlit app, single Python environment, one command to run.

> **Status:** image, face-swap and video detection implemented. Measured results and limitations: `docs/RESULTS.md`.

## Quick start

```bash
cd ~/deepshield
make setup          # venv + pinned deps + YuNet model + SQLite
make verify         # ruff + pytest + CUDA/tool smoke test
./run.sh            # Streamlit at http://localhost:8501
```

The venv lives at `~/.venv` (one level above the repo).
`make setup` and `run.sh` put `~/.local/bin` (static ffmpeg/ffprobe/exiftool)
and the venv on `PATH`.

## Environment (verified Phase 0)

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| GPU | NVIDIA RTX 5060 Laptop, 8 GB, driver 595.99 |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 (sm_120, fp16 autocast) |
| Face detector | OpenCV YuNet 2023mar, SHA256-pinned |
| Metadata | ExifTool 13.62, ffprobe, C2PA reader |

## Layout

```
deepshield/
  app.py                 Streamlit entry point
  config.py              paths, thresholds, device/AMP/batch defaults
  doctor.py              environment + CUDA + tool verification
  core/
    db.py                SQLite schema (users/scans/eval_results/audit)
    auth.py              bcrypt auth + roles
    face.py              YuNet detection, EXIF-safe image loading, crops
    errors.py            typed exceptions
  scripts/
    run.sh               Streamlit launcher
    fetch_models.py      download + SHA256 verification
  tests/                 pytest suite
  training/              data prep / training / evaluation (Phase 2)
  eval/results/          real evaluation JSONs (committed)
  data/                  datasets, DB, uploads, logs (gitignored)
  models/                checkpoints + ONNX (gitignored)
```

## Commands

| Command | Purpose |
|---|---|
| `make setup` | Create venv, install pinned deps, fetch YuNet, init DB |
| `make verify` | Full gate: ruff, pytest, model integrity, CUDA/tool smoke |
| `make doctor` | Environment checks only |
| `make run` / `./run.sh` | Launch Streamlit |
| `make lint` / `make test` | Individual checks |
| `make admin` | Create an administrator |
| `make eval` | Evaluation CLI (Phase 2) |

## Security

- bcrypt password hashes (cost 12), no plaintext passwords.
- Parameterized SQL only; per-call SQLite connections (Streamlit-safe).
- Upload type/size limits; uploaded media is sandboxed under `data/uploads`.
- Metadata is supporting evidence only and never alone produces a verdict.
- `DEEPSHIELD_ADMIN_PASSWORD` bootstraps the first admin; otherwise a random
  password is generated and shown once.

## Current limitations

- No trained checkpoints or real datasets are present yet.
- Branch B (AI-generated detector) is not selected until candidates are
  measured on the external set (Phase 2).
- GPU verification is required by `make verify` on this laptop.

# Dataset provenance and licensing

Every dataset used by DeepShield, where it came from, and how it is used in
the evaluation. **Nothing here is committed to git** — the archives and
extractions live under `data/` (gitignored); only this description is.

## Benchmark (train / val / test_benchmark)

### Tiny GenImage — option B1

| Field | Value |
|---|---|
| Role | Benchmark: real vs AI-generated images |
| Contents | 35,000 images — 17,500 real (ImageNet-style "nature" images) and 17,500 AI-generated from 7 generators: ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, Wukong |
| License | CC BY-NC-SA 4.0 (non-commercial research) |
| Official source | Kaggle `yangsangtai/tiny-genimage` (8,345,888,545 bytes) — requires a Kaggle API token (`~/.kaggle/kaggle.json`) |
| Used here | Hugging Face mirror `TheKernel01/Tiny-GenImage` (8,359,198,723 bytes, same license, same generators) |
| Why the mirror | No Kaggle token was available during the overnight run. The mirror is the same dataset; when the token arrives the Kaggle copy can be fetched and cross-checked the same way as Synthbuster below. |
| Provenance file | `data/raw/tiny-genimage-hf/SOURCE.json` (`"official": false`) |

## External (external_test)

### Synthbuster — option C1

| Field | Value |
|---|---|
| Role | External: unseen generators, never used for training or tuning |
| Contents (official) | 9 generators x 1,000 images: DALL·E 2, DALL·E 3, Adobe Firefly, Midjourney v5, Stable Diffusion 1.3, 1.4, 2, XL, GLIDE. Real counterpart: RAISE-1k (separate download) |
| License | CC BY-NC-SA 4.0 |
| Official source | Zenodo record 10066460, `synthbuster.zip`, 12,372,557,226 bytes, **published md5 `0695bd328e16ea21c5c9cc2ae1d994ff`** |
| Used here (provisional) | Hugging Face mirror `marco-willi/synthbuster-plus` (test split): 200 images per generator for the same 9 generators, the RAISE-1k real images, **plus 4 bonus generators that are not part of Synthbuster** (flux.1-dev, flux.1-schnell, imagen3, sd3-medium) |
| Slice rule | The 9 original generators + RAISE-1k reals = headline external set. The 4 bonus generators form a **separate slice** and never enter the headline external number. |
| Cross-check | `python -m deepshield.scripts.compare_mirror_vs_zenodo` compares every mirrored file with the official extraction by SHA256. |
| Provenance file | `data/raw/synthbuster-hf/SOURCE.json` (`"official": false`, lists `official: false`, the original/bonus/real generator lists and the authoritative Zenodo reference) |

## Face-swap data (option A1 / C2) — pending

| Field | Value |
|---|---|
| Role | Face-manipulation branch (branch A) |
| Dataset | FaceForensics++ c23 (1,000 source videos x 5 manipulations) |
| License | FaceForensics Terms of Use (research) |
| Access | Google form; the download script is sent on approval |
| Status | **Not available yet.** The user is submitting the form; the link is needed before any face-branch claim can be made. |

## Splits and leakage control

- Splits are assigned by hashing the **source** file (`sha256`), so duplicate
  files always land in the same split and no image can leak across
  train / val / test_benchmark / external_test.
- `python -m deepshield.training.leakage_check` verifies SHA256 disjointness,
  processed-path disjointness, the generator policy, external isolation and
  class balance, and writes `eval/results/leakage_*.json`.
- The external split is never read by the trainer or the tuner.

## Redistribution

None of these datasets may be redistributed. `data/` and `models/` are
gitignored, and no dataset bytes, keys or credentials are committed.

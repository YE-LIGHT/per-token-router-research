# Per-token / sentence-level expert routing for GPT-SoVITS

**Negative result study** · 2026-11-27

This repository contains the public, sanitized report of a research question:

> Can two GPT-SoVITS experts be routed at the semantic-token level to beat either single expert?

The short answer is **no** for the settings studied here. Teacher-forced oracle gains were large, but audio-level routing did not work.

## Key results

| Method | CER |
|---|---:|
| Best single expert (B) | **4.50%** |
| Sentence-level oracle (upper bound) | 3.97% |
| Sentence-level gate | 5.02% |
| Sentence-level classifier | 5.81% |
| Entropy token gate (R1) | 6.99% |
| Learned hard-switch gate (R2) | 99.8% |
| Soft-mix + smoothing (R3) | failed duration guard, 2/30 pass |

Teacher-forced oracle CE gain reached **23.45%** on the strongest group, but this did not translate into audio quality.

## Contents

- [`REPORT.md`](REPORT.md): full report (Chinese)
- [`results-summary.json`](results-summary.json): machine-readable summary
- [`scripts/`](scripts/README.md): sanitized reference implementations (environment-variable paths, no data/weights)
- [`requirements.txt`](requirements.txt): Python dependencies for the reference scripts
- [`NOTICE.md`](NOTICE.md): data/weights/third-party notice
- [`LICENSE`](LICENSE): MIT for the report, documentation, and scripts

## Code

The `scripts/` directory contains the **sanitized reference implementations** used for the study. They are not a one-click package: they require your own GPT-SoVITS v4 installation, prepared data, and checkpoints. All local paths, dataset names, and character names have been replaced with environment variables and generic group labels; see [`scripts/README.md`](scripts/README.md).

## Scope

- GPT semantic-token routing with a shared SoVITS decoder;
- three controlled dual-expert groups;
- ASR CER as the selection metric, plus duration/EOS guard;
- no data, audio, model weights, or gate checkpoints are included.

## What this does **not** prove

- It does not prove that every dynamic routing or MoE approach is impossible.
- It only covers GPT-token routing with a shared decoder, the three studied data groups, and the implemented gates.
- Sentence-level oracle is an upper bound, not a deployable method.

## License and rights

The report and documentation are MIT-licensed. GPT-SoVITS is a separate third-party MIT project and is not included. The experiments used third-party character voice data; those rights remain with their respective owners. No data, audio, weights, or reference files are redistributed here.

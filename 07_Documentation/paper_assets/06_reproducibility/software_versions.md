# Software versions

Read from the project `.venv` on 2026-11-29 with `importlib.metadata`. Pins are in `requirements.txt` at the repository root.

| Component | Version | Used for |
|---|---|---|
| Python | 3.10.11 | everything |
| numpy | 2.2.6 | everything |
| scipy | 1.15.3 | statistics (t-CI) |
| scikit-learn | 1.7.2 | RF attackers and proxy |
| torch | 2.5.1+cpu | CNN, PPO |
| stable-baselines3 | 2.8.0 | PPO |
| sb3-contrib | 2.8.0 | MaskablePPO (CC-PPO) |
| gymnasium | 1.2.3 | environment API |
| llama-cpp-python | 0.3.2 (CPU wheel; 0.3.38 fails on this AVX2-only CPU) | TinyLlama |
| sentence-transformers | 3.3.1 | MiniLM |
| transformers | 4.57.6 | MiniLM backend |
| matplotlib | 3.10.0 | figures |
| pillow | 12.3.0 | figure checks |
| pyyaml | 6.0.3 | configs |
| joblib | 1.6.0 | model persistence |
| pytest | 9.2.0 | tests (421 passed on 2026-11-29) |

## Models (pinned revisions; files are in git-ignored `03_Models/`, not copied here)

| Model | Revision / hash |
|---|---|
| TinyLlama-1.1B-Chat-v1.0, Q4_K_M GGUF (`TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`) | revision `52e7645ba7c309695bec7ac98f4f005b139cf465`; file SHA-256 `9fecc3b3…2776a0`; 638 MB |
| sentence-transformers/all-MiniLM-L6-v2 | revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; 87 MB |

## Hardware used

- CPU only: Intel i5-13420H (12 logical CPUs); 15.7 GB RAM; Windows 11.
- Runtimes are recorded in each run's metadata and in `experiment_log.md`.

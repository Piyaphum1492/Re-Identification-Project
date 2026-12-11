# Phase 0 Environment Report

Inspection date: 2026-12-11

| Item | Observed |
| --- | --- |
| CPU | Intel Core i5-11400H, 6 cores / 12 threads |
| RAM | 15.77 GB total; 2.87 GB available during inspection |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, compute capability 8.6 |
| NVIDIA driver | 621.14; `nvidia-smi` reports CUDA UMD 13.5 |
| Python before Phase 1 | No usable interpreter found |
| Disk free | C: 26.8 GB; D: 55.27 GB |
| OS registry | Product name `Windows 10 Home Single Language`, display version 26H2, build 26300 |

`systeminfo` and CIM queries were unavailable in the development session, so verify the Windows edition under **Settings > System > About**. A CUDA Toolkit compiler (`nvcc`) was not found. The NVIDIA driver supports CUDA 13.x runtimes; PyTorch is installed from a prebuilt CUDA wheel and does not require a separate Toolkit for inference.

Recommended runtime: Python 3.11 x64 and PyTorch 2.15.0 + CUDA 13.2 (`cu132`) with TorchVision 0.29.2. The selected Windows wheels are listed on the [official PyTorch wheel index](https://download.pytorch.org/whl/cu132/torch/) and [TorchVision wheel index](https://download.pytorch.org/whl/cu132/torchvision/).

Recommended initial models: YOLO11n at 640px, OSNet x0.25, and (for the later authorized face phase) an appropriately licensed lightweight face model. With 4 GB VRAM, use small batches and load vision models sequentially. Close memory-heavy applications before processing; only 2.87 GB system RAM was available at inspection time.

Disk planning: keep at least 12–15 GB free for the Python environment, model packages, caches, and generated media. Current C: and D: free space is sufficient for initial development, but video/output storage should be monitored.

## Phase 1 installation record

- Python 3.11.9 was installed for the current user.
- A project virtual environment and backend dependencies are created in Phase 1.
- GPU runtime verification is deferred until PyTorch/vision phases; no CUDA model was installed as part of Phase 1.

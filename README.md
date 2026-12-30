# Topik A: Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

## 1. Spesifikasi Hardware

## CPU
| Bagian | CPU (lokal) |
| :--- | :--- |
| **Perangkat** | Intel i7-13650HX (6 P-core + 8 E-core, 20 thread) |
| **Memori** | 9,6 GiB dialokasikan ke WSL2; RAM fisik [isi] |
| **Sistem** | WSL2, kernel 6.18.58.1; Windows [isi] |
| **Python** | 3.12.3, build standar (GIL aktif) |
| **Pustaka** | NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, threadpoolctl 3.8.0 |
| **Daya** | [isi mode daya dan status charger] |


## GPU

| Bagian | GPU (Colab) |
| :--- | :--- |
| **Perangkat** | Tesla T4, 15 GB |
| **Sistem** | Driver 580.82.07, CUDA 13.0 |
| **Pustaka** | CuPy , NumPy  |

## 2. Dataset & Verifikasi
**Folder** : data/download_verified_datasets.py
Berkas:
* data\verified\topik_a\dataset_manifest.json
* data\verified\topik_a\frames_sintetis_N2x128.npz
* data\verified\topik_a\iq_stream_10M_complex64.npy

**Note: File data mentah tidak dipublikasikan atau ditampilkan disinin** 

3. 




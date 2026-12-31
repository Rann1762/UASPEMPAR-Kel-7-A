# Topik A: Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

## 1. Spesifikasi Hardware

## CPU
| Bagian | CPU (lokal) |
| :--- | :--- |
| **Perangkat** | Intel i7-13650HX 14 core / 20 thread|
| **Memori** | 9,6 GiB dialokasikan ke WSL2; |
| **Sistem** | WSL2, kernel 6.18.58.1; Windows|
| **Python** | 3.12.3 |
| **Pustaka** | NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, threadpoolctl 3.8.0 |
| **Daya** | [Dalam Kondisi Plugged in] |


## GPU

| Bagian | GPU (Colab) |
| :--- | :--- |
| **Perangkat** | Tesla T4, 15 GB |
| **Sistem** | Driver 580.82.07, CUDA 13.0 |
| **Pustaka** | CuPy 14.0.1 , NumPy 2.4.6  |

## 2. Dataset & Verifikasi
**Folder** : data/download_verified_datasets.py
Berkas hasil dari `python download_verified_datasets.py freeze --topik A`
isi berkas **Data sintetis** :
* data\verified\topik_a\dataset_manifest.json
* data\verified\topik_a\frames_sintetis_N2x128.npz
* data\verified\topik_a\iq_stream_10M_complex64.npy
**DeepSig RadioML 2016.10A** (ditambahkan setelah video):
  * `RML2016.10a_dict.pkl`, sumber: https://www.deepsig.ai/datasets/
  *  Dipakai hanya untuk uji deteksi, dengan frame SNR 18 dB.
  * Frame 2×128 dirangkai menjadi aliran sebagai **rangkaian untuk keperluan benchmark**, bukan rekaman kontinu.
  * Berkas ini tidak tercantum di manifes, sehingga hash-nya tidak diverifikasi.



**Note: File data mentah tidak dipublikasikan atau ditampilkan disini** 
## 3. Struktur Repositori
```
src/common.py                 # Pengaturan thread, lokasi data, galat relatif
src/cpu_kernels.py            # FFT dan korelasi: sekuensial dan CPU paralel
tests/test_correctness.py     # Uji kebenaran (galat relatif < 1e-4)
bench/run_all.py              # Satu perintah untuk eksperimen CPU
bench/run_cpu.py              # Benchmark CPU (p = 1, 2, 4, 8; warm-up + 5 run)
bench/run_gpu.py              # Benchmark GPU CuPy (Colab T4)
bench/run_detect.py           # Uji deteksi matched filter
results/plot.py               # Ringkasan dan grafik
results/cpu_runs.csv          # Log mentah CPU
results/gpu_runs.csv          # Log mentah GPU
results/ringkasan_cpu.csv     # Speedup, efisiensi, Karp-Flatt, Amdahl
results/ringkasan_gpu.csv     # Median komponen waktu GPU
results/deteksi.csv          # Hasil uji deteksi
data/download_verified_datasets.py
pyproject.toml, uv.lock, requirements.txt
```
## 4. Cara Menjalankan
## Setup & Data (WSL2 Ubuntu)
```
cd ~/topik_a
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## Verifikasi Dataset dan uji Kebenaran
```
python data/download_verified_datasets.py verify --topik A
```
## Uji Deteksi RadioML
`python bench/run_detect.py --radioml`
## Uji Kebenaran & Benchmark CPU
Dalam Kondisi venv
```
python bench/run_all.py 
```
Perintah ini secara berurutan menjalankan uji kebenaran (pytest -vs tests), benchmark CPU (p = 1, 2, 4, 8), uji deteksi, serta pembuatan grafik di folder results/. Seluruh pengujian lolos dengan galat relatif terbesar sekitar 2×10⁻⁷ (ambang batas < 10⁻⁴).
**Semua pengukuran waktu memakai sinyal sintetis QPSK 10 juta sampel dengan seed tetap. RadioML hanya dipakai sebagai pembanding pada uji deteksi** (iq_stream_10M_complex64.npy)
atau bisa juga menjalankan satu satu menggunakan 
```
python tests/test_correctness.py atau pytest -vs tests
python bench/run_detect.py
python bench/run_cpu.py
python results/plot.py
```
## Benchmark GPU (Google Colab T4)
1. Buka Google Colab
2. Ubah runtime type ke T4 GPU
3. Pastikan `topik_a_colab.zip` sudah ada di Google Drive (`MyDrive/topik_a_colab.zip`). atau diubah ke folder sendiri dengan mengubah kode untuk lokasi folder/zip
4. Jalankan
```
from google.colab import drive
drive.mount('/content/drive')
!unzip -oq /content/drive/MyDrive/topik_a_colab.zip -d /content/
%cd /content/topik_a
!pip install -q threadpoolctl
!pip install -q cupy-cuda13x
!python data/download_verified_datasets.py verify --topik A
!python bench/run_gpu.py
!nvidia-smi
```
5. Download gpu_runs.csv dan pindahkan ke results

## 5. Metodologi Pengukuran
* Jumlah thread BLAS/OpenMP ditetapkan 1, sedangkan paralelisme FFT SciPy diatur melalui parameter `workers=p`.
* Setiap skenario diawali satu kali pemanasan (run ke-0) yang dicatat terpisah, kemudian diulang 5 kali. Hasil disajikan sebagai median dan simpangan baku.
* Waktu GPU dicatat untuk tiap tahap, yaitu H2D, eksekusi kernel, D2H, dan pembuatan plan, menggunakan CUDA event.
* Semua pengujian memenuhi kriteria kebenaran, dengan galat relatif maksimum sekitar 2×10⁻⁷ (batas yang diizinkan < 10⁻⁴).

## 6. Pengungkapan Penggunaan AI
**Pengembangan Kode pada folder dibantu menggunakan AI (Claude and Gemini) dari src/, tests/, bench/, results/plot.py. Seluruh Hasil seperti angka dan grafik dilakukan secara langsung manual di wsl2 tidak ada manipulasi data terkait hasilnya.**


## Revisi atau Tambahan sesudah bikin Video
1. Menambah uji deteksi dengan frame DeepSig RadioML 2016.10A
   (`RML2016.10a_dict.pkl`) sebagai pembanding frame sintetis,
   beserta hasilnya.
2. Mengubah `results/plot.py` untuk menghasilkan grafik tambahan,
   menampilkan waktu dalam ms, dan memperbaiki persentase porsi
   waktu GPU.

Benchmark CPU dan GPU tidak dijalankan ulang; data CSV waktu
eksekusi tetap sama.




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
| **Pustaka** | CuPy , NumPy  |

## 2. Dataset & Verifikasi
**Folder** : data/download_verified_datasets.py
isi berkasnya:
* data\verified\topik_a\dataset_manifest.json
* data\verified\topik_a\frames_sintetis_N2x128.npz
* data\verified\topik_a\iq_stream_10M_complex64.npy
Berkas hasil dari 
**Note: File data mentah tidak dipublikasikan atau ditampilkan disini** 

## 3. Struktur Repositori
```
src/rf_ops.py               # Implementasi sekuensial & CPU paralel (SciPy FFT, Numba prange; FRAME_LEN=1024, TEMPLATE_LEN=128)
tests/test_correctness.py   # Uji kebenaran (galat relatif ternormalisasi < 1e-4)
bench/run_cpu_bench.py      # Benchmark CPU (p = 1, 2, 4, 8; warm-up + pengulangan)
bench/colab_gpu.ipynb       # Benchmark GPU CuPy di Google Colab Tesla T4
bench/plot_results.py       # Skrip pembuat metrik & grafik otomatis
results/cpu_bench_raw.csv   # Log mentah benchmark CPU
results/gpu_bench_raw.csv   # Log mentah benchmark GPU Colab T4
results/summary_scaling_fft_10M.csv # Ringkasan scaling, speedup, efisiensi, dan Karp-Flatt
results/*.png               # Grafik waktu (log-log) dan kurva S(p) CPU
data/download_verified_datasets.py
pyproject.toml, uv.lock, requirements.txt
```
## 4. Cara Menjalankan
## Setup & Data (WSL2 Ubuntu)
```
cd ~/topik_a
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## Verifikasi Datashet dan uji Kebenaran
```
python download_verified_datasets.py verify --topik A
```

## Uji Kebenaran & Benchmark CPU

Dalam Kondisi venv
```
python run_all.py 
```
Perintah ini secara berurutan menjalankan uji kebenaran (pytest -vs tests), benchmark CPU (p = 1, 2, 4, 8), uji deteksi, serta pembuatan grafik di folder results/. Seluruh pengujian lolos dengan galat relatif terbesar sekitar 2×10⁻⁷ (ambang batas < 10⁻⁴).
atau bisa juga menjalankan satu satu menggunakan 
```
python tests/test_correctness.py
python bench/run_cpu.py
python results/plot.py
```
## Benchmark GPU (Google Colab T4)
1. Buka Google Collab
2. Ubah runtime type ke T4 GPU
3. Upload bench/run_gpu.py dan data/verified/topik_a/iq_stream_10M_complex64.npy ke collab panel file
4. Jalankan !python bench/run_gpu.py
5. Download gpu_runs.csv dan pindahkan ke results

## 5.Metodologi Pengukuran
Thread BLAS/OpenMP dikunci ke 1 (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, threadpoolctl). 
Run ke-0 dipisahkan sebagai warm-up / cold-start (kompilasi Numba JIT, inisialisasi CUDA & plan cuFFT).
Setiap skenario diulang 5 kali setelah warm-up; seluruh data mentah tersimpan di results/*.csv.
Perbandingan CPU (lokal) vs. GPU (Colab T4) dilakukan lintas mesin sesuai pengecualian Topik A pada TOR.

## 6. Pengungkapan Penggunaan AI
**Pengembangan Kode pada folder dibantun menggunakan Ai (Claude and Gemini) dari scr/, test/, bench/ results/plot.py. Seluruh Hasil seperti angka dan grafik dilakukan secara langsung manual di powershel or wsl2 tidak ada manipulasi data terkait hasilnya.**


**Revisi atau Tambahan sesudah bikin Video
1. Penambahan Kode Pada plot.py untuk mendapatkan grafik tambahan
2. Penambahan radioml untuk perbandingan data dari RML2016.10a_dict.pkl dengan sintesisnya frames_sintetis_N2x128.npz (Cuman untuk mendeteksinya)
3. 





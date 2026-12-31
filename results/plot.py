"""Buat tabel ringkasan dan grafik dari CSV mentah: python bench/plot.py"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = common.RESULTS
cpu = pd.read_csv(R / "cpu_runs.csv").query("phase == 'run'")
s = (cpu.groupby(["kernel", "impl", "N", "p"]).time_s
     .agg(["median", "mean", "std"]).reset_index())


def t(kernel, impl, N, p):
    q = s[(s.kernel == kernel) & (s.impl == impl) & (s.N == N) & (s.p == p)]
    return q["median"].iloc[0]


rows = []
for r in s[s.impl == "par"].itertuples():
    abs_s = t(r.kernel, "seq", r.N, 1) / r.median
    rel_s = t(r.kernel, "par", r.N, 1) / r.median
    kf = (1 / rel_s - 1 / r.p) / (1 - 1 / r.p) if r.p > 1 else float("nan")
    rows.append(dict(kernel=r.kernel, N=r.N, p=r.p, median_s=r.median, mean_s=r.mean,
                     std_s=r.std, S_abs=abs_s, E_abs=abs_s / r.p, S_rel=rel_s,
                     E_rel=rel_s / r.p, karp_flatt=kf))
tab = pd.DataFrame(rows)
# Prediksi Amdahl: fraksi serial diambil dari Karp-Flatt pada p=2
f2 = tab[tab.p == 2].set_index(["kernel", "N"]).karp_flatt.to_dict()
tab["S_amdahl"] = [1 / (f2[(r.kernel, r.N)] + (1 - f2[(r.kernel, r.N)]) / r.p)
                   if (r.kernel, r.N) in f2 else float("nan") for r in tab.itertuples()]
tab.to_csv(R / "ringkasan_cpu.csv", index=False)

gpu = None
if (R / "gpu_runs.csv").is_file():
    gpu = pd.read_csv(R / "gpu_runs.csv").query("phase == 'run'").copy()
    gpu["total"] = gpu.h2d_s + gpu.kernel_s + gpu.d2h_s
    gsum = gpu.groupby(["kernel", "N"])[["h2d_s", "kernel_s", "d2h_s", "total", "plan_s"]].median()
    gsum.to_csv(R / "ringkasan_gpu.csv")

for kernel in s.kernel.unique():
    plt.figure(figsize=(6, 4))
    seq = s[(s.kernel == kernel) & (s.impl == "seq")]
    par = s[(s.kernel == kernel) & (s.impl == "par")]
    best = par.groupby("N")["median"].min()
    plt.loglog(seq.N, seq["median"] * 1e3, "o-", label="Sekuensial")
    plt.loglog(best.index, best * 1e3, "s-", label="CPU paralel (p terbaik)")
    if gpu is not None:
        g = gsum.loc[kernel]
        plt.loglog(g.index, g.total * 1e3, "^-", label="GPU + transfer")
        plt.loglog(g.index, g.kernel_s * 1e3, "v--", label="GPU tanpa transfer")
        for label, col in (("dengan transfer", "total"), ("tanpa transfer", "kernel_s")):
            faster = [n for n in g.index if g.loc[n, col] < best[n]]
            if faster:
                n = faster[0]
                plt.plot(n, g.loc[n, col] * 1e3, "ko", ms=12, mfc="none")
                plt.annotate(f"break-even {label}: {n:.0e}", (n, g.loc[n, col] * 1e3), fontsize=7)
            print(f"{kernel}: GPU {label} pertama kali lebih cepat pada N = "
                  f"{faster[0] if faster else 'tidak terjadi'}")
    plt.xlabel("Jumlah sampel N")
    plt.ylabel("Waktu median (ms)")
    plt.title(kernel)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(R / f"waktu_{kernel}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    for N, g in tab[tab.kernel == kernel].groupby("N"):
        plt.plot(g.p, g.S_abs, "o-", label=f"N={N:.0e}")
    ps = sorted(tab.p.unique())
    plt.plot(ps, ps, "k--", label="ideal")
    plt.xlabel("Jumlah thread p")
    plt.ylabel("Speedup absolut S(p)")
    plt.title(kernel)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(R / f"speedup_{kernel}.png", dpi=200)
    plt.close()

# Grafik bernomor sesuai paper, satu file untuk setiap grafik
judul = {"corr": "Korelasi", "fft": "FFT 1-D", "fftbatch": "FFT batch"}


def pangkat(N):
    return f"$10^{len(str(int(N))) - 1}$"


def simpan(nama, judul_grafik, xlabel, ylabel, legenda=True):
    plt.title(judul_grafik)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if legenda:
        plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(R / f"{nama}.png", dpi=200)
    plt.close()


for kernel, label in judul.items():
    # Fig. 1-3 (waktu) dan Fig. 7 (speedup absolut)
    no = list(judul).index(kernel) + 1
    shutil.copy(R / f"waktu_{kernel}.png", R / f"fig{no}_waktu_{kernel}.png")
    shutil.copy(R / f"speedup_{kernel}.png", R / f"fig7_speedup_absolut_{kernel}.png")

    # Fig. 5 (speedup relatif) dan Fig. 6 (efisiensi relatif)
    ps = sorted(tab.p.unique())
    for col, ylabel, nama in (("S_rel", "S(p) relatif", "fig5_speedup_relatif"),
                              ("E_rel", "E(p) relatif", "fig6_efisiensi_relatif")):
        plt.figure(figsize=(6, 4))
        for (N, g), m in zip(tab[tab.kernel == kernel].groupby("N"), "os^D"):
            plt.plot(g.p, g[col], m + "-", label="N=" + pangkat(N))
        if col == "S_rel":
            plt.plot(ps, ps, "k--", label="Ideal")
        plt.xticks(ps)
        plt.grid(alpha=0.3)
        simpan(f"{nama}_{kernel}", label, "Jumlah thread p", ylabel)

    if gpu is None:
        continue

    # Fig. 4: porsi H2D, kernel, dan D2H terhadap waktu GPU
    g = gsum.loc[kernel]
    plt.figure(figsize=(6, 4))
    x = [pangkat(n) for n in g.index]
    bawah = 0
    for col, nama in (("h2d_s", "H2D"), ("kernel_s", "Kernel"), ("d2h_s", "D2H")):
        porsi = 100 * g[col] / (g.h2d_s + g.kernel_s + g.d2h_s)
        plt.bar(x, porsi, bottom=bawah, label=nama)
        bawah = bawah + porsi
    simpan(f"fig4_porsi_gpu_{kernel}", label, "Jumlah sampel N", "Porsi waktu (%)")

    # Fig. 8: throughput (juta sampel per detik)
    data = s[s.kernel == kernel]
    seq = data[data.impl == "seq"].groupby("N")["median"].min()
    par = data[data.impl == "par"].groupby("N")["median"].min()
    plt.figure(figsize=(6, 4))
    for waktu, m, nama in ((seq, "o-", "Sekuensial"), (par, "s-", "CPU paralel"),
                           (g.total, "^-", "GPU + transfer")):
        plt.loglog(waktu.index, waktu.index / waktu.values / 1e6, m, label=nama)
    plt.grid(True, which="both", alpha=0.3)
    simpan(f"fig8_throughput_{kernel}", label, "Jumlah sampel N", "Juta sampel/s")

print(tab.round(3).to_string(index=False))

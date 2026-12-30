"""Benchmark GPU. Jalankan di Google Colab (T4): python bench/run_gpu.py"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import cupy as cp
import numpy as np
from cupyx.scipy.fft import get_fft_plan

CORR_SRC = r"""
extern "C" __global__
void xcorr(const float2* x, const float2* h, float2* y, const int m, const int L) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= m) return;
    float re = 0.0f, im = 0.0f;
    for (int k = 0; k < L; ++k) {
        float2 a = x[n + k], b = h[k];       // a * conj(b)
        re += a.x * b.x + a.y * b.y;
        im += a.y * b.x - a.x * b.y;
    }
    y[n].x = re;
    y[n].y = im;
}
"""


def gpu_ms(fn):
    """Waktu satu operasi GPU dengan CUDA event yang disinkronkan."""
    cp.cuda.Device().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    out = fn()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=common.SIZES)
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()

    stream = common.load_stream()
    h_cpu = stream[:common.L_TEMPLATE].copy()
    common.RESULTS.mkdir(exist_ok=True)
    out_csv = common.RESULTS / "gpu_runs.csv"
    failed = False

    ms, kern = gpu_ms(lambda: cp.RawKernel(CORR_SRC, "xcorr"))
    h = cp.asarray(h_cpu)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "N", "phase", "run", "h2d_s", "kernel_s", "d2h_s", "plan_s", "rel_err"])
        for N in a.sizes:
            x_cpu = np.ascontiguousarray(stream[:N])
            x128 = x_cpu.astype(np.complex128)
            for name in ("fft", "fftbatch", "corr"):
                if name == "fft":
                    ref = np.fft.fft(x128)
                    shape, out_shape = (N,), (N,)
                elif name == "fftbatch":
                    shape = out_shape = (N // common.L_BLOCK, common.L_BLOCK)
                    ref = np.fft.fft(x128.reshape(shape), axis=-1)
                else:
                    shape, out_shape = (N,), (N - common.L_TEMPLATE + 1,)
                    ref = np.correlate(x128, h_cpu.astype(np.complex128), mode="valid")
                src = x_cpu.reshape(shape)
                xg = cp.empty(shape, cp.complex64)
                host = np.empty(out_shape, np.complex64)

                plan, plan_ms = None, 0.0
                if name != "corr":
                    cp.fft.config.get_plan_cache().clear()
                    xg.set(src)
                    axes = (-1,)
                    plan_ms, plan = gpu_ms(lambda: get_fft_plan(xg, axes=axes, value_type="C2C"))

                def compute():
                    if name == "corr":
                        m = out_shape[0]
                        y = cp.empty(m, cp.complex64)
                        kern(((m + 255) // 256,), (256,), (xg, h, y, np.int32(m), np.int32(h.size)))
                        return y
                    with plan:
                        return cp.fft.fft(xg, axis=-1)

                for r in range(a.runs + 1):  # r=0 = warm-up
                    h2d, _ = gpu_ms(lambda: xg.set(src))
                    ker, yg = gpu_ms(compute)
                    d2h, _ = gpu_ms(lambda: yg.get(out=host))
                    err = common.rel_error(ref, host)
                    phase = "warmup" if r == 0 else "run"
                    failed |= phase == "run" and not err < common.THRESHOLD
                    w.writerow([name, N, phase, r, h2d / 1e3, ker / 1e3, d2h / 1e3, plan_ms / 1e3, err])
                f.flush()
                print(f"{name:8s} N={N:>8d} h2d={h2d:.3f}ms kernel={ker:.3f}ms "
                      f"d2h={d2h:.3f}ms plan={plan_ms:.3f}ms err={err:.2e}")

    # Overhead peluncuran kernel: kernel korelasi dengan 1 keluaran dan L=1
    one = cp.ones(1, cp.complex64)
    y = cp.empty(1, cp.complex64)
    launch = [gpu_ms(lambda: kern((1,), (1,), (one, one, y, np.int32(1), np.int32(1))))[0]
              for _ in range(101)]
    print(f"\nMedian peluncuran kernel kosong: {np.median(launch[1:]) * 1000:.1f} us")
    print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    print(f"Tersimpan: {out_csv}")
    if failed:
        raise SystemExit("GAGAL: ada error relatif >= 1e-4")
    print("LOLOS kriteria kebenaran")


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common
import numpy as np
import pytest

import cpu_kernels as k


@pytest.mark.parametrize("N", common.SIZES)
def test_kebenaran(N):
    stream = common.load_stream()
    x, h = stream[:N], stream[:common.L_TEMPLATE].copy()
    x128 = x.astype(np.complex128)
    ref_fft = np.fft.fft(x128)
    ref_batch = np.fft.fft(x128.reshape(-1, common.L_BLOCK), axis=-1)
    ref_corr = np.correlate(x128, h.astype(np.complex128), mode="valid")

    cases = [
        ("fft_seq", ref_fft, k.fft_seq(x)),
        ("fft_p2", ref_fft, k.fft_par(x, 2)),
        ("fft_p4", ref_fft, k.fft_par(x, 4)),
        ("fft_p8", ref_fft, k.fft_par(x, 8)),
        ("batch_seq", ref_batch, k.fftbatch_seq(x)),
        ("batch_p2", ref_batch, k.fftbatch_par(x, 2)),
        ("batch_p4", ref_batch, k.fftbatch_par(x, 4)),
        ("batch_p8", ref_batch, k.fftbatch_par(x, 8)),
        ("corr_seq", ref_corr, k.corr_seq(x, h)),
        ("corr_par", ref_corr, k.corr_par(x, h)),
    ]

    print()
    for name, ref, out in cases:
        err = common.rel_error(ref, out)
        status = "PASS" if err < common.THRESHOLD else "FAIL"
        print(f"N={N:<8} {name:<10} rel_err={err:.3e} [{status}]")
        assert err < common.THRESHOLD, (
            f"{name} (N={N}): rel_err={err:.3e} >= {common.THRESHOLD}"
        )

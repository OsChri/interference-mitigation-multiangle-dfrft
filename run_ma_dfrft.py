import time

import matplotlib.pyplot as plt
import numpy as np

from dfrft_module import _get_dfrft_evecs
from MA_DFRFT import MA_DFRFT
from MA_SEPARATE_DFRFTS import MA_SEPARATE_DFRFTS

# Demonstrates the multiangle discrete fractional Fourier transform (MA-DFRFT) of our paper:
# Oswald, Christian, and Franz Pernkopf. "On multiangle discrete fractional periodic transforms."
# ICASSP 2026-2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2026.
#
# This script
#   1) verifies that the optimized MA-DFRFT of MA_DFRFT.py returns the same result as M_angle
#      separately computed DFrFT matrices,
#   2) compares the runtime of the optimized transform against those M_angle separate DFrFTs and
#   3) reproduces Fig. 1 of the paper.
#
# Note that the paper covers M-periodic transforms in general (the discrete sine, cosine, Hadamard
# and Hartley transform, among others), while this repository only implements the standard DFT instance,
# i.e. the MA-DFRFT.

# signal lengths N and numbers of fractional angles M_angle that are checked against the reference implementation;
# both even and odd N are covered, with and without angular downsampling (M_angle < N)
VERIFICATION_CASES = [(8, 8), (64, 64), (64, 16), (63, 64), (63, 16), (127, 128), (127, 32), (256, 64)]

# both implementations are exact, so they may only differ by the rounding of their differing operation
# orders; the observed deviations are around 1e-14
VERIFICATION_TOLERANCE = 1e-10

N_TIMING = 256  # signal length for the runtime comparison; the separate DFrFTs need M_angle * N^2 complex doubles
M_ANGLE_TIMING = 64  # angle resolution for the runtime comparison
N_TIMING_REPETITIONS = 20  # repetitions per implementation; the fastest one is reported

# The signal shown in Fig. 1 of the paper. It is a complex-valued signal of length 8 containing an LFM chirp component
# with a chirp rate of 1, which the MA-DFRFT compresses into a peak at the fractional orders 0.5 and
# 2.5 (the latter due to W^(a+2) = P W^a, see Sec. 4.1).
EXAMPLE_SIGNAL = np.array([
    11.247865144726742 - 0.7917054628521214j,
    -8.525727384416019 + 4.479149222994266j,
    4.071066159611085 - 6.816215112859551j,
    -1.0807399369572792 + 9.473168013027028j,
    -9.007132144344896 - 10.891093678904067j,
    15.531096997714197 - 5.7271975652216405j,
    11.089190101251656 + 2.4721922076298797j,
    10.948976565556595 + 4.563022794021869j,
])


def relative_error(X, X_reference):
    """
    Largest deviation between two transforms, relative to the magnitude of the reference.

    Parameters:
        X (np.ndarray): Transform to be checked.
        X_reference (np.ndarray): Reference transform of the same shape.

    Returns:
        float: Maximum absolute deviation divided by the maximum magnitude of the reference.
    """
    return np.max(np.abs(X - X_reference)) / np.max(np.abs(X_reference))


# %% 1) VERIFY THE OPTIMIZED TRANSFORM AGAINST THE REFERENCE IMPLEMENTATION

results = []

for n_verification, m_angle_verification in VERIFICATION_CASES:
    rng = np.random.default_rng([n_verification, m_angle_verification])
    x_verification = rng.standard_normal(n_verification) + 1j * rng.standard_normal(n_verification)

    X = MA_DFRFT(N=n_verification, M_angle=m_angle_verification)(x_verification)  # optimized transform
    X_separate = MA_SEPARATE_DFRFTS(N=n_verification, M_angle=m_angle_verification)(x_verification)  # separate DFrFT matrices

    results.append((n_verification, m_angle_verification, relative_error(X, X_separate)))

print(f"\n{'N':>5} {'M_angle':>8} {'delta to separate DFrFTs':>21}")
for n_verification, m_angle_verification, err_separate in results:
    print(f"{n_verification:5d} {m_angle_verification:8d} {err_separate:21.2e}")

worst_case_error = max(err_separate for _, _, err_separate in results)
if worst_case_error < VERIFICATION_TOLERANCE:
    print(f"\nall {len(results)} cases match the reference implementation (worst case: {worst_case_error:.2e})")
else:
    print(f"\nMISMATCH: the optimized transform deviates from the reference implementation by {worst_case_error:.2e}")

# %% 2) COMPARE THE RUNTIME OF THE OPTIMIZED TRANSFORM AGAINST M_ANGLE SEPARATE DFrFTs

rng = np.random.default_rng(0)
x_timing = rng.standard_normal(N_TIMING) + 1j * rng.standard_normal(N_TIMING)

# the eigenvectors and the M_angle DFrFT matrices are precomputed once, hence only the transforms themselves are timed
ma_dfrft = MA_DFRFT(N=N_TIMING, M_angle=M_ANGLE_TIMING)
ma_separate_dfrfts = MA_SEPARATE_DFRFTS(N=N_TIMING, M_angle=M_ANGLE_TIMING)

runtimes = []
for transform in [ma_dfrft, ma_separate_dfrfts]:
    transform(x_timing)  # warm-up, absorbing one-off costs such as thread startup and FFT planning

    single_runtimes = []
    for _ in range(N_TIMING_REPETITIONS):
        start_time = time.perf_counter()
        transform(x_timing)
        single_runtimes.append(time.perf_counter() - start_time)

    # the fastest of the repetitions is the one least distorted by other load on the machine
    runtimes.append(min(single_runtimes))

print(f"\nruntime for N = {N_TIMING}, M_angle = {M_ANGLE_TIMING} (fastest of {N_TIMING_REPETITIONS} transforms):")
print(f"  optimized MA-DFRFT:   {runtimes[0] * 1e3:8.2f} ms")
print(f"  separate DFrFTs:      {runtimes[1] * 1e3:8.2f} ms  ({runtimes[1] / runtimes[0]:.1f}x slower)")

# %% 3) REPRODUCE FIG. 1 OF THE PAPER

x = EXAMPLE_SIGNAL
N = len(x)

evecs = _get_dfrft_evecs(N, approx_order=N - 1).numpy()

X = MA_DFRFT(N=N)(x)

# X holds the fractional angles in ascending order from -180 degrees, whereas the transform computes
# them from a fractional order of 0 onwards; undo that shift to obtain the FFT output itself
X_ascending_orders = np.roll(X, N // 2, axis=0)

# Z_hat, displayed by panel (c), is the array the column-wise FFTs operate on: the matrix Z of
# eq. (4) with the eigenvector of eigenvalue index N folded onto index 0 for even N (eq. (6)), resp.
# with a row of zeros appended for odd N (Sec. 4.2). Inverting the FFTs recovers it from the
# transform itself, including the columns n > N/2 that MA_DFRFT.py mirrors rather than computes.
# This requires the full angular resolution used here; with angular downsampling the inverse FFTs
# would return the aliased Z_hat instead.
Z_hat = np.fft.ifft(X_ascending_orders, axis=0)

fig, axes = plt.subplots(1, 4, figsize=(20, 5), layout="constrained")

mesh = axes[0].pcolormesh(np.arange(N), np.arange(N), np.real(evecs), cmap="PiYG")
axes[0].set_title("(a) eigenvectors $V$")
axes[0].set_xlabel("k")
axes[0].set_ylabel("n")
axes[0].invert_yaxis()
fig.colorbar(mesh, ax=axes[0])

axes[1].stem(np.real(x), linefmt="C0-", markerfmt="C0o", label="real part")
axes[1].stem(np.imag(x), linefmt="C1-", markerfmt="C1o", label="imaginary part")
axes[1].set_title("(b) complex-valued signal $x$")
axes[1].set_xlabel("n")
axes[1].legend()

mesh = axes[2].pcolormesh(np.arange(N), np.arange(Z_hat.shape[0]), np.real(Z_hat), cmap="PiYG")
axes[2].set_title(r"(c) real part of $\hat{Z}$")
axes[2].set_xlabel("n")
axes[2].set_ylabel("k")
axes[2].invert_yaxis()
fig.colorbar(mesh, ax=axes[2])

# the paper shows the fractional orders between 0 and 4 rather than the angles between -180 and 180
# degrees that MA_DFRFT returns, hence the rolled transform from above
fractional_orders = 4 * np.arange(N) / N
mesh = axes[3].pcolormesh(np.arange(N), fractional_orders, np.abs(X_ascending_orders))
axes[3].set_title("(d) MA-DFRFT magnitudes $|X|$")
axes[3].set_xlabel("n")
axes[3].set_ylabel("fractional order $a$")
axes[3].set_yticks(fractional_orders)
axes[3].invert_yaxis()
fig.colorbar(mesh, ax=axes[3])

plt.show()
print("Done")

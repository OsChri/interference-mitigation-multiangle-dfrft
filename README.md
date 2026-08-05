# Multiangle DFRFT and FMCW Radar Interference Mitigation

Reference implementation accompanying two related papers:

- **[MA-DFRFT]** C. Oswald and F. Pernkopf, "On multiangle discrete fractional periodic transforms,"
  *ICASSP 2026 - IEEE International Conference on Acoustics, Speech and Signal Processing*, 2026.
  [doi:10.1109/ICASSP55912.2026.11460624](https://doi.org/10.1109/ICASSP55912.2026.11460624) ·
  [arXiv:2505.05388](https://arxiv.org/abs/2505.05388)
- **[IM]** C. Oswald and F. Pernkopf, "FMCW radar interference mitigation based on the fractional Fourier
  transform," *IEEE Transactions on Radar Systems*, vol. 4, pp. 549–563, 2026.
  [doi:10.1109/TRS.2026.3666094](https://doi.org/10.1109/TRS.2026.3666094) ·
  [arXiv:2504.03963](https://arxiv.org/abs/2504.03963)

The two papers overlap but are independent: **[MA-DFRFT]** develops the transform, **[IM]** uses it as the
core element of an interference mitigation (IM) algorithm for FMCW radar. Accordingly, this repository has
one entry point per paper, sharing the transform implementation:

| Entry point | Paper | What it does |
|---|---|---|
| `python run_ma_dfrft.py` | **[MA-DFRFT]** | Verifies the optimized transform against separately computed DFrFT matrices, compares their runtime and reproduces Fig. 1 of the paper. |
| `python run_im_frac.py` | **[IM]** | Runs the interference mitigation algorithm on the included radar sample and plots STFTs, range profiles, range-Doppler maps and object detections. |

Please read [Differences from the published papers](#differences-from-the-published-papers) before comparing
any output of this repository against the results reported in **[IM]**.

## Quickstart

```bash
git clone https://github.com/OsChri/interference-mitigation-multiangle-dfrft.git
cd interference-mitigation-multiangle-dfrft
conda env create -f environment.yml
conda activate dfrft-interference-mitigation
python run_ma_dfrft.py
python run_im_frac.py
```

The `pytorch` package pulled in by `environment.yml` defaults to a CPU build on most platforms; for a CUDA
build, follow [the official PyTorch install matrix](https://pytorch.org/get-started/locally/) and adjust the
`pytorch` line accordingly. A GPU is optional and used automatically if available, otherwise everything runs
on the CPU, where both scripts finish within seconds. The results in this repository were produced with
Python 3.10.12, numpy 1.24.4, scipy 1.11.1, matplotlib 3.9.3 and pytorch 2.0.0; `environment.yml` accepts
newer versions within the same major releases, which are expected but not guaranteed to behave identically. We use `pytorch` so that the transform's core
operations — the change of basis into the DFT eigenbasis and the column-wise FFTs — run as parallel batched
operations on the GPU if one is available.

## The multiangle DFRFT

The multiangle discrete fractional Fourier transform (MA-DFRFT) computes the exact DFrFT of a signal of length `N`
at `N` equally spaced fractional angles at once. A naive implementation costs `O(N^3)`; **[MA-DFRFT]**
reduces this to `O(N^2 log N)` by expressing the `N` transforms as column-wise FFTs of an intermediate
matrix `Z` (Sec. 3) and additionally halves the number of required FFTs by exploiting the symmetries of the
DFT eigenvectors (Sec. 4). `MA_DFRFT.py` implements both optimizations, plus the angular downsampling to
`M_angle < N, N mod M_angle = 0` angles introduced in **[IM]**, Sec. IV-A.

`run_ma_dfrft.py` checks the result of that optimized transform against `M_angle` separately computed
DFrFT matrices, for even and odd `N`, with and without angular downsampling.

**Scope:** the paper covers general `M`-periodic transforms — among others the discrete Fourier, sine,
cosine, Hadamard and Hartley transform — whereas this repository implements only the standard DFT instance,
i.e. the MA-DFRFT itself. The generalization to other `M`-periodic transforms is not part of this code.

Note that the two papers use differing notations: `M` in [MA-DFRFT] denotes the periodicity of the transform in question
(e.g., `M=4` for the DFrFT/DFT, as computing the DFT four times consecutively on a signal returns the signal itself);
in [IM], however, `M` denotes the reduced angular resolution which lowers the EMDFrFT's computational complexity. The
latter is named `M_angle` throughout this repository, in the code as well as in the documentation.

## The interference mitigation algorithm

For each fast-time sequence (one range line per range-Doppler sample), `im_frac.py`:

1. optionally applies the time-frequency padding scheme of **[IM]**, Sec. IV-C,
2. computes the MA-DFRFT of the sequence at `M_angle` fractional angles, either with the efficient EMDFrFT
   (`MA_DFRFT.py`) or with `M_angle` separate DFrFTs (`MA_SEPARATE_DFRFTS.py`),
3. restricts the search to angles within `±ALPHA_MAX` degrees (Sec. IV-B) and locates the global energy
   maximum over angle and position — an interfering chirp becomes impulse-like at the fractional angle
   matching its chirp rate, so it stands out against the noise floor there,
4. classifies that maximum with the LO-CFAR interference detector (Sec. III) and zeros the detected
   samples together with their guard cells,
5. repeats steps 2-4 on the zeroed signal until no further interference is detected, whilst exploiting the
   angle-additivity of the DFrFT so that no inverse transform is needed in between, and
6. reads the mitigated range profile off the last transform at the fractional angle of the ordinary DFT.

A separate 2D CA-CFAR detector (`CA_CFAR_obj_detector.py`) is used only for evaluation, to detect radar
targets in the resulting range-Doppler maps and compare detection performance before and after mitigation.
It plays no role in the mitigation algorithm itself.

The parameters are located at the top of `run_im_frac.py`:

| Parameter | Meaning                                                                                                                          |
|---|----------------------------------------------------------------------------------------------------------------------------------|
| `M_ANGLE` | Number of fractional angles evaluated (must be a multiple of 4 and must divide the padded signal length when `USE_EMDFrFT=True`) |
| `ALPHA_MAX` | Search range for interference chirps, in degrees (`-ALPHA_MAX` to `+ALPHA_MAX`)                                                  |
| `USE_EMDFrFT` | Use the fast FFT-based EMDFrFT (`True`) vs. brute-force separate DFrFTs (`False`)                                                |
| `USE_PADDING_SCHEME` | Apply the time-frequency padding scheme of Sec. IV-C                                                                             |
| `THRESHOLD_INT_DET` | Detection threshold (dB) of the LO-CFAR interference detector                                                                    |
| `N_GUARD_CELLS_INT_DET` | Guard cells of the LO-CFAR interference detector (also zeroed on detection)                                                      |

## Code and papers

| File | Paper | Corresponds to                                                                             |
|---|---|---|
| `dfrft_module.py` | both | DFrFT eigenvectors and matrices via the Hamiltonian eigendecomposition of Candan et al.    |
| `MA_DFRFT.py` | **[MA-DFRFT]** Sec. 3, 4.1, 4.2 · **[IM]** Sec. IV-A | The optimized multiangle transform including angular downsampling (EMDFrFT)             |
| `MA_SEPARATE_DFRFTS.py` | — | `M_angle` explicit DFrFT matrices; reference implementation to validate and compare against |
| `run_ma_dfrft.py` | **[MA-DFRFT]** Fig. 1 | Verification, runtime comparison and example figure                                        |
| `im_frac.py` | **[IM]** Sec. III, Alg. 1 · padding Sec. IV-C · angle restriction Sec. IV-B | The IM algorithm, per fast-time sequence                                                   |
| `LO_CFAR_intf_detector.py` | **[IM]** Sec. III | LO-CFAR detector deciding whether a maximum is an interference                             |
| `CA_CFAR_obj_detector.py` | **[IM]** Sec. VI | 2D CA-CFAR object detector, used for evaluation only                                       |
| `run_im_frac.py` | **[IM]** Fig. 1, Fig. 2 | The radar signal processing chain around the IM algorithm                                  |
| `misc_functions.py`, `plotting_functions.py` | — | dB conversion, range-Doppler maps and plotting helpers                                     |

## Differences from the published papers

The transform implementation matches **[MA-DFRFT]**. The IM implementation deviates from **[IM]** in two
respects:

1. **DFT eigenvectors.** The experiments in **[IM]** use the eigenvectors of the _centered_ DFT by Santhanam
   ([IM], ref. [47]), whereas this code uses those of the _standard_ DFT by Candan, Kutay & Ozaktas ([IM], ref. [31]), so that
   the range-spectrum returned by our IM method consists of exactly the same range bins as those of a numpy or torch FFT;
   running our IM algorithm with centered DFT eigenvectors would result in an offset of half a range bin compared to existing standard FFT implementations.
   Therefore, numerical results differ in detail from the published ones.
2. **Interference detector.** In **[IM]**, Sec. III, only the global maximum is classified and zeroed per
   iteration. Here, the LO-CFAR detector always additionally walks outwards from the maximum in both
   directions and classifies the adjacent cells as well, which we expect to remove incomplete
   interferences within fewer iterations.

## Conventions

- Fractional angles are tracked in **degrees** over `[-180, 180)` in steps of `360/M_angle`, not the `a ∈ [-2, 2)`
  convention used internally by `dfrftmtx`/`dfrft_module.py` (conversion: `a = angle_degrees / 90`).
- Signal batches are `(n_rd_samples, range_bins, n_ramps)`; the fast-time (range) axis is `-2`, the last axis
  is slow-time/Doppler.
- `torch.set_default_dtype(torch.float64)` is set at import time in the MA-transform modules.

## Citing

If you use this code, please cite the paper it belongs to:

```bibtex
@inproceedings{oswald2026multiangle,
  title     = {On multiangle discrete fractional periodic transforms},
  author    = {Oswald, Christian and Pernkopf, Franz},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {581--585},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICASSP55912.2026.11460624}
}

@article{oswald2026fmcw,
  title   = {{FMCW} radar interference mitigation based on the fractional {F}ourier transform},
  author  = {Oswald, Christian and Pernkopf, Franz},
  journal = {IEEE Transactions on Radar Systems},
  volume  = {4},
  pages   = {549--563},
  year    = {2026},
  doi     = {10.1109/TRS.2026.3666094}
}
```

## Acknowledgments

The DFrFT eigenvector construction in `dfrft_module.py` is adapted from
[tunakasif/torch-frft](https://github.com/tunakasif/torch-frft) (MIT License), which implements the method of
C. Candan, M. A. Kutay and H. M. Ozaktas, "The discrete fractional Fourier transform," *IEEE Transactions on
Signal Processing*, vol. 48, no. 5, pp. 1329–1337, 2000. Its copyright notice and full license text are
reproduced at the top of `dfrft_module.py`.

The multiangle transform generalizes the MA-CDFRFT of J. G. Vargas-Rubio and B. Santhanam, "On the multiangle
centered discrete fractional Fourier transform," *IEEE Signal Processing Letters*, vol. 12, no. 4,
pp. 273–276, 2005.

This work was funded by the Austrian Research Promotion Agency (FFG), Infineon Technologies Austria AG and
Graz University of Technology under the REPAIR project (40352729).

## License

MIT — see `LICENSE`.

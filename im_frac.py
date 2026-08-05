"""
FMCW radar mutual-interference mitigation in the fractional domain.

Equation and section references in the comments use [IM] for the radar paper (Oswald and Pernkopf,
"FMCW radar interference mitigation based on the fractional Fourier transform", IEEE TRS 2026) and
[MA-DFRFT] for the transform paper (Oswald and Pernkopf, "On multiangle discrete fractional periodic
transforms", ICASSP 2026), matching the labels used in the README.
"""

import scipy.ndimage
import scipy.signal
import numpy as np
from LO_CFAR_intf_detector import LO_CFAR_intf_detector
import matplotlib.pyplot as plt

from misc_functions import argmax_2d, band_edge_taper
from plotting_functions import plot_ma_dfrft

# Safety valve for the mitigation loop, which terminates on its own once no interference is left.
# Reaching this cap indicates a bug rather than a difficult sequence.
MAX_ITERATIONS = 20


def add_time_frequency_padding_td(signals, padding_factor):
    """
    Oversample and zero-pad signals in fast-time, as described in Sec. IV-C of the radar paper.

    The DFrFT eigenvectors only approximate the continuous Fourier transform's eigenfunctions, which
    degrades the compression of chirp components located in the corners of the signal's time-frequency
    representation. Oversampling the signal and padding it with zeros keeps those corners empty.

    Parameters:
        signals (np.ndarray): Batch of time-domain signals of shape
            (n_rd_samples, range_bins, n_ramps).
        padding_factor (float): Factor by which the sampling rate is increased and, in turn, the
            fraction of the padded signal that is zero.

    Returns:
        tuple[np.ndarray, int, int]: The padded signals of shape
        (n_rd_samples, padded_range_bins, n_ramps), the original fast-time length and the number of
        zeros prepended and appended, the latter two being needed to undo the padding.
    """
    original_sig_len = signals.shape[-2]

    # padding_factor is gamma of Sec. IV-C in [IM], derived heuristically by fitting a circle around the
    # signal's time-frequency representation
    oversampled_sig_len = int(np.ceil(original_sig_len * padding_factor))
    n_zeros_to_pad = int(oversampled_sig_len * (padding_factor - 1) // 2)

    signals = scipy.signal.resample(signals, oversampled_sig_len, axis=-2)  # raise sampling rate to gamma * 2 f_c
    signals = np.pad(signals, ((0, 0), (n_zeros_to_pad, n_zeros_to_pad), (0, 0)))  # frame the signal with zeros
    return signals, original_sig_len, n_zeros_to_pad


def remove_time_frequency_padding_rs(signals_rs, original_sig_len, n_zeros_to_remove):
    """
    Undo add_time_frequency_padding_td, given range-spectra instead of time-domain signals.

    The padding removal is implemented in this awkward manner, i.e. transforming back to the time
    domain, cropping and resampling, so that it exactly inverts the forward operation.

    Parameters:
        signals_rs (np.ndarray): Batch of fftshifted range-spectra of shape
            (n_rd_samples, padded_range_bins, n_ramps).
        original_sig_len (int): Fast-time length before padding, as returned by
            add_time_frequency_padding_td.
        n_zeros_to_remove (int): Number of zeros to crop at either end of the fast-time axis, as
            returned by add_time_frequency_padding_td.

    Returns:
        np.ndarray: Range-spectra of shape (n_rd_samples, original_sig_len, n_ramps).
    """
    signals_td = np.fft.ifft(np.fft.ifftshift(signals_rs, axes=-2), axis=-2, norm="ortho")

    # Slice the edges off
    signals_td = np.fft.fftshift(signals_td, axes=-2)
    signals_td = signals_td[..., n_zeros_to_remove:-n_zeros_to_remove, :]
    signals_td = np.fft.ifftshift(signals_td, axes=-2)

    signals_td = scipy.signal.resample(signals_td, original_sig_len, axis=-2)

    # Back to frequency domain
    return np.fft.fftshift(np.fft.fft(signals_td, axis=-2, norm="ortho"), axes=-2)


def im_frac(s_interfered_all,
            M_angle,
            alpha_max,
            threshold_int_det,
            n_guard_cells_int_det,
            window_size_int_det=None,
            use_emdfrft=True,
            use_padding_scheme=True,
            padding_factor=1.323,
            sequences_to_plot = ((-1, -1),)):
    """
    Mitigate FMCW radar mutual interference in the fractional domain.

    Implements the algorithm of the radar paper (Sec. III, summarized in Alg. 1), processing one
    fast-time sequence at a time. Per sequence, the MA-DFRFT is computed for M_angle fractional angles, the
    global maximum within the search space is classified by an LO-CFAR detector and zeroed if it is an
    interference, and the process is repeated on the zeroed signal until no interference is left. The
    angle-additivity of the DFrFT makes an inverse transform between iterations unnecessary, and since
    M_angle is a multiple of 4, the range-FFT is absorbed into the last transform (Sec. IV-B).

    Parameters:
        s_interfered_all (np.ndarray): Interfered time-domain signals of shape
            (n_rd_samples, range_bins, n_ramps); a single sample of shape (range_bins, n_ramps) is
            also accepted.
        M_angle (int): Number of evaluated fractional angles, equally spaced over [-180, 180) degrees
            (called M in [IM]; renamed to avoid the clash with the transform periodicity M of
            [MA-DFRFT]). Must be a multiple of 4 for the range-spectrum to be among them, and must
            divide the (padded) fast-time length if use_emdfrft is True.
        alpha_max (float): Half-width of the search space for interference chirps, in degrees. Chosen
            below 90 degrees so that objects, which have a chirp rate of zero, are not classified as
            interferences (Sec. III-A).
        threshold_int_det (float): Detection threshold of the LO-CFAR interference detector, in dB.
        n_guard_cells_int_det (int): Number of guard cells on either side of the cell under test.
            These are excluded from the noise estimate and zeroed along with a detection.
        window_size_int_det (int | None): Size of either noise-estimation window of the LO-CFAR
            detector. Defaults to the entire remaining signal.
        use_emdfrft (bool): If True, use the efficient FFT-based transform of MA_DFRFT.py, otherwise
            M_angle separately computed DFrFT matrices.
        use_padding_scheme (bool): If True, apply the padding scheme of Sec. IV-C before mitigation
            and undo it afterwards.
        padding_factor (float): Oversampling factor of the padding scheme.
        sequences_to_plot (tuple[tuple[int, int], ...]): (rd_sample_idx, ramp_idx) pairs for which the
            MA-DFRFT magnitudes of every iteration are plotted. The default pair matches no
            sequence, so nothing is plotted.

    Returns:
        np.ndarray: Mitigated range-spectra of shape (n_rd_samples, range_bins, n_ramps), i.e. the
        fast-time FFT of the mitigated signals, fftshifted along the range axis.
    """
    if s_interfered_all.ndim == 2:  # single sample only
        s_interfered_all = s_interfered_all[np.newaxis]

    # if M_angle is a multiple of 4, the DFT (i.e. the range-spectrum) is one of the evaluated fractional
    # angles and the range-FFT of the processing chain is absorbed into the EMDFrFT (Sec. IV-B, [IM])
    assert M_angle % 4 == 0, f"M_angle = {M_angle} should be multiple of 4 for the range-spectrum to be part of the EMDFrFT"

    if use_padding_scheme:
        s_interfered_all, original_sig_len, n_zeros_to_remove = add_time_frequency_padding_td(s_interfered_all, padding_factor)

    n_rd_samples, n_range_bins, n_ramps = s_interfered_all.shape  # = n samples if batchsize = 1

    if window_size_int_det is None:
        window_size_int_det = n_range_bins//2 - 1  # window of interference detector is entire remaining signal

    # instantiate LO-CFAR interference detector
    intf_cfar = LO_CFAR_intf_detector(threshold=threshold_int_det,
                                      window_size=window_size_int_det,
                                      guard_size=n_guard_cells_int_det)

    if use_emdfrft:
        # use FFTs to efficiently compute multiangle transform
        from MA_DFRFT import MA_DFRFT
        ma_dfrft = MA_DFRFT(N=n_range_bins, M_angle=M_angle)
    else:
        # directly compute matrix-vector multiplications
        from MA_SEPARATE_DFRFTS import MA_SEPARATE_DFRFTS
        ma_dfrft = MA_SEPARATE_DFRFTS(N=n_range_bins, M_angle=M_angle)

    alphas_all = ma_dfrft.alphas  # the M_angle equally spaced angles (alpha_M in Sec. IV-B of [IM])
    alphas_mask = np.abs(alphas_all) < alpha_max  # search space alpha = {alpha in alpha_M : |alpha| < alpha_max}, eq. (14) of [IM]

    s_mitigated_rs = np.zeros_like(s_interfered_all)

    # %% MAIN LOOP
    for rd_sample_idx in range(n_rd_samples):
        for ramp_idx in range(n_ramps):
            # perform interference mitigation one fast-time sequence at a time

            if (rd_sample_idx, ramp_idx) in sequences_to_plot:
                dfrfts_to_plot = []

            n_iters = 1

            print(f"processing sample {rd_sample_idx + 1}, sequence {ramp_idx + 1}...")

            # From the second iteration on, s_to_transform is a fractional representation rather than the
            # time-domain signal, so by angle-additivity (Sec. III, [IM]) row m of the transform then
            # corresponds to the absolute fractional angle alphas_all[(m + row_shift) % M_angle] instead of
            # alphas_all[m]. As described in Sec. IV-B of [IM], the transform itself is left untouched and
            # the row shift is instead applied to the binary search-space mask and to the tracked row index
            # of the range-spectrum m_RS.
            row_shift = 0

            s_to_transform = s_interfered_all[rd_sample_idx, :, ramp_idx]

            while True:  # loop of Alg. 1 in [IM]: one interference chirp is removed per iteration
                dfrfts = ma_dfrft(s_to_transform)

                # for the plots only, the rows are brought back into ascending-angle order
                if (rd_sample_idx, ramp_idx) in sequences_to_plot:
                    dfrfts_to_plot.append(np.roll(dfrfts, row_shift, axis=0)[alphas_mask])

                if n_iters > MAX_ITERATIONS:
                    print("Got stuck, breaking out of loop")
                    break  # avoid getting stuck in infinite loop, should never occur in practice

                # the binary mask M of Sec. IV-B in [IM], i.e. the search space of eq. (14) cyclically
                # shifted into the row coordinates of the current transform
                search_mask = np.roll(alphas_mask, -row_shift)

                # grid search of eq. (6) in [IM]: (alpha_hat, n_hat) = argmax |(W_alpha s)[n]| over the
                # search space, implemented by masking the rows outside +-alpha_max
                argmax_angle_idx, argmax_sample_idx = argmax_2d(np.abs(dfrfts * search_mask[:, None]))

                s_frac_domain = dfrfts[argmax_angle_idx]  # W_alpha_hat s, the row containing the global maximum

                # CFAR classification of the global maximum (Sec. III of [IM]): interference only if its
                # power exceeds the noise estimate sigma_hat^2 of eq. (8) by more than the threshold beta
                intf_detections = intf_cfar(s_frac_domain, argmax_sample_idx)

                if np.any(intf_detections):  # interference detected
                    # dilate the mask so that the G guard cells on either side of each detection are zeroed
                    # along with it, yielding the binary mask d of Sec. III in [IM]
                    intf_detections = scipy.ndimage.convolve1d(intf_detections, np.ones(2 * n_guard_cells_int_det + 1), mode="wrap") > 0

                    s_to_transform = np.where(intf_detections, 0, s_frac_domain)  # d (.) (W_alpha_hat s) of Sec. III, [IM]

                    # thanks to angle-additivity no inverse DFrFT is needed: the next iteration transforms
                    # d (.) (W_alpha_hat s) directly, and the row shift advances by the angle of that
                    # representation (Sec. IV-B, [IM])
                    row_shift = (row_shift + argmax_angle_idx + M_angle // 2) % M_angle

                    n_iters += 1

                else:
                    break  # done with this fast-time sequence

            if (rd_sample_idx, ramp_idx) in sequences_to_plot:  # plot DFrFTs of each iteration
                _, ax_ma_dfrft = plt.subplots(nrows=1, ncols=n_iters, figsize=(n_iters * 5, 4), layout="constrained", squeeze=False)
                ax_ma_dfrft = ax_ma_dfrft.flatten()
                for i in range(n_iters):
                    plot_ma_dfrft(dfrfts_to_plot[i], ax_ma_dfrft[i], title=f"MA-DFRFT within search space (iteration {i + 1})", alphas=alphas_all[alphas_mask],
                                  colorbar=i==n_iters-1, show_ylabel=i==0)

            # read the range-spectrum off the last transform at the tracked row m_RS (Sec. IV-B, [IM]):
            # the DFrFT at an absolute fractional angle of +90 degrees, i.e. the ordinary DFT, so the
            # range-FFT of the processing chain in Fig. 1 of [IM] is absorbed into the EMDFrFT
            m_rs = (-M_angle // 4 - row_shift) % M_angle
            s_mitigated_rs[rd_sample_idx, :, ramp_idx] = dfrfts[m_rs]

    if use_padding_scheme:
        s_mitigated_rs = remove_time_frequency_padding_rs(s_mitigated_rs, original_sig_len, n_zeros_to_remove)

        # Zeroing in the fractional domain induces broadband components (Sec. IV-C, [IM]), which the
        # padding scheme removes by cropping and low-pass filtering the mitigated range-spectrum.
        s_mitigated_rs *= band_edge_taper(s_mitigated_rs.shape[-2])[:, None]

    return s_mitigated_rs

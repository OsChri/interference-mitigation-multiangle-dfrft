import numpy as np
from scipy.signal.windows import hann


def band_edge_taper(n_bins, taper_start=0.45):
    """
    Raised-cosine taper suppressing the band edges of an fftshifted spectrum.

    The taper is 1 for normalized frequencies |f| <= taper_start and decays smoothly to 0 at the
    Nyquist frequency. The suppressed region lies beyond the receiver's anti-aliasing filter and
    carries no object information; tapering it avoids the ringing that a windowing function would
    otherwise produce at the discontinuity across the spectrum's circular seam.

    Parameters:
        n_bins (int): Number of frequency bins of the spectrum to be tapered.
        taper_start (float): Normalized frequency at which the taper starts, in [0, 0.5).

    Returns:
        np.ndarray: Taper of shape (n_bins,), in fftshifted order.
    """
    freqs = np.fft.fftshift(np.fft.fftfreq(n_bins))

    taper = np.ones(n_bins)
    beyond_start = np.abs(freqs) > taper_start
    taper[beyond_start] = 0.5 * (1 + np.cos(np.pi * (np.abs(freqs[beyond_start]) - taper_start) / (0.5 - taper_start)))
    return taper


def to_dB(signal, replace_inf_with=None, norm=False):
    """
    Convert magnitudes to decibels.

    Parameters:
        signal (np.ndarray): Real or complex valued input of arbitrary shape.
        replace_inf_with (float | None): If given, value that replaces the -inf entries resulting
            from zeros in the input.
        norm (bool): If True, normalize the result such that its maximum is at 0 dB.

    Returns:
        np.ndarray: Input in dB, of the same shape as the input.
    """
    # zeros in the input are expected and deliberately map to -inf, which replace_inf_with substitutes
    with np.errstate(divide='ignore'):
        out = 20 * np.log10(np.abs(signal))

    if norm:
        out = out - np.max(out)

    if replace_inf_with is not None:
        return np.where(np.isinf(out), replace_inf_with, out)
    else:
        return out


def crop_range(rd_maps, max_range=0.85):
    """
    Crop range-Doppler maps to the range bins that carry object information.

    Only the positive half of the range axis is kept, and the uppermost range bins are discarded.

    Parameters:
        rd_maps (np.ndarray): Batch of fftshifted range-Doppler maps of shape
            (n_rd_samples, range_bins, doppler_bins).
        max_range (float): Fraction of the range axis up to which bins are kept.

    Returns:
        np.ndarray: Cropped range-Doppler maps of shape (n_rd_samples, cropped_range_bins, doppler_bins).
    """
    n_range_bins = rd_maps.shape[1]
    max_range_bin = int(np.floor(n_range_bins * max_range)) + 1
    min_range_bin = n_range_bins // 2
    return rd_maps[:, min_range_bin:max_range_bin]


def argmax_2d(matrix):
    """
    Locate the global maximum of a 2D array.

    Parameters:
        matrix (np.ndarray): Real valued 2D array.

    Returns:
        tuple[int, int]: Row and column index of the global maximum.
    """
    return np.unravel_index(np.argmax(matrix), matrix.shape)


def to_rd_maps(signals, only_compute_doppler_fft=False):
    """
    Compute range-Doppler maps from fast-time/slow-time signals.

    Applies a Hann window in slow-time, transforms to the range-Doppler domain and crops the range
    axis with crop_range. The input array is left unchanged.

    Parameters:
        signals (np.ndarray): Batch of signals of shape (n_rd_samples, range_bins, n_ramps). Expected
            in the time domain, or already transformed along fast-time if only_compute_doppler_fft
            is True.
        only_compute_doppler_fft (bool): If True, only the slow-time FFT is computed, e.g. because
            the fast-time transform is already part of the interference mitigation output.

    Returns:
        np.ndarray: Range-Doppler maps of shape (n_rd_samples, cropped_range_bins, n_ramps).
    """
    # implements the Doppler-FFT and cropping stages of the FMCW processing chain in Fig. 1 of the
    # radar paper; for the IM output, the range-FFT is already absorbed into the EMDFrFT (Sec. IV-B)
    n_doppler_bins = signals.shape[-1]

    signals = signals * hann(n_doppler_bins)

    if only_compute_doppler_fft:
        signals = np.fft.fftshift(np.fft.fft(signals, axis=-1), axes=-1)
    else:
        signals = np.fft.fftshift(np.fft.fft2(signals, axes=(-1, -2)), axes=(-1, -2))
    signals = crop_range(signals)

    return signals

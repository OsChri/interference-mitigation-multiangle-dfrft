import numpy as np
from scipy.signal import stft

from misc_functions import to_dB


def line_plot(signals, ax, title, xlabel, legends=None, x_vals=None, ylabel=None, ylim=None):
    """
    Plot several real valued signals into one axis, drawing later ones with thinner lines.

    Parameters:
        signals (np.ndarray): Signals of shape (n_signals, n_samples); a single 1D signal is also accepted.
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str): Axis title.
        xlabel (str | None): Label of the x-axis.
        legends (list[str] | None): One legend entry per signal.
        x_vals (np.ndarray | None): x-values of the samples. Defaults to the sample indices.
        ylabel (str | None): Label of the y-axis.
        ylim (tuple[float, float] | None): Limits of the y-axis.
    """
    if signals.ndim == 1:
        signals = signals[np.newaxis]

    if x_vals is None:
        x_vals = range(signals.shape[1])

    # draw earlier signals with thicker lines, so that curves plotted on top remain distinguishable
    linewidths = np.arange(np.shape(signals)[0], 0, -1)

    for s in range(signals.shape[0]):
        ax.plot(x_vals, signals[s], linewidth=linewidths[s])

    ax.set_title(title)
    ax.grid(True)

    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if legends is not None:
        ax.legend(legends)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(ylim)


def plot_image(image, ax, title, xlabel=None, ylabel=None, convert_to_dB=False,
               extent=None, vmin=None, vmax=None, colorbar=True, cmap="viridis"):
    """
    Plot a 2D array as an image, optionally converting it to dB beforehand.

    Parameters:
        image (np.ndarray): 2D array to display.
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str | None): Axis title.
        xlabel (str | None): Label of the x-axis.
        ylabel (str | None): Label of the y-axis.
        convert_to_dB (bool): If True, display the input in dB, normalized such that its maximum is at
            0 dB and clipped at -90 dB.
        extent (list[float] | None): Data coordinates [left, right, bottom, top] of the image.
        vmin (float | None): Lower limit of the color scale. Overridden if convert_to_dB is True.
        vmax (float | None): Upper limit of the color scale.
        colorbar (bool): If True, add a colorbar to the figure.
        cmap (str): Name of the matplotlib colormap.
    """
    ax.set_title(title)

    if convert_to_dB:
        image = to_dB(image, replace_inf_with=-90, norm=True)
        vmin = -90

    im = ax.imshow(image, aspect="auto", vmin=vmin, vmax=vmax, extent=extent, interpolation='none', cmap=cmap)
    ax.set_xlabel(xlabel)

    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if colorbar:
        fig = ax.get_figure()
        fig.colorbar(im)


def plot_stft(signal, ax, title, colorbar=True, show_ylabel=True):
    """
    Plot the short-time Fourier transform of one fast-time sequence.

    Interferences appear as tilted lines in the time-frequency plane, since they are LFM chirps,
    whereas objects appear as horizontal lines, since they are sinusoids.

    Parameters:
        signal (np.ndarray): Time-domain signal of one fast-time sequence.
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str): Axis title.
        colorbar (bool): If True, add a colorbar to the figure.
        show_ylabel (bool): If True, label the frequency axis.
    """
    # a hop size of one sample (noverlap = nperseg - 1) gives a smooth time-frequency image, and
    # two-sided spectra are needed since the signals are complex-valued
    _, _, stft_matrix = stft(signal, window='hamming', nperseg=32, noverlap=31,
                             nfft=signal.shape[0], return_onesided=False)

    # center the zero frequency and flip, so that positive frequencies point upwards in the image
    stft_matrix = np.flipud(np.fft.fftshift(stft_matrix, 0))

    plot_image(stft_matrix, ax, title, "n", "normalized frequency" if show_ylabel else None, colorbar=colorbar,
               convert_to_dB=True, extent=[0, stft_matrix.shape[0], -0.5, 0.5])


def plot_ma_dfrft(ma_dfrft, ax, title, alphas, colorbar=True, show_ylabel=True):
    """
    Plot the magnitudes of a multiangle transform over fractional angle and sample index.

    An interference chirp is compressed into a peak at the fractional angle matching its chirp rate,
    which is what the mitigation algorithm searches for.

    Parameters:
        ma_dfrft (np.ndarray): Multiangle transform of shape (n_angles, n_samples).
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str): Axis title.
        alphas (np.ndarray): The fractional angles of the rows, in degrees, in ascending order.
        colorbar (bool): If True, add a colorbar to the figure.
        show_ylabel (bool): If True, label the fractional angle axis.
    """
    alpha_min = alphas[0]
    alpha_max = alphas[-1]

    plot_image(ma_dfrft, title=title,
               xlabel="n", ax=ax,
               ylabel="fractional angle [degrees]" if show_ylabel else None,
               convert_to_dB=True, extent=[0, ma_dfrft.shape[1], alpha_min, alpha_max], colorbar=colorbar)


def plot_detections(detections, ground_truth, ax, title=None, xlabel=None, ylabel=None):
    """
    Plot object detections against the ground truth, color coded by detection outcome.

    Parameters:
        detections (np.ndarray): Boolean detection mask of one range-Doppler map.
        ground_truth (np.ndarray): Boolean ground truth mask of the same shape.
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str | None): Axis title.
        xlabel (str | None): Label of the x-axis.
        ylabel (str | None): Label of the y-axis.
    """
    det_map = -np.flipud(detections.astype(int) * 2 + ground_truth.astype(int))

    plot_image(det_map, ax, title, xlabel, ylabel, extent=[-0.5, 0.5, 0, 1], vmin=-3, vmax=0, colorbar=False, cmap="Accent")
    # value -3: green: true positive,
    # value -2: orange: false positive,
    # value -1: red: false negative,
    # value  0: grey: true negative


def plot_rd_map(rd_map, ax, title, colorbar=True, xlabel=None, ylabel=None):
    """
    Plot one range-Doppler map in dB, with range increasing upwards.

    Parameters:
        rd_map (np.ndarray): Range-Doppler map of shape (range_bins, doppler_bins).
        ax (matplotlib.axes.Axes): Axis to plot into.
        title (str): Axis title.
        colorbar (bool): If True, add a colorbar to the figure.
        xlabel (str | None): Label of the velocity axis.
        ylabel (str | None): Label of the range axis.
    """
    plot_image(np.flipud(rd_map), ax, title, xlabel, ylabel, convert_to_dB=True,
               extent=[-0.5, 0.5, 0, 1], colorbar=colorbar)

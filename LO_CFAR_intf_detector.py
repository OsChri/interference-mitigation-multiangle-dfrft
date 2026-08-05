import numpy as np

class LO_CFAR_intf_detector:
    """
    Least-of CFAR detector deciding whether a sample of a fractional representation is an interference.

    Classifies samples of a fast-time sequence in the fractional domain as interfered or not, as
    described in Sec. III of:
    Oswald, Christian, and Franz Pernkopf. "FMCW radar interference mitigation based on the fractional Fourier transform."
    IEEE Transactions on Radar Systems (2026).

    A separate noise estimate is computed on either side of the cell under test and the smaller of the
    two is used, which limits the influence of objects and other interferences on the estimate. Guard
    cells around the cell under test are excluded from it, since interferences are not compressed into
    a single sample perfectly.

    Deviating from the paper, where only the cell under test itself is classified, this detector also
    walks outwards from it in both directions and classifies the adjacent cells, until a cell is not
    classified as interference anymore. This is expected to remove an incomplete interference within
    fewer iterations of the mitigation algorithm.
    """

    def __init__(self, threshold, window_size, guard_size):
        """
        Parameters:
            threshold (float): Detection threshold in dB. A cell is classified as an interference if
                its power exceeds the noise estimate by more than this.
            window_size (int): Size of either noise-estimation window, in samples.
            guard_size (int): Number of guard cells on either side of the cell under test, which are
                excluded from the noise estimate.
        """
        self.threshold = threshold
        self.window_size = window_size
        self.guard_size = guard_size

    def classify_single_cell(self, signal, cut_idx):
        """
        Classify a single cell under test as interference or not.

        Parameters:
            signal (np.ndarray): Fractional representation of one fast-time sequence.
            cut_idx (int): Index of the cell under test. Indices outside the signal are wrapped
                around, since the noise-estimation windows are circular.

        Returns:
            bool: True if the cell exceeds the noise estimate by more than the threshold.
        """
        wrapped_cut_idx = np.mod(cut_idx, len(signal))  # in case CUT rolls over edges of signal
        signal_energy = np.square(np.real(signal)) + np.square(np.imag(signal))  # |(W_alpha_hat s)[n]|^2

        # rotate the energies so that the cell under test sits at index 0 and the two noise-estimation
        # windows can be sliced relative to it, wrapping around the sequence ends
        rolled_energy = np.roll(signal_energy, -wrapped_cut_idx)

        # The windows on either side of the cell under test each hold window_size - guard_size cells and
        # exclude the guard cells, which may contain imperfectly compressed interference energy. Averaging
        # a window estimates the residual signal's average power sigma_hat^2, eq. (8) of the radar paper,
        # with the window size Phi.
        win_right = rolled_energy[self.guard_size+1:self.window_size+1]
        # the symmetric slicing of the two windows has only been checked for even-length signals
        assert len(signal_energy) % 2 == 0, "check if the window slicing also works for odd-length signals"

        win_left = rolled_energy[-self.window_size:-self.guard_size]

        # win_left is larger by one element in case of odd-length total window_size

        noise_est_right = 10 * np.log10(np.mean(win_right))
        noise_est_left = 10 * np.log10(np.mean(win_left))

        # least-of CFAR (Sec. III of the radar paper): taking the smaller of the two estimates minimizes
        # the influence of other interferences corrupting some region of W_alpha_hat s
        noise_est = min(noise_est_right, noise_est_left)

        peak_energy = 10 * np.log10(signal_energy[wrapped_cut_idx])
        sinr = peak_energy - noise_est

        # classify as interference if the power of the cell under test exceeds sigma_hat^2 by more than
        # the threshold beta (in dB), as described in Sec. III of the radar paper
        return sinr > self.threshold

    def __call__(self, signal, cut_idx):
        """
        Classify the cell under test and, if it is an interference, its adjacent cells.

        Parameters:
            signal (np.ndarray): Fractional representation of one fast-time sequence.
            cut_idx (int): Index of the cell under test, i.e. of the global maximum found by the
                mitigation algorithm.

        Returns:
            np.ndarray: Boolean mask of the same length as the signal, marking the samples classified
            as interference. It is all False if the cell under test is not an interference.
        """
        N = len(signal)

        detection_mask = np.zeros(N, dtype=bool)
        detection = self.classify_single_cell(signal, cut_idx)
        detection_mask[cut_idx] = detection

        if detection:
            # walk outwards from the cell under test in both directions, classifying the adjacent
            # cells until one of them is not an interference anymore
            for direction in (1, -1):
                offset = 1
                while self.classify_single_cell(signal, cut_idx + direction * offset):
                    detection_mask[(cut_idx + direction * offset) % N] = True
                    offset += 1

        return detection_mask
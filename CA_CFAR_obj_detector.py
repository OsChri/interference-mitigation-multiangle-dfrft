import torch

torch.set_default_dtype(torch.float64)  # match the double precision used by the MA-transform modules

class CA_CFAR_OBJ_DETECTOR:
    """
    Two-dimensional cell-averaging CFAR detector for objects in range-Doppler maps.

    Estimates the noise level of every cell by averaging the surrounding cells, implemented as a
    circularly padded 2D convolution, and detects a cell as an object if its power exceeds that
    estimate by more than the threshold.

    This detector is used for evaluation only, i.e. to compare object detection performance before and
    after interference mitigation (Sec. VI of the radar paper). It plays no role in the mitigation
    algorithm itself, which uses the separate LO_CFAR_intf_detector to detect interferences.
    """

    def __init__(self, range_win_size, doppler_win_size, range_guard_size, doppler_guard_size, threshold_db):
        """
        Parameters:
            range_win_size (int): Half-width of the averaging window along the range axis, in cells.
            doppler_win_size (int): Half-width of the averaging window along the Doppler axis.
            range_guard_size (int): Half-width of the guard region along the range axis, which is
                excluded from the noise estimate.
            doppler_guard_size (int): Half-width of the guard region along the Doppler axis.
            threshold_db (float): Detection threshold in dB above the estimated noise level.
        """
        self.threshold_linear = 10 ** (threshold_db / 10.0)  # convert the dB threshold to a linear power ratio once
        self.range_win_size = range_win_size
        self.doppler_win_size = doppler_win_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # The noise estimate of every cell is the average energy of its surroundings, computed by
        # convolving the energy map with this window: ones over the full averaging extent, zeros over
        # the guard region in the middle (which contains the cell under test and the sidelobes of a
        # potential object there), normalized so that the convolution yields the average.
        averaging_window = torch.ones((2 * range_win_size + 1, 2 * doppler_win_size + 1))

        averaging_window[range_win_size - range_guard_size:range_win_size + 1 + range_guard_size,
                         doppler_win_size - doppler_guard_size:doppler_win_size + 1 + doppler_guard_size] = 0

        averaging_window /= torch.sum(averaging_window)

        self.averaging_window = averaging_window.to(self.device)[None, None]  # conv2d expects (out, in, H, W)

    def __call__(self, rd_maps):
        """
        Detect objects in a batch of range-Doppler maps.

        Parameters:
            rd_maps (np.ndarray | torch.Tensor): Range-Doppler maps of shape
                (n_rd_samples, range_bins, doppler_bins).

        Returns:
            np.ndarray: Boolean detection mask of the same shape as the input.
        """
        rd_maps = torch.as_tensor(rd_maps, device=self.device)

        rd_maps_energies = torch.square(torch.abs(rd_maps))
        rd_maps_energies = rd_maps_energies.reshape(-1, 1, rd_maps.shape[-2], rd_maps.shape[-1])  # conv2d requires 4D input

        padded_rd_maps = torch.nn.functional.pad(rd_maps_energies, (self.doppler_win_size, self.doppler_win_size, self.range_win_size, self.range_win_size), mode='circular')

        # the convolution computes every cell's noise estimate at once
        noise_estimates = torch.nn.functional.conv2d(padded_rd_maps, self.averaging_window, padding="valid")

        obj_detections = rd_maps_energies > (self.threshold_linear * noise_estimates)

        return obj_detections.reshape(rd_maps.shape).cpu().numpy()  # go back to 3D array
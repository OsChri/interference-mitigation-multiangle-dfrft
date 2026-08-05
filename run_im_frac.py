import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import hann

from im_frac import im_frac
from misc_functions import to_rd_maps, to_dB
from plotting_functions import line_plot, plot_stft, plot_detections, plot_rd_map

from CA_CFAR_obj_detector import CA_CFAR_OBJ_DETECTOR

# Demonstrates the FMCW radar mutual-interference mitigation (IM) of our paper:
# Oswald, Christian, and Franz Pernkopf. "FMCW radar interference mitigation based on the fractional Fourier transform."
# IEEE Transactions on Radar Systems (2026).
#
# This script implements the radar signal processing chain of the paper's Fig. 1 around the IM
# algorithm of im_frac.py. It
#   1) loads the included radar sample and applies the fast-time window,
#   2) mitigates the interferences in the fractional domain,
#   3) computes range-Doppler maps and detects objects in them with a CA-CFAR detector and
#   4) plots one fast-time sequence before and after mitigation (Fig. 1 below) as well as the
#      resulting range-Doppler maps and object detections (Fig. 2 below).
#
# Variables are suffixed by the domain they live in: _td for fast-time/slow-time signals, _rs for
# range-spectra (the fast-time FFT) and _rd for range-Doppler maps (the fast- and slow-time FFT).
# Section references in the comments point to the paper cited above.

# PARAMETERS OF THE INTERFERENCE MITIGATION
USE_EMDFrFT = True  # use the FFT-based EMDFrFT or instead compute M_ANGLE independent DFrFTs
USE_PADDING_SCHEME = True  # use padding scheme of Sec. IV-C
THRESHOLD_INT_DET = 24  # detection threshold of the LO-CFAR interference detector in dB (beta in Sec. III)
N_GUARD_CELLS_INT_DET = 10  # guard cells of the LO-CFAR interference detector, which are zeroed along with a detection (G in Sec. III)
ALPHA_MAX = 80  # interference chirps are searched for at fractional angles between -ALPHA_MAX and ALPHA_MAX degrees (alpha_max in Sec. III-A)

# Number of evaluated fractional angles, called M in Sec. IV-A and renamed here to avoid the clash
# with the transform periodicity M of the MA-DFRFT paper (see the README's notation note). It must be
# a multiple of 4 for the range-spectrum to be one of the evaluated angles, and when using the
# EMDFrFT it must divide the fast-time length, which is 896 with and 512 without the padding scheme.
M_ANGLE = 128

# PARAMETERS OF THE CA-CFAR OBJECT DETECTOR, which is used to evaluate the mitigation (Sec. VI) and
# is not part of the algorithm itself
ca_cfar_obj_detector = CA_CFAR_OBJ_DETECTOR(range_win_size=20,
                                            doppler_win_size=20,
                                            range_guard_size=2,
                                            doppler_guard_size=2,
                                            threshold_db=14)

# the range-Doppler sample and the fast-time sequence within it that the figures below show
RD_MAP_TO_PLOT = 0
RAMP_TO_PLOT = 51


# %% LOAD THE DEMONSTRATION SAMPLE

# An interfered range/ramp cube and its interference-free ground truth. The leading axis is added so that
# the arrays have the batch shape (n_rd_samples, range_bins, n_ramps) used throughout.
sample = np.load('./data/sample0001.npz')
s_interfered_td = sample['arr_0'][None]
ground_truth_td = sample['arr_1'][None]

# The fast-time window of the processing chain suppresses the sidelobes of the objects in the
# range-spectrum. It is applied before the mitigation, so that the interferences the algorithm sees
# are the windowed ones.
range_window = hann(s_interfered_td.shape[1])[np.newaxis, :, np.newaxis]
s_interfered_td *= range_window
ground_truth_td *= range_window


# %% MITIGATE THE INTERFERENCES

# The algorithm returns range-spectra rather than time-domain signals: since M_ANGLE is a multiple
# of 4, the range-FFT of the processing chain is one of the evaluated fractional angles and is
# absorbed into the last transform of the mitigation (Sec. IV-B).
s_mitigated_rs = im_frac(s_interfered_td,
                         M_angle=M_ANGLE,
                         alpha_max=ALPHA_MAX,
                         threshold_int_det=THRESHOLD_INT_DET,
                         n_guard_cells_int_det=N_GUARD_CELLS_INT_DET,
                         use_emdfrft=USE_EMDFrFT,
                         use_padding_scheme=USE_PADDING_SCHEME,
                         sequences_to_plot=[(RD_MAP_TO_PLOT, RAMP_TO_PLOT)])


# %% EVALUATE THE MITIGATION ON RANGE-DOPPLER MAPS

# The interfered and the ground truth signals still need both FFTs of the processing chain, whereas
# the mitigated signal only needs the slow-time one, its range-FFT being part of the IM output.
ground_truth_rd = to_rd_maps(ground_truth_td)
s_interfered_rd = to_rd_maps(s_interfered_td)
s_mitigated_rd = to_rd_maps(s_mitigated_rs, only_compute_doppler_fft=True)

# Detecting objects in all three range-Doppler maps shows how many of the objects that are
# detectable without interference are lost to it, and how many of them the mitigation recovers.
obj_detections_gt = ca_cfar_obj_detector(ground_truth_rd)
obj_detections_interfered = ca_cfar_obj_detector(s_interfered_rd)
obj_detections_mitigated = ca_cfar_obj_detector(s_mitigated_rd)


# %% FIGURE 1: ONE FAST-TIME SEQUENCE BEFORE AND AFTER MITIGATION

fig_1, ax_1 = plt.subplots(1, 4, figsize=(20, 4), layout="constrained")

# undo the range-FFT of the IM output, as the first three panels show time-domain signals
s_mitigated_td = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(s_mitigated_rs, axes=-2), axis=-2, norm="ortho"), axes=1)

# In the time-frequency plane, the interferences appear as tilted lines, since they are LFM chirps,
# and the objects as horizontal ones, since they are sinusoids. Comparing both STFTs shows
# what the mitigation removed and what it left untouched.
plot_stft(s_interfered_td[RD_MAP_TO_PLOT, :, RAMP_TO_PLOT], ax_1[0], "STFT input signal", colorbar=False)
plot_stft(s_mitigated_td[RD_MAP_TO_PLOT, :, RAMP_TO_PLOT], ax_1[1], 'STFT interference mitigated signal', show_ylabel=False)

# these two panels compare the selected sequence against its ground truth in the time domain
# and in the range-spectrum, where the objects appear as peaks
stacked_signals = np.array([s_interfered_td[RD_MAP_TO_PLOT, :, RAMP_TO_PLOT],
                            ground_truth_td[RD_MAP_TO_PLOT, :, RAMP_TO_PLOT],
                            s_mitigated_td[RD_MAP_TO_PLOT, :, RAMP_TO_PLOT]])

legends = ["interfered", "ground truth", "interference mitigated"]

line_plot(np.real(stacked_signals), ax_1[2],
              'Time-domain signals (real part)',
              "time index", ylabel="real part of signal",
          legends=legends)

range_spectra = to_dB(np.fft.fftshift(np.fft.fft(stacked_signals), axes=-1), norm=True)
frequencies = np.fft.fftshift(np.fft.fftfreq(stacked_signals.shape[1]))

line_plot(range_spectra, ax_1[3],
              'Range spectra', "normalized frequency", ylim=(-90, 0),
          legends=legends, x_vals=frequencies, ylabel="magnitude [dB]")


# %% FIGURE 2: RANGE-DOPPLER MAPS AND OBJECT DETECTIONS

fig_2, ax_2 = plt.subplots(2, 3, figsize=(5 * 3, 4 * 2), layout="constrained")

# top row: the interference raises the noise floor of the range-Doppler map, burying the weaker
# objects that are visible in the ground truth and recovered after mitigation
plot_rd_map(s_interfered_rd[RD_MAP_TO_PLOT], ax=ax_2[0, 0], title="Interfered RD map & Detections", colorbar=False, ylabel="range (normalized)")
plot_rd_map(ground_truth_rd[RD_MAP_TO_PLOT], ax=ax_2[0, 1], title="Ground Truth RD map & Detections", colorbar=False)
plot_rd_map(s_mitigated_rd[RD_MAP_TO_PLOT], ax=ax_2[0, 2], title="Interference mitigated RD map & Detections")

# Bottom row: the corresponding detections, each compared against the ground truth detections and
# colored by outcome (green: true positive, orange: false positive, red: false negative, grey: true
# negative). The middle panel compares the ground truth against itself and is therefore the
# reference showing all objects as true positives.
plot_detections(obj_detections_interfered[RD_MAP_TO_PLOT], obj_detections_gt[RD_MAP_TO_PLOT], ax=ax_2[1, 0], xlabel="velocity (normalized)", ylabel="range (normalized)")
plot_detections(obj_detections_gt[RD_MAP_TO_PLOT], obj_detections_gt[RD_MAP_TO_PLOT], ax=ax_2[1, 1], xlabel="velocity (normalized)")
plot_detections(obj_detections_mitigated[RD_MAP_TO_PLOT], obj_detections_gt[RD_MAP_TO_PLOT], ax=ax_2[1, 2], xlabel="velocity (normalized)")

plt.show()
print("Done")

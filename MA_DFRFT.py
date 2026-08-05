from dfrft_module import _get_dfrft_evecs
import numpy as np
import torch

# use double precision for improved numerical stability for larger N
torch.set_default_dtype(torch.float64)

class MA_DFRFT:
    """
    Multiangle discrete fractional Fourier transform (MA-DFRFT).

    Computes the DFrFT of a signal for M_angle equally spaced fractional angles at once, including all
    optimizations described in our paper:
    Oswald, Christian, and Franz Pernkopf. "On multiangle discrete fractional periodic transforms."
    ICASSP 2026-2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2026.

    That is, the transforms are expressed as column-wise FFTs of an intermediate matrix Z (Sec. 3),
    and the symmetries of the DFT eigenvectors are exploited to halve the number of FFTs by computing
    one half of the samples and mirroring the other (Sec. 4).

    Additionally, it implements angular downsampling as part of the efficient multiangle discrete fractional Fourier
    transform (EMDFrFT) described in the paper:
    Oswald, Christian, and Franz Pernkopf. "FMCW radar interference mitigation based on the fractional Fourier transform."
    IEEE Transactions on Radar Systems (2026).

    This transform is implemented in pytorch to facilitate parallelized computations on GPUs.

    Equation references in the comments use [MA-DFRFT] for the first paper and [IM] for the second,
    matching the labels used in the README. Note that the number of evaluated fractional angles is
    called M in [IM], but is named M_angle throughout this repository to avoid a clash of notation:
    M in [MA-DFRFT] denotes the periodicity of the transform instead (M = 4 for the DFT).

    Attributes:
        alphas (np.ndarray): The M_angle evaluated fractional angles in degrees, equally spaced over
            [-180, 180). A fractional angle of alpha degrees corresponds to a fractional order of
            a = alpha / 90.
        fft_len (int): Length of the FFTs before angular downsampling, i.e. N for even N and N + 1 for
            odd N.
        evecs (torch.Tensor): The DFT eigenvectors of shape (N, N), precomputed once per instance.
    """

    def __init__(self, N, M_angle=None):
        """
        Precompute the DFT eigenvectors for signals of length N.

        Parameters:
            N (int): Length of the signals to be transformed.
            M_angle (int | None): Number of fractional angles to evaluate. Must be even, since the
                mirroring of the second half of the samples shifts them by M_angle/2, and must divide
                self.fft_len. Defaults to the full angular resolution self.fft_len.
        """
        self.N = N

        # For odd N, the eigenvalue index axis is zero-padded to length N + 1 (Sec. 4.2 of the MA-DFRFT paper):
        # the symmetry used to halve the number of FFTs requires an even number of probed sinusoids.
        self.fft_len = N if N % 2 == 0 else N + 1

        self.M_angle = self.fft_len if M_angle is None else M_angle
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        assert self.M_angle % 2 == 0, f"M_angle = {self.M_angle} must be even, otherwise the second half of the angles cannot be mirrored"
        assert self.fft_len % self.M_angle == 0, (
            f"If using EMDFrFT, M_angle = {self.M_angle} must divide {self.fft_len} (= N rounded up to an even number, N = {N}). "
            f"Either change M_angle or set USE_EMDFrFT = False")

        # all fractional angles evaluated by this transform, in degrees
        self.alphas = np.linspace(-180, 180, self.M_angle, endpoint=False)

        # precompute eigenvectors for faster execution; they form the matrix V of eq. (4) in [MA-DFRFT]
        # generate eigenvectors using method by:
        # Candan, Cagatay, M. Alper Kutay, and Haldun M. Ozaktas. "The discrete fractional Fourier transform."
        # IEEE Transactions on signal processing 48.5 (2000): 1329-1337.
        # implementation is taken and adapted from https://github.com/tunakasif/torch-frft
        # If you want to implement the fast multiangle fractional transform for some other transform than the standard DFT,
        # replace the evecs below as well as the block that implements Gamma in __call__
        self.evecs = _get_dfrft_evecs(N, approx_order=N-1, device=self.device).type(torch.complex128)

    def __call__(self, x):
        """
        Transform a signal for all M_angle fractional angles.

        Parameters:
            x (np.ndarray | torch.Tensor): Signal of length N.

        Returns:
            np.ndarray: Transformed signal of shape (M_angle, N), where row m holds the DFrFT of x at
            the fractional angle self.alphas[m].
        """
        x = torch.as_tensor(x, device=self.device)

        assert self.N == len(x), f"input signal length {len(x)} must be equal to N = {self.N} of MA-DFRFT"

        # (V^-1 x)[k] = (V^T x)[k], the signal in the DFT eigenbasis (V is real and orthogonal)
        x_dft_eigenbasis = torch.matmul(self.evecs.T, x)

        # Z[k, n] = V[n, k] * (V^-1 x)[k], eq. (4) of [MA-DFRFT] (Z_bar[p, n] in eq. (11) of [IM]).
        # Only the rows k = 0 ... N/2 are computed: by the eigenvector symmetries of Sec. 4 in
        # [MA-DFRFT], the columns they miss are recovered from the mirrored columns below.
        symmetry_idx = self.N//2 + 1
        Z_first_half = (self.evecs[:symmetry_idx] * x_dft_eigenbasis).T

        if self.N % 2 == 0:
            # implementation of Gamma in the case of the chirp-fractional definition of the standard DFRFT
            # Even-length standard DFT eigenvectors have eigenvalue indices l_se = (0, 1, ..., N-2, N)^T,
            # so the row with eigenvalue index N is folded onto index 0 (= N mod N), which turns Z_se
            # into Z_se_hat, eq. (6) of [MA-DFRFT], and makes the modulation in eq. (5) a plain FFT.
            Z_first_half[0] = Z_first_half[0] + Z_first_half[-1]
            Z_first_half[-1] = 0
        else:
            # Odd-length standard DFT eigenvectors have contiguous eigenvalue indices l_cso = (0, ..., N-1)^T;
            # append a row of zeros so the FFT length N + 1 is even, as required for halving the number of
            # FFTs (Sec. 4.2 of [MA-DFRFT]).
            row_of_zeros = torch.zeros((1, Z_first_half.shape[1]),
                              dtype=Z_first_half.dtype,
                              device=Z_first_half.device)
            Z_first_half = torch.cat([Z_first_half, row_of_zeros], dim=0)

        # Angular downsampling to M_angle < N angles by aliasing: Z[m, n] = sum_l Z_bar[m + l*M_angle, n]
        # (eq. (13) of [IM], where M_angle is written as M), which shortens the FFTs below from fft_len
        # to M_angle points.
        Z_first_half = Z_first_half.reshape(self.fft_len // self.M_angle, self.M_angle, -1)
        Z_first_half = Z_first_half.sum(dim=0)

        # column-wise FFTs evaluate eq. (5) of [MA-DFRFT] for all fractional orders at once (eq. (12) of [IM])
        X_first_half = torch.fft.fft(Z_first_half, dim=0)

        # reconstruct the second half of the columns from the first: mirroring a column comes with a
        # circular shift of the fractional orders by 2 (i.e. of the rows by M_angle/2), eq. (11)/(13) of [MA-DFRFT]
        X_second_half = torch.flip(torch.fft.fftshift(X_first_half, dim=0), dims=[1])

        if self.N % 2 == 0:
            # even-length standard DFT eigenvectors are mirrored about n -> N - n (eq. (9) of [MA-DFRFT],
            # giving eq. (13) for the transform), hence n = 0 and n = N/2 are their own mirror image
            X_second_half = X_second_half[:, 1:-1]
        else:
            # odd-length standard DFT eigenvectors are mirrored about n -> N - n - 1 (eq. (7) of [MA-DFRFT],
            # giving eq. (11) applied to the zero-padded Z), hence only n = (N - 1)/2 is its own mirror image
            X_second_half = X_second_half[:, 1:]

        # assemble full MA-DFRFT
        X = torch.cat([X_first_half, X_second_half], dim=1)

        # row m of the FFT output holds the fractional order a_M[m] = m * 4 / M_angle in [0, 4), i.e. angles
        # from 0 to 360 degrees; roll by -M_angle/2 so that row m corresponds to self.alphas[m] in
        # [-180, 180) instead
        X = torch.roll(X, shifts=-self.M_angle // 2, dims=0)

        return X.cpu().numpy()

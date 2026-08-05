from dfrft_module import _get_dfrft_evecs, dfrftmtx
import numpy as np
import torch

# use double precision for improved numerical stability for larger N
torch.set_default_dtype(torch.float64)


class MA_SEPARATE_DFRFTS:
    """
    Reference implementation of the MA-DFRFT using M_angle separate DFrFT matrices.

    Precomputes one explicit N x N DFrFT matrix per fractional angle and transforms by direct
    matrix-vector products. It returns the same result as MA_DFRFT, but without any of the
    optimizations of the ICASSP paper, and therefore exists to validate and compare against that
    implementation: it costs O(N^2) per angle instead of sharing a single set of FFTs across all
    angles, and its matrices need M_angle * N^2 complex doubles of memory.

    Attributes:
        alphas (np.ndarray): The M_angle evaluated fractional angles in degrees, equally spaced over
            [-180, 180), matching those of MA_DFRFT.
        dfrft_matrices (torch.Tensor): The DFrFT matrices of shape (M_angle, N, N).
    """

    def __init__(self, N, M_angle):
        """
        Precompute one DFrFT matrix per fractional angle.

        Parameters:
            N (int): Length of the signals to be transformed.
            M_angle (int): Number of fractional angles to evaluate.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"generating DFrFT matrices with N = {N}...")
        evecs = _get_dfrft_evecs(N, approx_order=N-1, device=self.device).type(torch.complex128)

        self.alphas = np.linspace(-180, 180, M_angle, endpoint=False)  # the same angles in degrees, as used by MA_DFRFT

        # precompute the DFrFT matrices W^a = V Lambda^a V^-1 (Sec. 2.1 of the transform paper), one per
        # fractional order, sharing the eigendecomposition; this is the naive O(N^3) approach whose
        # complexity the transform paper reduces to O(N^2 log N)
        self.dfrft_matrices = torch.zeros((M_angle, N, N), dtype=torch.complex128, device=self.device, requires_grad=False)
        for i, alpha in enumerate(self.alphas):
            self.dfrft_matrices[i] = dfrftmtx(N, alpha / 90, precomputed_evecs=evecs)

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

        X = torch.matmul(self.dfrft_matrices, x)

        return X.cpu().numpy()

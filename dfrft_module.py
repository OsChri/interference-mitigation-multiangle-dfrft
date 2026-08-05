"""
Single-angle DFrFT eigenvectors and matrices.

Adapted, with modifications, from https://github.com/tunakasif/torch-frft, which implements the
method of C. Candan, M. A. Kutay and H. M. Ozaktas, "The discrete fractional Fourier transform,"
IEEE Transactions on Signal Processing, vol. 48, no. 5, pp. 1329-1337, 2000.

MIT License

Copyright (c) 2023 Tuna Alikaşifoğlu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from math import ceil
import torch


def _get_dfrft_evecs(
    N: int,
    *,
    approx_order: int = 2,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Generate DFT eigenvectors approximating the continuous Fourier transform's eigenfunctions.

    Follows Candan, Kutay & Ozaktas, "The discrete fractional Fourier transform", IEEE Transactions on
    Signal Processing 48.5 (2000): the eigenvectors are obtained from a matrix that commutes with the
    DFT matrix, namely a Hamiltonian discretizing the harmonic oscillator, whose eigenvectors therefore
    approximate the Hermite-Gaussian functions. Its odd-even decomposition splits the eigendecomposition
    into two smaller ones.

    Parameters:
        N (int): Length of the signals to be transformed.
        approx_order (int): Order of the finite-difference approximation of the second derivative in
            the Hamiltonian. Higher orders approximate the continuous eigenfunctions more closely.
        device (torch.device): Device the eigenvectors are created on.

    Returns:
        torch.Tensor: Eigenvectors of shape (N, N), whose column k belongs to the eigenvalue index
        given by _dfrft_index.
    """
    if N < 1 or approx_order < 2:
        raise ValueError("Necessary conditions for integers: N > 1 and approx_order >= 2.")

    S = _create_hamiltonian(N, approx_order=approx_order, device=device)
    P = _create_odd_even_decomp_matrix(N, device=device)

    CS = torch.einsum("ij,jk,lk->il", P, S, P)
    C2 = CS[: N // 2 + 1, : N // 2 + 1]
    S2 = CS[N // 2 + 1 :, N // 2 + 1 :]

    _, VC = torch.linalg.eigh(C2)  # ascending order
    _, VS = torch.linalg.eigh(S2)  # ascending order

    N0, N1 = ceil(N / 2 - 1), N // 2 + 1
    qvc = torch.cat((VC, torch.zeros((N0, N1), device=device)))
    qvs = torch.cat((torch.zeros((N1, N0), device=device), VS))

    SC2 = torch.matmul(P, qvc).flip(-1)  # descending order
    SS2 = torch.matmul(P, qvs).flip(-1)  # descending order

    if N % 2 == 0:
        evecs = torch.zeros(N, N + 1, device=device, dtype=torch.float64)
        SS2_new = torch.hstack(
            (SS2, torch.zeros((SS2.size(0), 1), dtype=SS2.dtype, device=SS2.device))
        )
        evecs[:, : N + 1 : 2] = SC2
        evecs[:, 1:N:2] = SS2_new
        evecs = torch.hstack((evecs[:, : N - 1], evecs[:, -1].unsqueeze(-1)))
    else:
        evecs = torch.zeros(N, N, device=device, dtype=torch.float64)
        evecs[:, : N + 1 : 2] = SC2
        evecs[:, 1:N:2] = SS2

    return torch.fft.fftshift(evecs, axis=0)


def _dfrft_index(N: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    Eigenvalue index vector of the DFT eigenvectors, denoted l in the MA-DFRFT paper.

    The eigenvalues of the DFT matrix are the fourth roots of unity, whose multiplicities depend on N,
    so the index of the k-th eigenvector is k for odd N, whereas for even N the index N-1 is skipped in
    favour of N.

    Parameters:
        N (int): Length of the signals to be transformed.
        device (torch.device): Device the index vector is created on.

    Returns:
        torch.Tensor: Index vector of length N.
    """
    if N < 1:
        raise ValueError("N must be positive integer.")
    # implements l_cso = (0, 1, ..., N-1)^T for odd N and l_se = (0, 1, ..., N-2, N)^T for even N,
    # as defined in Sec. 2.1 of the transform paper (the multiplicities of the DFT eigenvalues in its
    # Tab. 1 force the index N - 1 to be skipped in favour of N for even N)
    shift = 1 - (N % 2)  # 1 if N is even, 0 if N is odd
    last_entry = torch.tensor(N - 1 + shift, device=device)
    return torch.cat(
        (
            torch.arange(0, N - 1, dtype=torch.float64, device=device),
            last_entry.unsqueeze(-1),
        )
    )


def _circulant(vector: torch.Tensor) -> torch.Tensor:
    """
    Generate a circulant matrix based on the input vector.

    Parameters:
        vector (torch.Tensor): 1-dimensional PyTorch tensor representing
        the first row of the circulant matrix.

    Returns:
        torch.Tensor: The resulting circulant matrix.

    Example:
        >>> circulant(torch.tensor([1, 2, 3]))
        tensor([[1, 3, 2],
                [2, 1, 3],
                [3, 2, 1]])
    """
    vector = vector.flatten()
    size = vector.size(-1)
    idx = torch.arange(size, device=vector.device)
    indices = torch.remainder(idx[:, None] - idx, size)
    return vector[indices]


def _conv1d_full(vector: torch.Tensor, kernel1d: torch.Tensor) -> torch.Tensor:
    """
    Perform full 1-dimensional convolution on 1-dimensional input tensor and kernel.

    Parameters:
        input (torch.Tensor): Input 1-dimensional tensor.
        kernel (torch.Tensor): Convolution kernel (also 1-dimensional).

    Returns:
        torch.Tensor: Resulting 1-dimensional convolution with full padding.

    Example:
        >>> conv1d_full(torch.tensor([1, 2, 3, 4]), torch.tensor([1, -1, 2]))
        tensor([1, 1, 3, 5, 2, 8])
    """
    padding_size = kernel1d.size(0) - 1
    padded_input = torch.nn.functional.pad(
        vector, (padding_size, padding_size), mode="constant", value=0
    )
    conv_output = torch.conv1d(padded_input.view(1, 1, -1), kernel1d.view(1, 1, -1).flip(-1))
    return conv_output.reshape(-1)


def _create_hamiltonian(
    N: int,
    *,
    approx_order: int = 2,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Build the matrix commuting with the DFT matrix whose eigenvectors are used as DFT eigenvectors.

    It discretizes the harmonic oscillator Hamiltonian by adding a finite-difference approximation of
    the second derivative to its own DFT, the latter representing the multiplication by a parabola.

    Parameters:
        N (int): Length of the signals to be transformed.
        approx_order (int): Order of the finite-difference approximation of the second derivative.
        device (torch.device): Device the matrix is created on.

    Returns:
        torch.Tensor: Commuting matrix of shape (N, N).
    """
    if N < 1 or approx_order < 2:
        raise ValueError("Necessary conditions for integers: N > 1 and approx_order >= 2.")

    order = approx_order // 2
    dum0 = torch.tensor([1.0, -2.0, 1.0], device=device, dtype=torch.float64)
    dum = dum0.clone()
    s = torch.zeros(1, device=device)

    for k in range(1, order + 1):
        numerators = torch.repeat_interleave(torch.arange(0, k, device=device), 2)
        numerators[0] = 1
        numerators[1] = 1
        denoms = torch.arange(1, 2*k+1, device=device)

        coefficient = (
            2
            * (-1) ** (k - 1)
            # * torch.prod(torch.arange(1, k, device=device)) ** 2
            # / torch.prod(torch.arange(1, 2 * k + 1, device=device))
            * torch.prod(numerators/denoms)  # adapted for higher numerical stability
        )
        s = (
            coefficient
            * torch.cat(
                (
                    torch.zeros(1, device=device),
                    dum[k + 1 : 2 * k + 1],
                    torch.zeros(N - 1 - 2 * k, device=device),
                    dum[:k],
                )
            )
            + s
        )
        dum = _conv1d_full(dum, dum0)

    return _circulant(s) + torch.diag(torch.real(torch.fft.fft(s)))


def _create_odd_even_decomp_matrix(
    N: int, *, device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    """
    Build the orthonormal matrix that splits a signal into its even and odd symmetric part.

    Applying it to the commuting matrix of _create_hamiltonian block-diagonalizes it, so that its
    eigendecomposition reduces to two eigendecompositions of roughly half the size.

    Parameters:
        N (int): Length of the signals to be transformed.
        device (torch.device): Device the matrix is created on.

    Returns:
        torch.Tensor: Decomposition matrix of shape (N, N).
    """
    if N < 1:
        raise ValueError("N must be positive integer.")

    x1 = torch.ones(1 + N // 2, dtype=torch.float64, device=device)
    x2 = -torch.ones(N - N // 2 - 1, dtype=torch.float64, device=device)
    diagonal = torch.diag(torch.cat((x1, x2)))
    anti = torch.diag(torch.ones(N - 1, device=device), -1).rot90()
    P = (diagonal + anti) / torch.sqrt(torch.tensor(2.0))

    P[0, 0] = 1
    if N % 2 == 0:
        P[N // 2, N // 2] = 1
    return P


def dfrftmtx(
    N: int,
    a: float | torch.Tensor,
    *,
    approx_order: int = 2,
    device: torch.device = torch.device("cpu"),
    precomputed_evecs=None,
) -> torch.Tensor:
    """
    Build the DFrFT matrix of a single fractional order.

    The matrix is the DFT matrix raised to the power a, computed by raising the DFT's eigenvalues to
    that power while keeping its eigenvectors.

    Parameters:
        N (int): Length of the signals to be transformed.
        a (float | torch.Tensor): Fractional order, where a = 1 gives the ordinary DFT and the
            transform is periodic in a with period 4. It relates to the fractional angle in degrees
            used throughout this repository as a = angle_degrees / 90.
        approx_order (int): Order of the finite-difference approximation used for the eigenvectors.
            Ignored if precomputed_evecs is given.
        device (torch.device): Device the matrix is created on.
        precomputed_evecs (torch.Tensor | None): DFT eigenvectors of shape (N, N), so that the
            eigendecomposition is not repeated for every fractional order.

    Returns:
        torch.Tensor: DFrFT matrix of shape (N, N).
    """
    if N < 1 or approx_order < 2:
        raise ValueError("Necessary conditions for integers: N > 1 and approx_order >= 2.")

    if precomputed_evecs is None:
        evecs = _get_dfrft_evecs(N, approx_order=approx_order, device=device).type(torch.complex128)
    else:
        evecs = precomputed_evecs

    idx = _dfrft_index(N, device=device)

    # W^a = V Lambda^a V^-1 (Sec. 2.1 of the transform paper) with Lambda = diag(omega_4^l): the
    # eigenvalues of the DFT are e^(-j pi/2 l[k]), so raising them to the power a multiplies the
    # argument by a, while the eigenvectors V are kept
    evals = torch.exp(-1j * a * (torch.pi / 2) * idx).type(torch.complex128)
    dfrft_matrix = torch.einsum("ij,j,kj->ik", evecs, evals, evecs)
    return dfrft_matrix
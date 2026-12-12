"""Función de estrés de (P), su gradiente y las matrices A y B de la mayorización.

z = (x, y) en R^{2n}. Ecuaciones del documento: sigma (1); A y B^t (8); gradiente (10).
"""
import numpy as np

TOL_COINCIDE = 1e-12   # si dos nodos están a menos de esto, B_ij = 0


def distancias(x, y):
    """Matriz de distancias ||p_i - p_j||_2 del dibujo (x, y)."""
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    return np.hypot(dx, dy)


def sigma(x, y, d, w):
    """Estrés sigma(x, y) = sum_{i<j} w_ij (||p_i - p_j|| - d_ij)^2, ec. (1)."""
    dist = distancias(x, y)
    iu = np.triu_indices(len(x), 1)
    return float(np.sum(w[iu] * (dist[iu] - d[iu]) ** 2))


def matriz_A(w):
    """Laplaciano ponderado A: A_ij = -w_ij (i != j), A_ii = sum_l w_il, ec. (8)."""
    A = -w.copy()
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(A, -A.sum(axis=1))
    return A


def matriz_B(x, y, d, w):
    """B(z), ec. (8): B_ij = -w_ij d_ij / ||p_i - p_j|| (i != j), B_ii = -sum_l B_il.

    Si dos nodos coinciden (distancia < 1e-12), B_ij = 0.
    """
    dist = distancias(x, y)
    B = np.zeros_like(dist)
    ok = dist >= TOL_COINCIDE
    np.fill_diagonal(ok, False)
    B[ok] = -w[ok] * d[ok] / dist[ok]
    np.fill_diagonal(B, -B.sum(axis=1))
    return B


def gradiente(x, y, d, w, A=None):
    """Gradiente de sigma, ec. (10): grad_x = 2 (A - B(z)) x, grad_y = 2 (A - B(z)) y.

    Equivale a sum_j 2 w_ij (1 - d_ij / ||p_i - p_j||)(p_i - p_j). Devuelve (gx, gy).
    """
    if A is None:
        A = matriz_A(w)
    M = A - matriz_B(x, y, d, w)
    return 2.0 * M @ x, 2.0 * M @ y


def gradiente_z(z, d, w, A=None):
    """Gradiente de sigma (10) respecto a z = (x, y), como vector de R^{2n}."""
    n = len(z) // 2
    gx, gy = gradiente(z[:n], z[n:], d, w, A)
    return np.concatenate([gx, gy])


def hessiana_numerica(z, d, w, h=1e-6):
    """Hessiana de sigma por diferencias centrales del gradiente analítico, simetrizada."""
    A = matriz_A(w)
    N = len(z)
    Hs = np.empty((N, N))
    for j in range(N):
        e = np.zeros(N)
        e[j] = h
        Hs[:, j] = (gradiente_z(z + e, d, w, A) - gradiente_z(z - e, d, w, A)) / (2 * h)
    return 0.5 * (Hs + Hs.T)

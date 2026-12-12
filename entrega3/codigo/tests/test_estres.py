"""Gradiente de sigma y matriz A."""
import numpy as np
import pytest

from ipsep import estres, instancias

SEMILLA = 2026


@pytest.mark.parametrize("fabrica", [instancias.receta, instancias.jupyter_server])
def test_gradiente_diferencias_finitas(fabrica):
    inst = fabrica()
    rng = np.random.default_rng(SEMILLA)
    z = rng.uniform(0, inst.W, 2 * inst.n)
    g = estres.gradiente_z(z, inst.d, inst.w)
    h = 1e-6
    n = inst.n
    fd = np.empty_like(z)
    for j in range(len(z)):
        e = np.zeros_like(z)
        e[j] = h
        fp = estres.sigma((z + e)[:n], (z + e)[n:], inst.d, inst.w)
        fm = estres.sigma((z - e)[:n], (z - e)[n:], inst.d, inst.w)
        fd[j] = (fp - fm) / (2 * h)
    assert np.max(np.abs(g - fd)) <= 1e-6 * max(1.0, np.max(np.abs(g)))


@pytest.mark.parametrize("fabrica", [instancias.receta, instancias.jupyter_server])
def test_A_simetrica_filas_cero(fabrica):
    inst = fabrica()
    A = estres.matriz_A(inst.w)
    assert np.allclose(A, A.T)
    assert np.allclose(A.sum(axis=1), 0.0)
    assert np.min(np.linalg.eigvalsh(A)) > -1e-12   # semidefinida positiva


def test_B_filas_cero_y_coincidencia():
    inst = instancias.receta()
    rng = np.random.default_rng(SEMILLA)
    x, y = rng.uniform(0, 10, inst.n), rng.uniform(0, 10, inst.n)
    x[1], y[1] = x[0], y[0]                  # dos nodos coinciden
    B = estres.matriz_B(x, y, inst.d, inst.w)
    assert np.all(np.isfinite(B))
    assert B[0, 1] == 0.0
    assert np.allclose(B.sum(axis=1), 0.0)


def test_sigma_forma_cuadratica():
    """sigma = const + x'Ax + y'Ay - 2(x'Bx + y'By) en el propio punto (F^t = sigma, ec. (5))."""
    inst = instancias.receta()
    rng = np.random.default_rng(SEMILLA)
    x, y = rng.uniform(0, 10, inst.n), rng.uniform(0, 10, inst.n)
    A, B = estres.matriz_A(inst.w), estres.matriz_B(x, y, inst.d, inst.w)
    iu = np.triu_indices(inst.n, 1)
    const = np.sum(inst.w[iu] * inst.d[iu] ** 2)
    val = const + x @ A @ x + y @ A @ y - 2 * (x @ B @ x + y @ B @ y)
    assert np.isclose(val, estres.sigma(x, y, inst.d, inst.w))


def test_hessiana_simetrica():
    inst = instancias.receta()
    rng = np.random.default_rng(SEMILLA)
    z = rng.uniform(0, 10, 2 * inst.n)
    Hs = estres.hessiana_numerica(z, inst.d, inst.w)
    assert np.allclose(Hs, Hs.T)

"""Supuestos de las instancias."""
import numpy as np
import pytest

from ipsep import instancias


@pytest.mark.parametrize("lienzo", ["holgado", "ajustado"])
@pytest.mark.parametrize("fabrica", [instancias.receta, instancias.jupyter_server])
def test_supuestos(fabrica, lienzo):
    inst = fabrica(lienzo=lienzo)
    res = instancias.verificar_supuestos(inst)
    assert all(res.values())
    assert inst.H >= inst.k * inst.g


def test_receta_valores():
    inst = instancias.receta()
    assert (inst.n, inst.m, inst.k, inst.D) == (10, 10, 5, 5)
    assert inst.W == inst.H == 2 * max(inst.L * inst.D, inst.k * inst.g) == 10.0
    assert instancias.receta(lienzo="ajustado").H == 5.0


def test_jupyter_server_valores():
    # Valores esperados; pueden variar con las versiones instaladas.
    inst = instancias.jupyter_server()
    assert (inst.n, inst.m, inst.k, inst.D) == (49, 76, 7, 7)


def test_distancias_y_pesos():
    inst = instancias.receta()
    assert np.allclose(inst.d, inst.d.T)
    fuera = ~np.eye(inst.n, dtype=bool)
    assert np.all(inst.d[fuera] >= inst.L)
    assert np.allclose(inst.w[fuera], inst.d[fuera] ** -2)
    i, j = inst.nodos.index("harina"), inst.nodos.index("servir")
    assert inst.delta[i, j] == 5


def test_ell_respeta_aristas():
    inst = instancias.jupyter_server()
    for u, v in inst.aristas:
        assert inst.ell[u] >= inst.ell[v] + 1

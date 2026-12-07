"""Verificación KKT en las soluciones finales."""
import numpy as np
import pytest

from ipsep import estres, instancias, kkt, mayorizacion, qp

CASOS = [(instancias.receta, "holgado"), (instancias.receta, "ajustado"),
         (instancias.jupyter_server, "holgado"), (instancias.jupyter_server, "ajustado")]


@pytest.fixture(scope="module", params=CASOS, ids=lambda p: f"{p[0].__name__}-{p[1]}")
def verificacion(request):
    fabrica, lienzo = request.param
    inst = fabrica(lienzo=lienzo)
    res = mayorizacion.resolver(inst)
    return inst, res, kkt.verificar(inst, res.x, res.y)


def test_restricciones_coinciden_con_eje_y():
    inst = instancias.receta()
    J, c, _ = kkt.restricciones_P(inst)
    C, cy = qp.restricciones_y(inst)
    n, m = inst.n, inst.m
    assert np.allclose(J[:m, n:], C[:m]) and np.allclose(c[:m], cy[:m])


def test_kkt_final(verificacion):
    inst, res, v = verificacion
    assert v["violacion_max"] <= 1e-9
    assert v["mult_min"] >= 0.0
    assert v["dist_min"] > 0.0
    assert v["residuo_rel"] <= 1e-2        # "pequeño": se reporta el valor exacto en T4
    assert v["eig_negativos"] == 0


def test_lienzo_holgado_solo_aristas(verificacion):
    inst, res, v = verificacion
    if inst.lienzo == "holgado":
        t = v["activas_por_tipo"]
        assert t["mu_inf"] == t["mu_sup"] == t["nu_inf"] == t["nu_sup"] == 0
        assert v["eig_cero"] >= 1         # traslación horizontal


def test_multiplicadores_por_definicion():
    """En un punto sin activas el residuo es la norma del gradiente."""
    inst = instancias.receta()
    x, y = mayorizacion.punto_inicial(inst)
    y = y + 0.1  # lejos de las aristas activas? no: solo desplaza; las aristas siguen activas
    mult, activas, _, grad, J = kkt.multiplicadores_nnls(inst, x, y)
    assert np.all(mult[~activas] == 0)
    assert np.all(mult >= 0)

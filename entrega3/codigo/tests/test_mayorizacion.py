"""Bucle externo: el estrés no aumenta, el dibujo final es factible y el QP del eje y coincide con SLSQP."""
import numpy as np
import pytest

from ipsep import estres, instancias, mayorizacion, qp
from tests.test_qp import slsqp_y

CASOS = [(instancias.receta, "holgado"), (instancias.receta, "ajustado"),
         (instancias.jupyter_server, "holgado"), (instancias.jupyter_server, "ajustado")]


@pytest.fixture(scope="module", params=CASOS, ids=lambda p: f"{p[0].__name__}-{p[1]}")
def corrida(request):
    fabrica, lienzo = request.param
    inst = fabrica(lienzo=lienzo)
    return inst, mayorizacion.resolver(inst)


def test_punto_inicial_factible_y_distinto():
    for fabrica in (instancias.receta, instancias.jupyter_server):
        for lienzo in ("holgado", "ajustado"):
            inst = fabrica(lienzo=lienzo)
            x, y = mayorizacion.punto_inicial(inst)
            C, c = qp.restricciones_y(inst)
            assert np.all(C @ y <= c + 1e-12)
            assert np.all((x > 0) & (x < inst.W))
            assert estres.distancias(x, y)[~np.eye(inst.n, dtype=bool)].min() > 0


def test_estres_no_aumenta(corrida):
    inst, res = corrida
    s = np.array(res.historial["sigma"])
    assert np.all(s[1:] <= s[:-1] * (1 + 1e-12))
    assert res.estado == "convergió"
    assert not any(res.historial["tope_y"])
    # El tope del eje x (1000) se registra si se alcanza. En el lienzo holgado
    # (resultados principales) no debe ocurrir; en el ajustado ocurre con jupyter-server.
    if inst.lienzo == "holgado":
        assert not any(res.historial["tope_x"])


def test_dibujo_final_factible(corrida):
    inst, res = corrida
    C, c = qp.restricciones_y(inst)
    viol_y = np.max(C @ res.y - c)
    viol_x = max(-res.x.min(), res.x.max() - inst.W)
    assert max(viol_y, viol_x) <= 1e-9


def test_todos_los_qp_y_coinciden_con_slsqp():
    """En la receta, cada QP del eje y coincide con SLSQP (diferencia relativa <= 1e-6)."""
    inst = instancias.receta()
    res = mayorizacion.resolver(inst)
    A = estres.matriz_A(inst.w)
    C, c = qp.restricciones_y(inst)
    hx, hy = res.historial["x"], res.historial["y"]
    for k in range(len(hx) - 1):
        b_y = estres.matriz_B(hx[k], hy[k], inst.d, inst.w) @ hy[k]
        r = slsqp_y(A, b_y, hy[k], C, c)
        f_as, f_sl = qp.objetivo(hy[k + 1], A, b_y), qp.objetivo(r.x, A, b_y)
        assert abs(f_as - f_sl) <= 1e-6 * abs(f_sl), k


def test_sin_restricciones_desciende():
    inst = instancias.receta()
    res = mayorizacion.resolver_sin_restricciones(inst)
    s = np.array(res.historial["sigma"])
    assert np.all(s[1:] <= s[:-1] * (1 + 1e-12))
    assert res.sigma <= mayorizacion.resolver(inst).sigma + 1e-9

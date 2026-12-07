"""Pasos 5 y 6 (prueba obligatoria 3): QP de cada eje en la receta.

Factibilidad y KKT del subproblema; el QP del eje y coincide con SLSQP.
Los vectores b se toman de dibujos con y por pisos (factibles) y x al azar (semilla fija).
"""
import numpy as np
import pytest
from scipy.optimize import minimize

from ipsep import estres, instancias, qp

SEMILLA = 2026


def dibujos(inst, cuantos=5):
    """Dibujos de prueba: y por pisos centrados (factible) y x uniforme en [0, W]."""
    rng = np.random.default_rng(SEMILLA)
    y = inst.g * inst.ell + (inst.H - inst.k * inst.g) / 2
    return [(rng.uniform(0, inst.W, inst.n), y.copy()) for _ in range(cuantos)]


@pytest.fixture(params=["holgado", "ajustado"])
def receta(request):
    return instancias.receta(lienzo=request.param)


def test_qp_eje_x(receta):
    inst = receta
    A = estres.matriz_A(inst.w)
    for x0, y0 in dibujos(inst):
        b_x = estres.matriz_B(x0, y0, inst.d, inst.w) @ x0
        res = qp.qp_eje_x(A, b_x, x0, inst.W)
        x = res.v
        assert not res.tope
        assert np.all(x >= 0) and np.all(x <= inst.W)
        grad = A @ x - b_x
        # KKT con cotas: gradiente proyectado nulo
        assert np.max(np.abs(qp.gradiente_proyectado(x, grad, inst.W))) <= qp.TOL_X
        assert qp.objetivo(x, A, b_x) <= qp.objetivo(x0, A, b_x) + 1e-12


def kkt_y(A, b_y, res, C, c):
    """Violación, residuo de estacionariedad, multiplicador mínimo y complementariedad."""
    y, lam = res.v, res.multiplicadores
    holgura = c - C @ y
    return (max(0.0, -holgura.min()),
            np.max(np.abs(A @ y - b_y + C.T @ lam)),
            lam.min(),
            np.max(np.abs(lam * holgura)))


def slsqp_y(A, b_y, y0, C, c):
    """Control: el mismo QP con scipy.optimize.minimize(method='SLSQP')."""
    r = minimize(lambda v: qp.objetivo(v, A, b_y), y0, jac=lambda v: A @ v - b_y,
                 method="SLSQP",
                 constraints=[{"type": "ineq", "fun": lambda v: c - C @ v, "jac": lambda v: -C}],
                 options={"ftol": 1e-14, "maxiter": 1000})
    return r


def test_qp_eje_y_kkt_y_slsqp(receta):
    inst = receta
    A = estres.matriz_A(inst.w)
    C, c = qp.restricciones_y(inst)
    for x0, y0 in dibujos(inst):
        b_y = estres.matriz_B(x0, y0, inst.d, inst.w) @ y0
        res = qp.qp_eje_y(A, b_y, y0, C, c)
        assert not res.tope
        viol, resid, lam_min, compl = kkt_y(A, b_y, res, C, c)
        assert viol <= 1e-9
        assert resid <= 1e-8
        assert lam_min >= -1e-10
        assert compl <= 1e-8
        r = slsqp_y(A, b_y, y0, C, c)
        f_as, f_sl = qp.objetivo(res.v, A, b_y), qp.objetivo(r.x, A, b_y)
        assert abs(f_as - f_sl) <= 1e-6 * abs(f_sl)


def test_qp_eje_y_arranque_en_caliente():
    """Arrancar desde la solución y el conjunto de trabajo finales termina de inmediato."""
    inst = instancias.receta()
    A = estres.matriz_A(inst.w)
    C, c = qp.restricciones_y(inst)
    x0, y0 = dibujos(inst, 1)[0]
    b_y = estres.matriz_B(x0, y0, inst.d, inst.w) @ y0
    res = qp.qp_eje_y(A, b_y, y0, C, c)
    res2 = qp.qp_eje_y(A, b_y, res.v, C, c, trabajo=res.trabajo)
    assert res2.iteraciones == 1
    assert np.allclose(res2.v, res.v)

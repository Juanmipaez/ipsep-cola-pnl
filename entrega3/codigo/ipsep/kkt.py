"""Verificación de factibilidad y de las condiciones KKT de (P) en un dibujo.

Restricciones de (P), ecs. (2)–(4), en z = (x, y), todas como J z - c <= 0, en este orden:
  aristas  y_v - y_u + g <= 0      (m)  multiplicadores lam
  paredes  -x_i <= 0, x_i - W <= 0 (2n) mu_inf, mu_sup
  piso/techo -y_i <= 0, y_i - H <= 0 (2n) nu_inf, nu_sup
Lagrangiano sigma + mult' (J z - c), mult >= 0 (convención de la Entrega 2).
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import nnls

from . import estres

TOL_ACTIVA = 1e-6        # holgura de activas
TOL_MULT_POSITIVO = 1e-8 # activas con lam > esto definen Z
TOL_CERO_EIG = 1e-6      # valor propio ~ 0
H_DIF = 1e-6             # paso de las diferencias centrales


def restricciones_P(inst):
    """Matriz J (m+4n x 2n), vector c y tipo de cada restricción de (P), ecs. (2)–(4)."""
    n, m = inst.n, inst.m
    J = np.zeros((m + 4 * n, 2 * n))
    c = np.zeros(m + 4 * n)
    for e, (u, v) in enumerate(inst.aristas):
        J[e, n + v], J[e, n + u], c[e] = 1.0, -1.0, -inst.g
    I = np.eye(n)
    J[m:m + n, :n] = -I                       # mu_inf: -x_i <= 0
    J[m + n:m + 2 * n, :n] = I                # mu_sup: x_i <= W
    c[m + n:m + 2 * n] = inst.W
    J[m + 2 * n:m + 3 * n, n:] = -I           # nu_inf: -y_i <= 0
    J[m + 3 * n:, n:] = I                     # nu_sup: y_i <= H
    c[m + 3 * n:] = inst.H
    tipos = np.array(["lam"] * m + ["mu_inf"] * n + ["mu_sup"] * n
                     + ["nu_inf"] * n + ["nu_sup"] * n)
    return J, c, tipos


def multiplicadores_nnls(inst, x, y, tol_activa=TOL_ACTIVA, A=None):
    """Activas (holgura <= tol) y multiplicadores por NNLS (12): min_{mult>=0} ||J_act' mult + grad sigma||_2.

    Las inactivas tienen multiplicador 0. Devuelve (mult, activas, holgura, grad, J).
    """
    J, c, _ = restricciones_P(inst)
    z = np.concatenate([x, y])
    holgura = c - J @ z
    activas = holgura <= tol_activa
    grad = estres.gradiente_z(z, inst.d, inst.w, A)
    mult = np.zeros(len(c))
    if activas.any():
        mult[activas] = nnls(J[activas].T, -grad)[0]
    return mult, activas, holgura, grad, J


def residuo_estacionariedad(inst, x, y, A=None):
    """Residuo de estacionariedad ||r||_inf de (12), con la regla de activas (holgura <= TOL_ACTIVA)."""
    mult, activas, _, grad, J = multiplicadores_nnls(inst, x, y, A=A)
    return float(np.max(np.abs(grad + J.T @ mult)))


def residuo_por_iteracion(inst, historial):
    """Residuo de estacionariedad de cada iterado del historial (para la gráfica F4)."""
    A = estres.matriz_A(inst.w)
    return [residuo_estacionariedad(inst, x, y, A) for x, y in zip(historial["x"], historial["y"])]


def verificar(inst, x, y):
    """Verificación completa en el dibujo (x, y): factibilidad (2)–(4), KKT con (12), LICQ y
    segundo orden (sección 5 del documento). Devuelve un diccionario."""
    n, m = inst.n, inst.m
    mult, activas, holgura, grad, J = multiplicadores_nnls(inst, x, y)
    _, _, tipos = restricciones_P(inst)
    z = np.concatenate([x, y])

    resid = grad + J.T @ mult
    norma_grad = np.max(np.abs(grad))
    J_act = J[activas]
    n_act = int(activas.sum())
    rango = int(np.linalg.matrix_rank(J_act)) if n_act else 0

    # Segundo orden: Z'∇²σ Z, Z base del espacio nulo de las activas con mult > 1e-8
    Hs = estres.hessiana_numerica(z, inst.d, inst.w, h=H_DIF)
    fuertes = activas & (mult > TOL_MULT_POSITIVO)
    Z = null_space(J[fuertes]) if fuertes.any() else np.eye(2 * n)
    eig = np.linalg.eigvalsh(Z.T @ Hs @ Z) if Z.shape[1] else np.array([])

    dist = estres.distancias(x, y)[~np.eye(n, dtype=bool)]
    return {
        "violacion_max": float(max(0.0, -holgura.min())),
        "n_activas": n_act,
        "activas_por_tipo": {t: int(np.sum(activas & (tipos == t)))
                             for t in ("lam", "mu_inf", "mu_sup", "nu_inf", "nu_sup")},
        "residuo_abs": float(np.max(np.abs(resid))),
        "residuo_rel": float(np.max(np.abs(resid)) / norma_grad) if norma_grad > 0 else 0.0,
        "norma_grad": float(norma_grad),
        "mult_min": float(mult[activas].min()) if n_act else 0.0,
        "complementariedad_max": float(np.max(np.abs(mult * holgura))),
        "dist_min": float(dist.min()),
        "rango": rango,
        "licq": rango == n_act,
        "dim_Z": int(Z.shape[1]),
        "eig_min": float(eig.min()) if eig.size else float("nan"),
        "eig_cero": int(np.sum(np.abs(eig) <= TOL_CERO_EIG)),
        "eig_negativos": int(np.sum(eig < -TOL_CERO_EIG)),
        # multiplicadores y holguras separados por tipo (notación del documento)
        "lam": mult[:m], "mu_inf": mult[m:m + n], "mu_sup": mult[m + n:m + 2 * n],
        "nu_inf": mult[m + 2 * n:m + 3 * n], "nu_sup": mult[m + 3 * n:],
        "holgura_aristas": holgura[:m],
        "activas": activas,
    }

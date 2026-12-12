"""Regenera TODAS las figuras (F2-F7), animaciones (A1-A2) y tablas (T1-T9).

Uso (desde codigo/):  python scripts/correr_todo.py
Los resultados quedan en resultados/{figuras,animaciones,tablas}. Nada se edita a mano.
"""
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ipsep import graficas as gr  # noqa: E402
from ipsep import instancias, kkt, mayorizacion as my  # noqa: E402

FABRICAS = {"receta": instancias.receta, "jupyter-server": instancias.jupyter_server}


def corrida_principal(fabrica):
    """Instancia con lienzo holgado, g = L, punto inicial por pisos, solución y verificación."""
    inst = fabrica()
    instancias.verificar_supuestos(inst)
    x0, y0 = my.punto_inicial(inst)
    res = my.resolver(inst, x0, y0)
    return inst, x0, y0, res, kkt.verificar(inst, res.x, res.y)


def main():
    print(f"Python {platform.python_version()} · {platform.processor() or platform.machine()}")
    P = {nombre: corrida_principal(f) for nombre, f in FABRICAS.items()}

    # ---------------- T1: instancias y parámetros ----------------
    filas = [[nom, i.n, i.m, i.k, i.D, i.L, i.g, i.W, i.H] for nom, (i, *_) in P.items()]
    gr.guardar_tabla("T1_instancias", ["instancia", "n", "m", "k", "D", "L", "g", "W", "H"], filas,
                     ["Instancia", "$n$", "$m$", "$k$", "$D$", "$L$", "$g$", "$W$", "$H$"],
                     [[f[0]] + f[1:5] + [f"{v:g}" for v in f[5:]] for f in filas], "lrrrrrrrr")

    # ---------------- T2: resultados ----------------
    filas, tex = [], []
    for nom, (i, x0, y0, r, v) in P.items():
        h = r.historial
        fila = [nom, h["sigma"][0], r.sigma, r.iteraciones, sum(h["it_x"]), sum(h["it_y"]),
                r.tiempo, r.estado, sum(h["tope_x"]), sum(h["tope_y"])]
        filas.append(fila)
        tex.append([nom, gr.num(fila[1]), gr.num(fila[2]), fila[3], fila[4], fila[5],
                    gr.num(fila[6], 3), fila[7]])
    gr.guardar_tabla("T2_resultados",
                     ["instancia", "sigma0", "sigma_final", "iter_externas", "iter_x", "iter_y",
                      "tiempo_s", "estado", "topes_x", "topes_y"], filas,
                     ["Instancia", r"$\sigma^0$", r"$\sigma^\ast$", "Externas", "Internas $x$",
                      "Internas $y$", "Tiempo (s)", "Estado"], tex, "lrrrrrrl")

    # ---------------- T3: variables de la receta (+ CSV de jupyter-server) ----------------
    i, _, _, r, _ = P["receta"]
    filas = [[n, r.x[j], r.y[j]] for j, n in enumerate(i.nodos)]
    gr.guardar_tabla("T3_variables_receta", ["nodo", "x", "y"], filas,
                     ["Nodo $i$", "$x_i$", "$y_i$"],
                     [[n, gr.num(x), gr.num(y)] for n, x, y in filas], "lrr")
    i, _, _, r, _ = P["jupyter-server"]
    gr.guardar_tabla("posiciones_jupyter_server", ["nodo", "x", "y"],
                     [[n, r.x[j], r.y[j]] for j, n in enumerate(i.nodos)], ["Nodo", "$x$", "$y$"],
                     [], "lrr")
    (gr.TABLAS / "posiciones_jupyter_server.tex").unlink()   # solo CSV

    # ---------------- T4: verificación KKT ----------------
    medidas = [
        ("violacion_max", "Violación máxima", lambda v: gr.sci(v["violacion_max"])),
        ("activas_aristas", "Activas: aristas", lambda v: v["activas_por_tipo"]["lam"]),
        ("activas_paredes", r"Activas: paredes ($\mu_i^\pm$)",
         lambda v: v["activas_por_tipo"]["mu_inf"] + v["activas_por_tipo"]["mu_sup"]),
        ("activas_piso_techo", r"Activas: piso y techo ($\nu_i^\pm$)",
         lambda v: v["activas_por_tipo"]["nu_inf"] + v["activas_por_tipo"]["nu_sup"]),
        ("rango", r"Rango de $J_{\text{act}}$", lambda v: v["rango"]),
        ("licq", "LICQ", lambda v: "sí" if v["licq"] else "no"),
        ("norma_grad", r"$\lVert\nabla\sigma\rVert_\infty$", lambda v: gr.num(v["norma_grad"])),
        ("residuo_abs", "Residuo de estacionariedad", lambda v: gr.sci(v["residuo_abs"])),
        ("residuo_rel", "Residuo relativo", lambda v: gr.sci(v["residuo_rel"])),
        ("mult_min", "Multiplicador mínimo", lambda v: gr.sci(v["mult_min"])),
        ("complementariedad_max", "Complementariedad máxima",
         lambda v: gr.sci(v["complementariedad_max"])),
        ("dist_min", "Distancia mínima entre nodos", lambda v: gr.num(v["dist_min"])),
        ("dim_Z", r"Dimensión de $Z$", lambda v: v["dim_Z"]),
        ("eig_min", r"Menor valor propio de $Z^\top\nabla^2\sigma Z$", lambda v: gr.sci(v["eig_min"])),
        ("eig_cero", r"Valores propios $\approx0$", lambda v: v["eig_cero"]),
    ]
    noms = list(P)
    filas_csv = [[clave] + [_valor(P[n][4], clave) for n in noms] for clave, _, _ in medidas]
    filas_tex = [[etq] + [f(P[n][4]) for n in noms] for _, etq, f in medidas]
    gr.guardar_tabla("T4_kkt", ["medida"] + noms, filas_csv, ["Medida"] + noms, filas_tex, "lrr")

    # ---------------- T5: multiplicadores de la receta ----------------
    i, _, _, r, v = P["receta"]
    filas = [[i.nodos[u], i.nodos[w], v["holgura_aristas"][e], v["lam"][e]]
             for e, (u, w) in enumerate(i.aristas)]
    gr.guardar_tabla("T5_multiplicadores_receta", ["u", "v", "holgura", "lambda_uv"], filas,
                     [r"Arista $(u,v)$", r"Holgura $y_u-y_v-g$", r"$\lambda_{uv}$"],
                     [[fr"{u} $\to$ {w}", gr.sci(h) if h < 1e-3 else gr.num(h), gr.num(l)]
                      for u, w, h, l in filas], "lrr")

    # ---------------- F2, F3, F4, A1, A2 ----------------
    # F3: recuadro con el nudo central del dibujo final (zona x_min, x_max, y_min, y_max),
    # puesto en la esquina inferior izquierda del panel, que está vacía (x, y, ancho, alto).
    recuadro = {"jupyter-server": dict(zona=(6.25, 7.95, 3.3, 4.3), sitio=(2.4, 0.6, 3.25, 1.95))}
    for nom, fig, anim in (("receta", "F2_receta", "A1_receta"),
                           ("jupyter-server", "F3_jupyter_server", "A2_jupyter_server")):
        i, x0, y0, r, v = P[nom]
        gr.figura_inicial_final(i, x0, y0, r, v["lam"], fig, **recuadro.get(nom, {}))
        gr.animacion(i, r, anim)
    residuos = [kkt.residuo_por_iteracion(P[n][0], P[n][3].historial) for n in noms]
    gr.figura_convergencia([(n, P[n][3]) for n in noms], residuos)
    print("Principales listas (T1-T5, F2-F4, A1-A2).")

    # ---------------- efecto de las restricciones (T6, F5) ----------------
    filas_csv, filas_tex, variantes_receta = [], [], []
    for nom, fab in FABRICAS.items():
        base = fab()
        rs = my.resolver_sin_restricciones(base)
        arriba, corta = my.aristas_incumplidas(base, rs.x, rs.y)
        filas_csv.append([nom, "sin restricciones", rs.sigma, arriba, corta, "", "", "", "", "", ""])
        filas_tex.append([nom, "Sin restricciones", gr.num(rs.sigma), arriba, corta,
                          "---", "---", "---", "---"])
        if nom == "receta":
            variantes_receta.append(("Sin restricciones", base, rs.x, rs.y, None))
        for lienzo in ("holgado", "ajustado"):
            iv = fab(lienzo=lienzo)
            r = my.resolver(iv)
            v = kkt.verificar(iv, r.x, r.y)
            t = v["activas_por_tipo"]
            par, pt = t["mu_inf"] + t["mu_sup"], t["nu_inf"] + t["nu_sup"]
            filas_csv.append([nom, f"lienzo {lienzo}", r.sigma, 0, 0, t["lam"], par, pt, v["licq"],
                              sum(r.historial["tope_x"]), r.iteraciones])
            filas_tex.append([nom, f"Lienzo {lienzo}", gr.num(r.sigma), 0, 0, t["lam"], par, pt,
                              "sí" if v["licq"] else "no"])
            if nom == "receta":
                variantes_receta.append((f"Lienzo {lienzo}", iv, r.x, r.y, v["lam"]))
    gr.guardar_tabla("T6_restricciones",
                     ["instancia", "variante", "sigma", "aristas_hacia_arriba", "aristas_sep_menor_g",
                      "activas_aristas", "activas_paredes", "activas_piso_techo", "licq",
                      "topes_x", "iter_externas"], filas_csv,
                     ["Instancia", "Variante", r"$\sigma^\ast$", "Hacia arriba", "Sep. $<g$",
                      "Aristas", "Paredes", "Piso/techo", "LICQ"], filas_tex, "llrrrrrrl")
    gr.figura_restricciones(P["receta"][0], variantes_receta)
    print("Efecto de las restricciones listo (T6, F5).")

    # ---------------- puntos iniciales (T7, F6) ----------------
    filas_csv, filas_tex, datos_f6 = [], [], []
    for nom in noms:
        i, _, _, r, _ = P[nom]
        finales = np.array([c.sigma for c in my.arranques_aleatorios(i)])
        distintos = my.contar_distintos(finales)
        fila = [nom, r.sigma, finales.min(), np.median(finales), finales.max(), distintos]
        filas_csv.append(fila)
        filas_tex.append([nom] + [gr.num(f) for f in fila[1:5]] + [distintos])
        datos_f6.append((nom, finales, r.sigma))
        np.savetxt(gr.TABLAS / f"arranques_{nom.replace('-', '_')}.csv", finales,
                   header="sigma_final (30 arranques, semilla 2026)", comments="", fmt="%.10f")
    gr.guardar_tabla("T7_arranques",
                     ["instancia", "sigma_pisos", "sigma_min", "sigma_mediana", "sigma_max", "distintos"],
                     filas_csv, ["Instancia", r"$\sigma^\ast$ (pisos)", "Mínimo", "Mediana", "Máximo",
                                 "Distintos"], filas_tex, "lrrrrr")
    gr.figura_arranques(datos_f6)
    print("Puntos iniciales listos (T7, F6).")

    # ---------------- sensibilidad a g/L (T8, F7) ----------------
    filas_csv, filas_tex = [], []
    for nom, fab in FABRICAS.items():
        corridas = my.sensibilidad_g(fab)
        lams = []
        for razon, iv, r in corridas:
            v = kkt.verificar(iv, r.x, r.y)
            lams.append(v["lam"])
            largo = my.longitud_media_arista(iv, r.x, r.y)
            act = v["activas_por_tipo"]["lam"]
            filas_csv.append([nom, razon, r.sigma, act, iv.m, largo])
            filas_tex.append([nom, f"{razon:g}", gr.num(r.sigma), f"{act} de {iv.m}", gr.num(largo)])
        if nom == "receta":
            gr.figura_sensibilidad(corridas, lams)
    gr.guardar_tabla("T8_sensibilidad_g",
                     ["instancia", "g_sobre_L", "sigma", "aristas_activas", "m", "longitud_media_sobre_L"],
                     filas_csv, ["Instancia", "$g/L$", r"$\sigma^\ast$", "Aristas activas",
                                 "Longitud media$/L$"], filas_tex, "lrrrr")
    print("Sensibilidad listo (T8, F7).")

    # ---------------- tolerancias (T9) ----------------
    i = P["jupyter-server"][0]
    filas_csv, filas_tex = [], []
    for tol, r in my.barrido_tolerancias(i):
        v = kkt.verificar(i, r.x, r.y)
        filas_csv.append([tol, r.iteraciones, r.tiempo, r.sigma, v["residuo_abs"], v["residuo_rel"]])
        filas_tex.append([gr.sci(tol, 0), r.iteraciones, gr.num(r.tiempo, 3), gr.num(r.sigma, 6),
                          gr.sci(v["residuo_abs"]), gr.sci(v["residuo_rel"])])
    gr.guardar_tabla("T9_tolerancias",
                     ["tolerancia", "iter_externas", "tiempo_s", "sigma", "residuo_abs", "residuo_rel"],
                     filas_csv, ["Tolerancia", "Iteraciones", "Tiempo (s)", r"$\sigma^\ast$",
                                 "Residuo", "Residuo relativo"], filas_tex, "rrrrrr")
    print("Tolerancias listo (T9). Todo en", gr.RAIZ)


def _valor(v, clave):
    """Valor numérico de una medida de T4 para el CSV."""
    t = v["activas_por_tipo"]
    especiales = {"activas_aristas": t["lam"], "activas_paredes": t["mu_inf"] + t["mu_sup"],
                  "activas_piso_techo": t["nu_inf"] + t["nu_sup"]}
    return especiales.get(clave, v.get(clave))


if __name__ == "__main__":
    main()

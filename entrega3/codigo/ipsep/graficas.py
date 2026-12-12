"""Productos del código: figuras F2-F7, animaciones A1-A2 y escritura de tablas T1-T9.

Solo dibuja y escribe; los números vienen de mayorizacion.py y kkt.py.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

import numpy as np  # noqa: E402

# Paleta (dos tonos categóricos validados + neutros)
AZUL = "#257de0"        # nodos / serie 1
NARANJA = "#f47230"     # aristas activas / serie 2
GRIS = "#9c9c9c"        # aristas inactivas
ROJO = "#dc3c3d"        # aristas que incumplen (solo sin restricciones)
TEXTO = "#191919"
TEXTO_2 = "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXTO_2, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
})

RAIZ = Path(__file__).resolve().parent.parent / "resultados"
FIGURAS, ANIMACIONES, TABLAS = RAIZ / "figuras", RAIZ / "animaciones", RAIZ / "tablas"


# --------------------------------------------------------------------------
# Dibujos de grafos
# --------------------------------------------------------------------------
def dibujar(ax, inst, x, y, colores_aristas=None, estilos_aristas=None, etiquetas=True,
            tam_nodo=None, tam_letra=None, lienzo=True, limites=None, titulo=None,
            etiquetas_al_lado=False):
    """Dibuja el grafo en (x, y): aristas con flecha hacia v, nodos y nombres.

    colores_aristas / estilos_aristas: una entrada por arista (por defecto, gris continuo).
    lienzo: dibuja el rectángulo [0, W] x [0, H] (punteado).
    etiquetas_al_lado: los nodos con aristas de entrada llevan el nombre horizontal, del lado
    contrario a sus vecinos (para que no caiga sobre las flechas); los demás, inclinado.
    """
    chico = inst.n > 20
    tam_nodo = tam_nodo or (14 if chico else 40)
    tam_letra = tam_letra or (4.5 if chico else 7)
    colores_aristas = colores_aristas or [GRIS] * inst.m
    estilos_aristas = estilos_aristas or ["-"] * inst.m
    if lienzo:
        ax.add_patch(Rectangle((0, 0), inst.W, inst.H, fill=False, ls=":", lw=0.8, ec=TEXTO_2))
    for (u, v), col, est in zip(inst.aristas, colores_aristas, estilos_aristas):
        ax.add_patch(FancyArrowPatch((x[u], y[u]), (x[v], y[v]), arrowstyle="-|>",
                                     mutation_scale=4 if chico else 7, lw=0.45 if chico else 0.9,
                                     color=col, ls=est, shrinkA=2.5, shrinkB=2.5, zorder=1))
    ax.scatter(x, y, s=tam_nodo, color=AZUL, edgecolors="white", linewidths=0.6, zorder=2)
    if etiquetas:
        entran = {v for _, v in inst.aristas}
        for i, nombre in enumerate(inst.nodos):
            if etiquetas_al_lado and i in entran:
                vecinos = [v for u, v in inst.aristas if u == i] + [u for u, v in inst.aristas if v == i]
                izq = np.mean([x[j] - x[i] for j in vecinos]) > 0
                ax.annotate(nombre, (x[i], y[i]), xytext=(-4, 0) if izq else (4, 0),
                            textcoords="offset points", ha="right" if izq else "left", va="center",
                            fontsize=tam_letra, color=TEXTO, zorder=3)
                continue
            ax.annotate(nombre, (x[i], y[i]), xytext=(1.5, 1.5) if chico else (3, 3),
                        textcoords="offset points", ha="left", va="bottom", rotation=55 if etiquetas_al_lado else 35,
                        rotation_mode="anchor", fontsize=tam_letra, color=TEXTO, zorder=3)
    ax.set_aspect("equal")
    if limites is None:
        limites = _limites([x], [y])
    ax.set_xlim(limites[0]), ax.set_ylim(limites[1])
    ax.tick_params(labelsize=7)
    if titulo:
        ax.set_title(titulo)


def _limites(xs, ys, margen=0.5, arriba=1.2):
    """Límites que contienen todos los dibujos dados, con margen (más arriba, por las etiquetas)."""
    x, y = np.concatenate(xs), np.concatenate(ys)
    return (x.min() - margen, x.max() + margen + arriba), (y.min() - margen, y.max() + arriba)


def colores_activas(lam, tol=1e-8):
    """Naranja si lambda_uv > tol (arista activa con multiplicador positivo), gris si no."""
    return [NARANJA if l > tol else GRIS for l in lam]


def leyenda_activas(ax, texto_activa=r"activa ($\lambda_{uv}>0$)"):
    """Leyenda de aristas activas e inactivas."""
    ax.legend(handles=[Line2D([], [], color=NARANJA, lw=1.5, label=texto_activa),
                       Line2D([], [], color=GRIS, lw=1.5, label="inactiva")],
              loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=8)


def guardar(fig, nombre):
    """Guarda la figura en PDF y PNG en resultados/figuras."""
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / f"{nombre}.pdf", bbox_inches="tight")
    fig.savefig(FIGURAS / f"{nombre}.png", bbox_inches="tight")
    plt.close(fig)


def recuadro_ampliado(ax, inst, x, y, colores_aristas, zona, sitio, tam_letra=5.5):
    """Recuadro con una zona del dibujo ampliada (mismo dibujo, solo cambia la escala).

    zona: (x_min, x_max, y_min, y_max) que se amplía; sitio: (x, y, ancho, alto) del recuadro,
    en coordenadas del panel. En cada fila (nodos a la misma altura), de izquierda a derecha,
    los nombres se alternan arriba y abajo del nodo, para que se lean aunque dos nodos casi
    coincidan.
    """
    axr = ax.inset_axes(sitio, transform=ax.transData)
    dibujar(axr, inst, x, y, colores_aristas, etiquetas=False, tam_nodo=16, lienzo=False,
            limites=(zona[:2], zona[2:]))
    dentro = np.flatnonzero((x >= zona[0]) & (x <= zona[1]) & (y >= zona[2]) & (y <= zona[3]))
    for fila in np.unique(np.round(y[dentro], 6)):
        nodos = dentro[np.round(y[dentro], 6) == fila]
        for orden, i in enumerate(nodos[np.argsort(x[nodos])]):
            arriba = orden % 2 == 0
            axr.annotate(inst.nodos[i], (x[i], y[i]), xytext=(2, 2) if arriba else (2, -2),
                         textcoords="offset points", ha="left", va="bottom" if arriba else "top",
                         rotation=35 if arriba else -35, rotation_mode="anchor",
                         fontsize=tam_letra, color=TEXTO, zorder=3, annotation_clip=True)
    axr.set_xticks([]), axr.set_yticks([])
    for lado in axr.spines.values():
        lado.set_visible(True), lado.set_color(TEXTO_2), lado.set_linewidth(0.6)
    ax.indicate_inset_zoom(axr, edgecolor=TEXTO_2, linewidth=0.6, alpha=1.0)


def figura_inicial_final(inst, x0, y0, res, lam, nombre, ancho=7.0, zona=None, sitio=None):
    """F2 / F3: dibujo inicial y final; en el final, aristas con lambda_uv > 0 en color.

    zona, sitio: si se dan (solo F3), el final lleva un recuadro con esa zona ampliada
    (ver recuadro_ampliado).
    """
    grande = inst.n > 20
    s0 = fr"Inicial, $\sigma^0={res.historial['sigma'][0]:.2f}$"
    s1 = fr"Final, $\sigma^\ast={res.sigma:.2f}$"
    if grande:
        # 49 nodos: un panel por fila, a todo el ancho, cada uno con sus límites y con la
        # altura que pide su dibujo (misma escala en x e y); nodos y flechas más finos.
        lim0 = _limites([x0], [y0], margen=0.3, arriba=0.9)
        lim1 = _limites([res.x], [res.y], margen=0.2, arriba=0.8)
        alto = [(l[1][1] - l[1][0]) / (l[0][1] - l[0][0]) for l in (lim0, lim1)]
        fig, axs = plt.subplots(2, 1, figsize=(ancho, ancho * sum(alto) + 0.9),
                                gridspec_kw={"height_ratios": alto})
        estilo = dict(tam_nodo=9, tam_letra=4.6)
    else:
        fig, axs = plt.subplots(1, 2, figsize=(ancho, ancho * 0.55))
        lim0 = lim1 = _limites([x0, res.x], [y0, res.y])
        estilo = {}
    dibujar(axs[0], inst, x0, y0, limites=lim0, titulo=s0, **estilo)
    dibujar(axs[1], inst, res.x, res.y, colores_activas(lam), limites=lim1, titulo=s1, **estilo)
    if grande and zona is not None:
        recuadro_ampliado(axs[1], inst, res.x, res.y, colores_activas(lam), zona, sitio)
    leyenda_activas(axs[1])
    fig.tight_layout()
    guardar(fig, nombre)


def figura_convergencia(corridas, residuos, nombre="F4_convergencia"):
    """F4: (sigma^t - sigma*)/sigma* y residuo de estacionariedad (12) por iteración externa t, escala log."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for (etiqueta, res), resid, col, mk in zip(corridas, residuos, (AZUL, NARANJA), ("o", "s")):
        s = np.array(res.historial["sigma"])
        brecha = (s - res.sigma) / res.sigma
        t = np.arange(len(s))
        ok = brecha > 0
        axs[0].semilogy(t[ok], brecha[ok], color=col, lw=1.5, marker=mk, ms=3, label=etiqueta)
        axs[1].semilogy(t, resid, color=col, lw=1.5, marker=mk, ms=3, label=etiqueta)
    axs[0].set_ylabel(r"$(\sigma^t-\sigma^\ast)/\sigma^\ast$")
    axs[1].set_ylabel("Residuo de estacionariedad")
    for ax in axs:
        ax.set_xlabel("Iteración externa $t$")
        ax.grid(True, which="major", color="#e5e5e5", lw=0.5)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    guardar(fig, nombre)


def figura_restricciones(inst, variantes, nombre="F5_restricciones"):
    """F5: dibujos finales sin restricciones, lienzo holgado y lienzo ajustado (receta).

    variantes: lista de (titulo, inst_variante, x, y, lam o None). Sin restricciones (lam None),
    las aristas que apuntan hacia arriba o con separación < g van en rojo discontinuo.
    """
    fig, axs = plt.subplots(1, len(variantes), figsize=(7.2, 3.0))
    for ax, (titulo, iv, x, y, lam) in zip(axs, variantes):
        if lam is None:
            x, y = x - x.min(), y - y.min()      # traslación (no cambia sigma) para graficar
            sep = [y[u] - y[v] for u, v in iv.aristas]
            cols = [ROJO if s < iv.g else GRIS for s in sep]
            ests = ["--" if s < iv.g else "-" for s in sep]
            dibujar(ax, iv, x, y, cols, ests, lienzo=False, titulo=titulo, tam_letra=6)
        else:
            dibujar(ax, iv, x, y, colores_activas(lam), titulo=titulo, tam_letra=6,
                    limites=((-0.4, iv.W + 0.6), (-0.4, iv.H + 1.3)) if iv.lienzo == "ajustado" else None)
    fig.legend(handles=[Line2D([], [], color=NARANJA, lw=1.5, label=r"activa ($\lambda_{uv}>0$)"),
                        Line2D([], [], color=GRIS, lw=1.5, label="inactiva o cumplida"),
                        Line2D([], [], color=ROJO, lw=1.5, ls="--", label=r"incumple $y_u-y_v\geq g$")],
               loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    guardar(fig, nombre)


def figura_arranques(datos, nombre="F6_arranques"):
    """F6: sigma final de los 30 arranques por instancia (ordenados), con el arranque por pisos."""
    fig, axs = plt.subplots(1, len(datos), figsize=(7.0, 2.6))
    for ax, (etiqueta, finales, s_pisos) in zip(axs, datos):
        v = np.sort(finales)
        ax.plot(np.arange(1, len(v) + 1), v, "o", color=AZUL, ms=4, label="arranques aleatorios")
        ax.axhline(s_pisos, color=NARANJA, lw=1.5, ls="--", label="arranque por pisos")
        ax.set_title(etiqueta)
        ax.set_xlabel("Arranque (ordenado por $\\sigma^\\ast$)")
        ax.set_ylabel(r"$\sigma^\ast$")
        ax.grid(True, color="#e5e5e5", lw=0.5)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    guardar(fig, nombre)


def figura_sensibilidad(corridas, lams, nombre="F7_sensibilidad_g"):
    """F7: dibujos finales de la receta para cada g/L (aristas con lambda_uv > 0 en color).

    Misma escala en todos los paneles, para comparar tamaños: cada panel se recorta a su
    propio dibujo, con el mismo ancho y alto (coordenadas reales); 2 x 3 con la leyenda en el sexto.
    """
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 6.2))
    axs = axs.ravel()
    ancho = max(np.ptp(r.x) for _, _, r in corridas)
    alto = max(np.ptp(r.y) for _, _, r in corridas)
    for ax, (razon, inst, res), lam in zip(axs, corridas, lams):
        x0, y0 = res.x.min() - 0.4, res.y.min() - 0.4
        lim = ((x0, x0 + ancho + 1.6), (y0, y0 + alto + 2.1))
        dibujar(ax, inst, res.x, res.y, colores_activas(lam), limites=lim, tam_letra=6,
                tam_nodo=22, lienzo=False, etiquetas_al_lado=True,
                titulo=fr"$g/L={razon:g}$" + "\n" + fr"$\sigma^\ast={res.sigma:.2f}$")
        ax.tick_params(labelsize=6)
    for ax in axs[len(corridas):]:
        ax.axis("off")
    axs[-1].legend(handles=[Line2D([], [], color=NARANJA, lw=1.5, label=r"activa ($\lambda_{uv}>0$)"),
                            Line2D([], [], color=GRIS, lw=1.5, label="inactiva")],
                   loc="center", frameon=False, fontsize=8)
    fig.tight_layout()
    guardar(fig, nombre)


def animacion(inst, res, nombre, fps=4):
    """A1 / A2: GIF con la evolución de los dibujos en cada iteración externa."""
    ANIMACIONES.mkdir(parents=True, exist_ok=True)
    hx, hy, hs = res.historial["x"], res.historial["y"], res.historial["sigma"]
    lim = _limites(hx, hy)
    fig, ax = plt.subplots(figsize=(6, 6) if inst.n > 20 else (5, 4.5))

    def cuadro(t):
        ax.clear()
        dibujar(ax, inst, hx[t], hy[t], limites=lim,
                titulo=fr"{inst.nombre}: iteración {t}, $\sigma={hs[t]:.3f}$")

    anim = FuncAnimation(fig, cuadro, frames=len(hx), interval=1000 / fps)
    anim.save(ANIMACIONES / f"{nombre}.gif", writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tablas (CSV con valores completos y .tex con booktabs para \input)
# --------------------------------------------------------------------------
def num(v, dec=3):
    """Número con `dec` decimales para LaTeX."""
    return f"{v:.{dec}f}"


def sci(v, dec=1):
    """Notación científica para LaTeX: $a\\times10^{b}$ (0 se escribe 0)."""
    if v == 0:
        return "$0$"
    a, b = f"{v:.{dec}e}".split("e")
    return fr"${a}\times10^{{{int(b)}}}$"


def guardar_tabla(nombre, encabezados_csv, filas_csv, encabezados_tex, filas_tex, columnas):
    """Escribe resultados/tablas/<nombre>.csv y <nombre>.tex (entorno tabular con booktabs)."""
    TABLAS.mkdir(parents=True, exist_ok=True)
    with open(TABLAS / f"{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(encabezados_csv)
        escritor.writerows(filas_csv)
    lineas = [f"% Generado por scripts/correr_todo.py; no editar a mano.",
              fr"\begin{{tabular}}{{{columnas}}}", r"\toprule",
              " & ".join(encabezados_tex) + r" \\", r"\midrule"]
    lineas += [" & ".join(str(c) for c in fila) + r" \\" for fila in filas_tex]
    lineas += [r"\bottomrule", r"\end{tabular}", ""]
    (TABLAS / f"{nombre}.tex").write_text("\n".join(lineas), encoding="utf-8")


# --------------------------------------------------------------------------
# Tablas en Markdown para el notebook (las mismas del PDF, sin formatear dos veces)
# --------------------------------------------------------------------------
def _fuera_de_math(texto, cambio):
    """Aplica `cambio` solo a los trozos fuera de $...$; las fórmulas quedan intactas."""
    trozos = texto.split("$")
    return "$".join(cambio(t) if i % 2 == 0 else t for i, t in enumerate(trozos))


def tabla_simple(encabezados, filas, alineacion=None):
    """Arma una tabla Markdown con encabezados y filas (cada celda se pasa a str).

    alineacion: cadena tipo tabular ('lrr'); por defecto, todas a la izquierda.
    """
    marcas = {"l": ":--", "r": "--:", "c": ":-:"}
    alineacion = alineacion or "l" * len(encabezados)
    lineas = ["| " + " | ".join(str(c) for c in encabezados) + " |",
              "|" + "|".join(marcas[a] for a in alineacion) + "|"]
    lineas += ["| " + " | ".join(str(c) for c in fila) + " |" for fila in filas]
    return "\n".join(lineas)


def leer_tabla_tex(nombre):
    """Lee resultados/tablas/<nombre>.tex y devuelve (alineación, filas de celdas).

    Quita el comentario, \\begin/\\end{tabular} y las reglas de booktabs; separa filas por
    «\\\\» y celdas por «&». La primera fila es el encabezado.
    """
    texto = (TABLAS / f"{nombre}.tex").read_text(encoding="utf-8")
    alineacion, cuerpo = "", []
    for linea in texto.splitlines():
        linea = linea.strip()
        if linea.startswith(r"\begin{tabular}"):
            alineacion = linea[len(r"\begin{tabular}{"):-1]
        elif linea and not linea.startswith("%") and linea not in (
                r"\end{tabular}", r"\toprule", r"\midrule", r"\bottomrule"):
            cuerpo.append(linea)
    filas = [f.strip() for f in " ".join(cuerpo).split(r"\\") if f.strip()]
    return alineacion, [[c.strip() for c in f.split("&")] for f in filas]


def tabla_markdown(nombre):
    """Tabla <nombre>.tex (T1-T9) como tabla Markdown, para IPython.display.Markdown.

    Cambia «---» por «—» y escapa «|» fuera de las fórmulas; lo que está entre $...$ no se toca.
    """
    alineacion, filas = leer_tabla_tex(nombre)
    limpiar = lambda t: t.replace("---", "—").replace("|", r"\|")  # noqa: E731
    filas = [[_fuera_de_math(c, limpiar) for c in f] for f in filas]
    return tabla_simple(filas[0], filas[1:], alineacion)


SUPUESTOS = {"aciclico": "acíclico", "conexo": "conexo sin dirección",
             "H>=kg": r"$H \geq k\,g$", "W>0": r"$W > 0$"}


def tabla_supuestos(supuestos):
    """Resultado de instancias.verificar_supuestos como tabla «Supuesto | ¿Se cumple?»."""
    return tabla_simple(["Supuesto", "¿Se cumple?"],
                        [[SUPUESTOS[c], "sí" if ok else "no"] for c, ok in supuestos.items()])


def tabla_resumen(res):
    """Resumen de una corrida de mayorizacion.resolver (mismo redondeo que T2)."""
    return tabla_simple(
        [r"$\sigma^0$", r"$\sigma^\ast$", "Estado", "Iteraciones externas", "Tiempo (s)"],
        [[num(res.historial["sigma"][0]), num(res.sigma), res.estado, res.iteraciones,
          num(res.tiempo)]], "rrlrr")

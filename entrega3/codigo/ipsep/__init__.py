"""IPSep-CoLa como problema de programación no lineal (Entrega 3).

Módulos:
    instancias   — carga de grafos, parámetros (δ, d, w, ℓ, k, D, W, H) y supuestos.
    estres       — σ, ∇σ, A, B(z) y hessiana numérica de σ.
    qp           — QP de cada eje: proyección del gradiente (x) y conjunto activo (y).
    mayorizacion — punto inicial, bucle externo e historial.
    kkt          — verificación de factibilidad y de las condiciones KKT.
    graficas     — dibujos, convergencia, análisis y animaciones.
"""

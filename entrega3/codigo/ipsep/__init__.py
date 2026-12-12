"""IPSep-CoLa como problema de programación no lineal (Entrega 3).

Los números entre paréntesis son las ecuaciones del documento de la Entrega 3.

Módulos:
    instancias   — carga de grafos, parámetros (δ, d, w, ℓ, k, D, W, H) y supuestos de (P).
    estres       — σ (1), ∇σ (10), A y B (8) y hessiana numérica de σ.
    qp           — QP de cada eje (6)–(7): proyección del gradiente (x) y conjunto activo (y), (9).
    mayorizacion — punto inicial (11), bucle externo (5) e historial.
    kkt          — verificación de factibilidad (2)–(4) y de las condiciones KKT, (12).
    graficas     — dibujos, convergencia, análisis y animaciones.
"""

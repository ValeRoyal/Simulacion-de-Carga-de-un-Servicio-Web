"""
Proyecto final - Procesos Estocásticos
Carga de un servidor web: proceso de Ornstein-Uhlenbeck + Monte Carlo

Los encabezados BLOQUE 1..7 coinciden con los bloques del monólogo del video.
Ejecución: python proyecto_servidor.py   (numpy, scipy, matplotlib)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Evita abrir ventanas emergentes al guardar las gráficas
import matplotlib.pyplot as plt
from scipy.stats import norm

# Compatibilidad con NumPy >= 2.0 (trapz fue renombrada a trapezoid)
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

# =====================================================================
# BLOQUE 2: PARÁMETROS Y SEMILLAS
# =====================================================================
THETA = 1 / 60       # Tasa de reversión a la media [1/s]
SIGMA = 0.04         # Intensidad de las sacudidas [1/sqrt(s)]
DT = 0.1             # Paso de discretización [s]
T = 600.0            # Ventana de observación (10 minutos) [s]
M = int(round(T / DT))            # 6000 pasos
t = np.linspace(0, T, M + 1)      # malla temporal (6001 puntos)

Z95 = 1.96           # cuantil para intervalos del 95 %
CAP_REPLICA = 8.0    # 80 % de 10 pet/s por réplica

# Un generador independiente por experimento (semilla fija 42).
# Modificar o reordenar un experimento no altera los números de los demás.
semillas = np.random.SeedSequence(42).spawn(3)
rng_p1, rng_val, rng_sat = [np.random.default_rng(s) for s in semillas]


# =====================================================================
# BLOQUE 3: MODELO Y EULER-MARUYAMA
# =====================================================================
def curva_base(t):
    # Tendencia determinista m(t): base de 8 pet/s con pico de 25 pet/s en t = 180 s
    return 8.0 + 17.0 * np.exp(-((t - 180.0) / 120.0) ** 2)


def simular_ou(N, rng, theta=THETA, sigma=SIGMA, solo_final=False):
    # Euler-Maruyama: X_{k+1} = (1 - theta*dt) * X_k + sigma * sqrt(dt) * Z_k
    sd_estacionaria = sigma / np.sqrt(2 * theta)
    a = 1 - theta * DT              # "resorte": encoge el valor anterior
    b = sigma * np.sqrt(DT)         # tamaño del golpe aleatorio en cada paso

    # Arrancamos en la distribución estacionaria N(0, sigma^2 / (2 theta)),
    # así la varianza es constante en el tiempo (sin periodo transitorio).
    x = sd_estacionaria * rng.standard_normal(N)

    # Si solo interesa X(T) (validación con 10^5 valores) no guardamos la
    # matriz completa: así se ahorra memoria.
    if solo_final:
        for _ in range(M):
            x = a * x + b * rng.standard_normal(N)
        return x

    X = np.empty((N, M + 1))
    X[:, 0] = x
    Z = rng.standard_normal((N, M))  # todos los choques normales de una vez

    # El bucle recorre el TIEMPO; cada paso actualiza las N trayectorias a la vez.
    for k in range(M):
        X[:, k + 1] = a * X[:, k] + b * Z[:, k]
    return X


def wilson(k, n, z=Z95):
    # Intervalo de Wilson para una proporción: siempre queda en [0, 1] y no tiene
    # ancho cero cuando p_hat es 0 (el intervalo normal sí fallaría ahí).
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    radio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, centro - radio, centro + radio


def ic_media(x, z=Z95):
    # Intervalo normal para una media: x_bar +- z * s / sqrt(N).
    # Si casi todos los valores son 0, el extremo inferior puede salir negativo.
    media = x.mean()
    margen = z * x.std(ddof=1) / np.sqrt(len(x))
    return media, media - margen, media + margen


def evaluar_saturacion(lam, c):
    umbral = CAP_REPLICA * c
    saturado = lam > umbral

    # 1. Trayectorias donde el sistema se saturó al menos una vez
    hubo_sat = saturado.any(axis=1).sum()

    # 2. Tiempo total en saturación [s]: intervalos saturados por DT
    t_sat = saturado[:, :-1].sum(axis=1) * DT

    # 3. Peticiones por encima del umbral: integral de (lambda - 8c)+ dt (trapecio)
    exceso = np.trapz(np.maximum(lam - umbral, 0), dx=DT, axis=1)

    return hubo_sat, t_sat, exceso


# =====================================================================
# BLOQUE 4: PARTE 1 - VERIFICACIÓN DE LA VARIANZA
# =====================================================================
var_teo = SIGMA**2 / (2 * THETA)   # 0.048
sd_teo = np.sqrt(var_teo)

N1 = 1000
X1 = simular_ou(N1, rng_p1)
lam1 = curva_base(t) * np.exp(X1)

print("--- PARTE 1: Verificación de varianza ---")
print(f"Varianza teórica: {var_teo:.5f}")
for ts in (300, 600):
    idx = int(round(ts / DT))
    v_muestral = X1[:, idx].var(ddof=1)   # varianza ENTRE trayectorias en t fijo
    err_rel = abs(v_muestral - var_teo) / var_teo
    print(f"t = {ts} s -> var muestral = {v_muestral:.5f} (error rel: {err_rel:.2%})")
print(f"Error relativo esperado sqrt(2/N): {np.sqrt(2 / N1):.2%}\n")


# =====================================================================
# BLOQUE 5: VALIDACIÓN DE MONTE CARLO (caso con respuesta conocida)
# =====================================================================
UMBRAL_VAL = 0.2
p_exacto = 1 - norm.cdf(UMBRAL_VAL / sd_teo)

X600 = simular_ou(100_000, rng_val, solo_final=True)
Ns = [10**j for j in range(1, 6)]   # usamos los primeros N de los 10^5 valores
err_abs, semiamp = [], []

print("--- VALIDACIÓN: P(X(600) > 0.2) ---")
print(f"Probabilidad exacta p = {p_exacto:.5f}")
for n in Ns:
    exitos = int((X600[:n] > UMBRAL_VAL).sum())
    p_hat, lo, hi = wilson(exitos, n)
    err_abs.append(abs(p_hat - p_exacto))
    semiamp.append((hi - lo) / 2)
    dentro = "sí" if lo <= p_exacto <= hi else "NO"
    print(f"N={n:6d} | p_hat={p_hat:.5f} | IC95=[{lo:.4f}, {hi:.4f}] | "
          f"err={err_abs[-1]:.5f} | dentro: {dentro}")

# Pendiente en escala log-log: esperada -1/2 (error ~ 1/sqrt(N))
pendiente = np.polyfit(np.log(Ns), np.log(semiamp), 1)[0]
print(f"Pendiente log-log de la semiamplitud: {pendiente:.3f} (esperada: -0.500)\n")


# =====================================================================
# BLOQUE 6: DECISIÓN - NÚMERO DE RÉPLICAS
# =====================================================================
def analizar_replicas(lam, cs=range(2, 8), mostrar_tabla=True):
    N = lam.shape[0]
    c_elegido = None

    if mostrar_tabla:
        print(f"{'c':>2} | {'P(sat) [Wilson 95%]':>24} | {'T_sat [s]':>24} | {'Pet. excedidas':>26}")
        print("-" * 84)

    for c in cs:
        k, t_sat, exceso = evaluar_saturacion(lam, c)
        p, lo, hi = wilson(k, N)
        tm, tl, th = ic_media(t_sat)
        em, el, eh = ic_media(exceso)

        # Criterio: el menor c cuyo extremo SUPERIOR de Wilson sea menor del 5 %
        if c_elegido is None and hi < 0.05:
            c_elegido = c

        if mostrar_tabla:
            print(f"{c:2d} | {p:6.3f} [{lo:.3f}, {hi:.3f}]   | "f"{tm:6.2f} [{tl:6.2f}, {th:6.2f}] | {em:7.1f} [{el:7.1f}, {eh:7.1f}]")

    return c_elegido


print("--- DIMENSIONAMIENTO DE RÉPLICAS (N = 1000) ---")
# Mismas trayectorias para todos los c: así la comparación ENTRE valores de c
# no depende del azar de cada muestra (números aleatorios comunes).
lam_sat = curva_base(t) * np.exp(simular_ou(1000, rng_sat))
c_mc = analizar_replicas(lam_sat)
c_det = int(np.ceil(curva_base(t).max() / CAP_REPLICA))

print(f"\nc recomendado (Monte Carlo, Wilson superior < 5%): {c_mc}")
print(f"c determinista (solo el pico de m(t) = {curva_base(t).max():.0f}): {c_det}\n")


# =====================================================================
# BLOQUE 7: SENSIBILIDAD (duplicar theta y sigma)
# =====================================================================
print("--- SENSIBILIDAD: efecto de duplicar parámetros ---")
escenarios = {
    "base": (THETA, SIGMA),
    "2*theta": (2 * THETA, SIGMA),
    "2*sigma": (THETA, 2 * SIGMA),
}

for nombre, (th, sg) in escenarios.items():
    # Misma semilla que la tabla principal: los tres escenarios usan los mismos
    # choques aleatorios y el escenario "base" coincide con la tabla de arriba.
    rng_escenario = np.random.default_rng(semillas[2])
    lam_e = curva_base(t) * np.exp(simular_ou(1000, rng_escenario, th, sg))

    resumen_p = [f"c={c}: {wilson(evaluar_saturacion(lam_e, c)[0], 1000)[0]:.3f}" for c in range(2, 8)]
    rec = analizar_replicas(lam_e, cs=range(2, 16), mostrar_tabla=False)  # rango ampliado
    print(f"{nombre:8s} -> " + " | ".join(resumen_p) + f" => c rec: {rec}")


# =====================================================================
# FIGURAS DEL REPORTE
# =====================================================================
plt.rcParams.update({"font.size": 10})

# Figura 1: trayectorias de tráfico, curva base y umbrales
fig1, ax = plt.subplots(figsize=(7.5, 3.8))
for i in range(5):
    ax.plot(t, lam1[i], alpha=0.75, lw=1.0, label=r"Trayectorias $\lambda(t)$" if i == 0 else None)
ax.plot(t, curva_base(t), "k--", lw=2.2, label=r"Curva base $m(t)$")
ax.axhline(32, color="orange", ls=":", lw=1.4, label=r"Umbral $c=4$ (32 pet/s)")
ax.axhline(40, color="red", ls="-.", lw=1.4, label=r"Umbral $c=5$ (40 pet/s)")
ax.set_xlabel(r"Tiempo $t$ [s]")
ax.set_ylabel(r"Tasa de peticiones $\lambda(t)$ [pet/s]")
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(alpha=0.3)
fig1.tight_layout()
fig1.savefig("figura1_trayectorias.png", dpi=300)

# Figura 2: convergencia de Monte Carlo en escala log-log
fig2, ax = plt.subplots(figsize=(7.5, 3.8))
ax.loglog(Ns, err_abs, "o-", lw=1.8, label=r"Error absoluto $|\hat p_N - p|$")
ax.loglog(Ns, semiamp, "s--", lw=1.8, label="Semiamplitud IC Wilson (95%)")
ax.loglog(Ns, semiamp[0] * np.sqrt(Ns[0] / np.array(Ns)), "k:", lw=1.5, label=r"Referencia $\propto N^{-1/2}$")
ax.set_xlabel(r"Número de simulaciones $N$ [adimensional]")
ax.set_ylabel("Error / semiamplitud [probabilidad]")
ax.legend(loc="lower left", fontsize=8.5)
ax.grid(which="both", alpha=0.3)
fig2.tight_layout()
fig2.savefig("figura2_convergencia_mc.png", dpi=300)

print("\nGráficas guardadas exitosamente.")
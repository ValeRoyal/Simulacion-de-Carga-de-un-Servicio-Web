# Simulación de la carga de un servidor web: proceso de difusión y Monte Carlo

Proyecto final de **Procesos Estocásticos** enfocado en dimensionar el número de réplicas de servidor necesarias para el portal universitario de inscripciones (como la plataforma Cóndor) durante los primeros **10 minutos** ($600\text{ s}$) posteriores a la apertura de matrículas, garantizando que la probabilidad de saturación sea inferior al **$5\,\%$**.

- **Autores:**
  - Valentina Aguilar Perdomo (`20242020070`)
  - Emersson Yesid Cadena (`20252020091`)
- **Video explicativo (YouTube):** https://www.youtube.com/watch?v=PaRb8EvF8bU

---

## Estructura del repositorio

```text
.
├── Proyecto_final
    ├── simulación.py                  # Código principal: difusión OU, validación y Monte Carlo
    ├── figura1_trayectorias.png       # Trayectorias simuladas de tráfico frente a m(t) y umbrales
    ├── figura2_convergencia_mc.png    # Convergencia de Monte Carlo en escala log-log
    └── reporte.tex                    # Código fuente LaTeX del reporte (máx. 2 páginas)
└── README.md                          # Documentación del proyecto

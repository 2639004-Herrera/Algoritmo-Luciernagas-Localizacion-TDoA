from math import dist
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, SymmetricalLogLocator

from algoritmo import (
    GENERACIONES_INICIALES,
    LIMITE_INFERIOR,
    LIMITE_SUPERIOR,
    POBLACION_INICIAL,
    POSICION_INICIAL,
    SENSORES,
    optimizar,
    simular_mediciones,
)


def validar_configuracion(x, y, poblacion, generaciones):
    """Convierte los campos de texto o informa qué dato hay que corregir."""
    try:
        posicion = (float(x.replace(",", ".")), float(y.replace(",", ".")))
    except ValueError:
        raise ValueError("X e Y deben ser coordenadas numéricas.") from None
    if not all(LIMITE_INFERIOR <= p <= LIMITE_SUPERIOR for p in posicion):
        raise ValueError("X e Y deben estar entre 0 y 10 m.")

    try:
        cantidades = (int(poblacion), int(generaciones))
    except ValueError:
        raise ValueError("Indica cantidades enteras para luciérnagas y generaciones.") from None
    if min(cantidades) < 1:
        raise ValueError("Luciérnagas y generaciones deben ser mayores que cero.")
    return posicion, *cantidades


class Aplicacion:
    def __init__(self, ventana):
        self.ventana = ventana
        ventana.title("Localización de dispositivos - Algoritmo de Luciérnagas")
        ventana.geometry("940x745")
        ventana.minsize(760, 620)
        ventana.columnconfigure(0, weight=1)
        ventana.rowconfigure(1, weight=1)

        controles = ttk.LabelFrame(ventana, text="Configuración", padding=8)
        controles.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        controles.columnconfigure(8, weight=1)
        self.campos = [tk.StringVar(ventana) for _ in range(4)]
        self.edicion = []
        etiquetas = ("X real (m)", "Y real (m)", "Luciérnagas", "Generaciones")
        for indice, (etiqueta, variable) in enumerate(zip(etiquetas, self.campos)):
            ttk.Label(controles, text=etiqueta).grid(row=0, column=2 * indice, sticky="w")
            campo = ttk.Entry(controles, textvariable=variable, width=9)
            campo.grid(row=0, column=2 * indice + 1, padx=(5, 16), sticky="w")
            self.edicion.append(campo)

        botones = ttk.Frame(controles)
        botones.grid(row=1, column=8, sticky="e", pady=(7, 0))
        self.boton_ejecutar = ttk.Button(botones, text="Ejecutar simulación", command=self.ejecutar)
        self.boton_ejecutar.grid(row=0, column=0, padx=(0, 8))
        self.boton_reiniciar = ttk.Button(botones, text="Reiniciar", command=self.reiniciar)
        self.boton_reiniciar.grid(row=0, column=1)
        self.edicion.extend((self.boton_ejecutar, self.boton_reiniciar))

        self.figura = Figure(figsize=(9, 5.5), layout="constrained", facecolor="white")
        cuadricula = self.figura.add_gridspec(2, 2, height_ratios=(1.65, 1))
        self.plano_inicial = self.figura.add_subplot(cuadricula[0, 0])
        self.plano_final = self.figura.add_subplot(cuadricula[0, 1])
        self.evolucion = self.figura.add_subplot(cuadricula[1, :])
        self.lienzo = FigureCanvasTkAgg(self.figura, master=ventana)
        self.lienzo.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=10, pady=4)

        panel = ttk.LabelFrame(ventana, text="Resultados", padding=8)
        panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 10))
        self.resultados = [tk.StringVar(ventana) for _ in range(5)]
        etiquetas = ("Posición real", "Posición estimada", "Error de localización", "Valor final de J", "Generaciones ejecutadas")
        for indice, (etiqueta, variable) in enumerate(zip(etiquetas, self.resultados)):
            fila, columna = divmod(indice, 3)
            panel.columnconfigure(columna, weight=1, uniform="resultados")
            ttk.Label(panel, text=etiqueta).grid(row=2 * fila, column=columna, sticky="w")
            ttk.Label(panel, textvariable=variable).grid(row=2 * fila + 1, column=columna, sticky="w")
        self.estado = tk.StringVar(ventana)
        ttk.Label(panel, textvariable=self.estado).grid(row=4, column=0, columnspan=3, sticky="w", pady=(5, 0))
        self.reiniciar()

    def reiniciar(self):
        valores = (*POSICION_INICIAL, POBLACION_INICIAL, GENERACIONES_INICIALES)
        for campo, valor in zip(self.campos, valores):
            campo.set(f"{valor:g}")
        for campo in self.resultados:
            campo.set("—")
        self.estado.set("Estado: lista para simular.")
        self.dibujar_graficas()

    def ejecutar(self):
        try:
            posicion, poblacion, generaciones = validar_configuracion(*(campo.get() for campo in self.campos))
        except ValueError as error:
            self.estado.set(f"Estado: {error}")
            return

        for widget in self.edicion:
            widget.state(["disabled"])
        self.estado.set("Estado: simulación en curso…")
        salida = Queue()

        def calcular():
            # El hilo de cálculo deja las actualizaciones de Tkinter al hilo principal.
            try:
                mediciones = simular_mediciones(posicion, con_ruido=False)
                salida.put(optimizar(mediciones, poblacion, generaciones))
            except Exception as error:
                salida.put(error)

        Thread(target=calcular, daemon=True).start()
        self.ventana.after(50, self.recibir_resultado, salida, posicion)

    def recibir_resultado(self, salida, posicion):
        try:
            resultado = salida.get_nowait()
        except Empty:
            self.ventana.after(50, self.recibir_resultado, salida, posicion)
            return

        for widget in self.edicion:
            widget.state(["!disabled"])
        if isinstance(resultado, Exception):
            self.estado.set(f"Estado: error en la simulación ({resultado}).")
            return

        estimada = resultado.posicion_estimada
        valores = (
            f"({posicion[0]:.4f}, {posicion[1]:.4f}) m",
            f"({estimada[0]:.4f}, {estimada[1]:.4f}) m",
            f"{dist(posicion, estimada):.6f} m",
            f"{resultado.historial[-1]:.4e} m²",
            str(len(resultado.historial) - 1),
        )
        for campo, valor in zip(self.resultados, valores):
            campo.set(valor)
        self.dibujar_graficas(posicion, resultado)
        self.estado.set("Estado: simulación completada.")

    @staticmethod
    def dibujar_plano(eje, titulo, posicion, luciernagas, estimada=None):
        eje.clear()
        eje.set(title=titulo, xlabel="X (m)", ylabel="Y (m)", xlim=(-0.5, 10.5),
                ylim=(-0.5, 10.5), xticks=range(0, 11, 2), yticks=range(0, 11, 2))
        eje.set_aspect("equal")
        eje.set_axisbelow(True)
        eje.grid(color="0.9")
        eje.scatter(*SENSORES.T, label="Sensores", marker="s", color="0.25", s=36, zorder=3)
        for indice, (x, y) in enumerate(SENSORES, start=1):
            eje.annotate(f"S{indice}", (x, y), xytext=(6 if x == 0 else -6, 6 if y == 0 else -6),
                         textcoords="offset points", fontsize=8, ha="left" if x == 0 else "right",
                         va="bottom" if y == 0 else "top")
        if luciernagas is not None:
            eje.scatter(*luciernagas.T, label="Luciérnagas", color="tab:blue", s=16, alpha=0.65)
            eje.scatter(*posicion, label="Posición real", marker="o", facecolors="none",
                        edgecolors="tab:green", s=115, linewidths=1.5, zorder=5)
        if estimada is not None:
            eje.scatter(*estimada, label="Posición estimada", marker="x", color="tab:red", s=45, zorder=6)

    def dibujar_graficas(self, posicion=None, resultado=None):
        iniciales, finales, estimada = None, None, None
        if resultado is not None:
            iniciales = resultado.posiciones_iniciales
            finales = resultado.posiciones_finales
            estimada = resultado.posicion_estimada
        self.dibujar_plano(self.plano_inicial, "Posiciones iniciales", posicion, iniciales)
        self.dibujar_plano(self.plano_final, "Posiciones finales", posicion, finales, estimada)
        for leyenda in list(self.figura.legends):
            leyenda.remove()
        elementos, etiquetas = self.plano_final.get_legend_handles_labels()
        self.figura.legend(elementos, etiquetas, loc="outside upper center", ncols=len(etiquetas),
                           fontsize=9, frameon=False)

        self.evolucion.clear()
        self.evolucion.set(title="Evolución de la función objetivo", xlabel="Generación",
                           ylabel="Mejor J (m²)")
        self.evolucion.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.evolucion.grid(color="0.9")
        if resultado is not None:
            # La escala simétrica logarítmica permite representar también J = 0.
            umbral = 1e-8
            self.evolucion.set_yscale("symlog", linthresh=umbral)
            marcas = SymmetricalLogLocator(base=10, linthresh=umbral)
            marcas.set_params(numticks=6)
            self.evolucion.yaxis.set_major_locator(marcas)
            self.evolucion.plot(range(len(resultado.historial)), resultado.historial, color="tab:blue")
            self.evolucion.set_xlim(0, len(resultado.historial) - 1)
            self.evolucion.set_ylim(bottom=0)
        self.lienzo.draw_idle()


def main():
    ventana = tk.Tk()
    Aplicacion(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()

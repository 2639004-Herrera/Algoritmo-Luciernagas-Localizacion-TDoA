"""Simulación acústica TDoA y algoritmo estándar de las luciérnagas."""

from dataclasses import dataclass
from math import exp

import numpy as np


LIMITE_INFERIOR = 0.0
LIMITE_SUPERIOR = 10.0
SENSORES = np.array([(0, 0), (0, 10), (10, 10), (10, 0)], dtype=float)
SENSORES.setflags(write=False)
VELOCIDAD = 343.0  # m/s
DESVIACION_RUIDO = 0.03  # m
POSICION_INICIAL = (2.0, 3.0)
POBLACION_INICIAL = 25
GENERACIONES_INICIALES = 100
SEMILLA = 42
BETA_0 = 1.0
GAMMA = 0.05  # m⁻²
ALFA_INICIAL = 0.5  # m
REDUCCION_ALFA = 0.98


@dataclass
class Resultado:
    posiciones_iniciales: np.ndarray
    posiciones_finales: np.ndarray
    posicion_estimada: np.ndarray
    historial: np.ndarray  # Índice 0: mejor valor de la población inicial.


def distancias_a_sensores(posicion):
    """Devuelve las cuatro distancias euclidianas en metros, en orden S1 a S4."""
    desplazamientos = SENSORES - posicion
    return np.hypot(desplazamientos[:, 0], desplazamientos[:, 1])


def diferencias_referencia(valores):
    """Resta el valor de S1 a los de S2, S3 y S4, conservando el signo."""
    return valores[1:] - valores[0]


def simular_mediciones(posicion_real, con_ruido=False, semilla=SEMILLA):
    """Genera una vez las tres diferencias de distancia observadas, en metros."""
    tiempos = distancias_a_sensores(posicion_real) / VELOCIDAD
    mediciones = VELOCIDAD * diferencias_referencia(tiempos)
    if con_ruido:
        # El ruido y la búsqueda usan secuencias independientes de la misma semilla.
        secuencia_ruido = np.random.SeedSequence(semilla, spawn_key=(0,))
        rng_ruido = np.random.default_rng(secuencia_ruido)
        mediciones += rng_ruido.normal(0.0, DESVIACION_RUIDO, size=3)
    return mediciones


def funcion_objetivo(posicion, mediciones):
    """Devuelve la suma de los tres residuos al cuadrado (m²)."""
    diferencias = diferencias_referencia(distancias_a_sensores(posicion))
    residuos = diferencias - mediciones
    return float(residuos @ residuos)


def mover_luciernaga(posicion, destino, alfa, rng):
    """Aplica la ecuación 8.11 y recorta cada coordenada al área de búsqueda."""
    desplazamiento = destino - posicion
    distancia_cuadrada = desplazamiento @ desplazamiento
    beta = BETA_0 * exp(-GAMMA * distancia_cuadrada)
    perturbacion = rng.uniform(-0.5, 0.5, size=2)
    nueva_posicion = posicion + beta * desplazamiento + alfa * perturbacion
    return np.clip(nueva_posicion, LIMITE_INFERIOR, LIMITE_SUPERIOR)


def optimizar(mediciones, poblacion=POBLACION_INICIAL,
              generaciones=GENERACIONES_INICIALES, semilla=SEMILLA):
    """Busca la posición usando exclusivamente las observaciones TDoA y J."""
    mediciones = np.asarray(mediciones, dtype=float)
    if mediciones.shape != (3,) or not np.all(np.isfinite(mediciones)):
        raise ValueError("Se requieren tres diferencias de distancia finitas.")
    if (not isinstance(poblacion, (int, np.integer)) or poblacion < 1
            or not isinstance(generaciones, (int, np.integer)) or generaciones < 1):
        raise ValueError("La población y las generaciones deben ser enteros positivos.")

    secuencia_busqueda = np.random.SeedSequence(semilla, spawn_key=(1,))
    rng = np.random.default_rng(secuencia_busqueda)
    posiciones = rng.uniform(LIMITE_INFERIOR, LIMITE_SUPERIOR, size=(poblacion, 2))
    iniciales = posiciones.copy()
    valores = np.array([funcion_objetivo(p, mediciones) for p in posiciones])
    indice_mejor = np.argmin(valores)
    mejor_posicion = posiciones[indice_mejor].copy()
    mejor_valor = valores[indice_mejor]
    historial = [mejor_valor]

    for generacion in range(generaciones):
        alfa = ALFA_INICIAL * REDUCCION_ALFA ** generacion
        for i in range(poblacion):
            # Cada comparación usa las posiciones y los valores ya actualizados.
            sin_vecina_mejor = valores[i] == valores.min()
            # Sin una vecina más brillante, apuntar a sí misma deja solo el término aleatorio.
            destinos = (i,) if sin_vecina_mejor else range(poblacion)
            for j in destinos:
                if sin_vecina_mejor or valores[j] < valores[i]:
                    posiciones[i] = mover_luciernaga(posiciones[i], posiciones[j], alfa, rng)
                    valores[i] = funcion_objetivo(posiciones[i], mediciones)
                    if valores[i] < mejor_valor:
                        mejor_posicion = posiciones[i].copy()
                        mejor_valor = valores[i]

        historial.append(mejor_valor)

    return Resultado(iniciales, posiciones, mejor_posicion, np.asarray(historial))

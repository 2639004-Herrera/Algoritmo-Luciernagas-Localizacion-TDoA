# Algoritmo-Luciernagas-Localizacion-TDoA
Implementación en Python del algoritmo de luciérnagas (Firefly Algorithm) para estimar la ubicación de un dispositivo mediante diferencias de tiempo de llegada (TDoA), utilizando cuatro sensores y una función objetivo para minimizar el error de localización.

Funcionamiento:
Cada luciérnaga representa una ubicación posible (x, y). La función objetivo compara las diferencias de distancia calculadas con las mediciones TDoA. El FA desplaza las propuestas hacia otras con menor error para encontrar una ubicación estimada.

Archivos:
- algoritmo.py: simulación TDoA y optimización FA.
- main.py: interfaz gráfica y visualización de resultados.
- requirements.txt: dependencias de Python.

Instalación y ejecución:
1. pip install -r requirements.txt
2. python main.py

Resultados:
Posición estimada, error de localización y evolución de la función objetivo.

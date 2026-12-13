# Asistente de ejercicios de movilidad

**Trabajo 11 · Entornos Inteligentes · Grado en Ingeniería en Inteligencia Artificial · Universidad de Alicante**

Proyecto de Sara Mora García y Celia Ribes Flor.

El asistente simula un espejo interactivo. Estima la pose con MediaPipe, ofrece indicaciones durante el movimiento y evalúa cada intento comparando su trayectoria con referencias de UI-PRMD mediante DTW.

## Ejecutar el espejo

Se necesita una webcam y una instalación de Python con Tkinter. El proyecto se ha utilizado en Windows con Python 3.14. Desde la raíz del proyecto, en PowerShell, se puede crear el entorno e instalar las dependencias así:

```powershell
py -3.14 -m venv .venv-espejo
.\.venv-espejo\Scripts\python.exe -m pip install mediapipe opencv-contrib-python numpy pillow
.\.venv-espejo\Scripts\python.exe .\interfaz_espejo.py
```

Si el entorno ya está instalado, basta con ejecutar la última línea. El repositorio incluye `pose_landmarker_lite.task` y el modelo calibrado en `datos_procesados/modelo_movilidad/modelo_movilidad.json`, por lo que se puede abrir el espejo directamente. 

En el espejo, se elige un ejercicio, se pulsa **Listo** y se sigue la indicación de colocarse de frente o de perfil. El verde confirma la ejecución, el rojo señala una corrección y el gris indica que el sistema está esperando o que faltan articulaciones visibles para evaluar.

## Ejercicios

| Código | Ejercicio | Vista |
| --- | --- | --- |
| M01 | Elevación lateral del brazo | De frente |
| M02 | Zancada lateral | De frente |
| M03 | Sentarse y levantarse | De perfil |
| M04 | Elevación de pierna recta de pie | De perfil |
| M05 | Sentadilla profunda | De perfil |
| M06 | Extensión de hombro de pie | De perfil |
| M07 | Elevación del brazo hacia delante | De frente |

## Cómo funciona

MediaPipe estima la posición de las articulaciones. A partir de ellas se obtienen señales como la flexión de la rodilla, la elevación del brazo o la inclinación del tronco. Las comprobaciones geométricas permiten dar indicaciones concretas durante el intento. DTW compara la evolución de esas señales con las referencias aunque el ritmo de ejecución sea distinto.

En M02, M03 y M05 se analiza un ciclo de ida y vuelta. En M01, M04, M06 y M07 se evalúa la trayectoria hacia la postura objetivo y se comprueba que la postura se mantenga el tiempo necesario. Si faltan medidas para evaluar, el sistema puede abstenerse de emitir un veredicto.

En los ejercicios de ida y vuelta (M02, M03 y M05), el esqueleto se muestra en gris mientras se completa el movimiento. Al cerrar el intento, se pone en verde si la ejecución es correcta o en rojo si se detecta un error. En los ejercicios de elevación (M01, M04, M06 y M07), el rojo indica que todavía hay que ajustar el movimiento o mantener la postura, y el espejo muestra una indicación para guiar a la persona. El esqueleto pasa a verde cuando el sistema confirma que el ejercicio se ha realizado correctamente. 

## Datos y notebooks

Se utilizan **1.400 repeticiones Kinect de UI-PRMD**, con 10 participantes y 200 repeticiones por ejercicio. El conjunto contiene ejecuciones de referencia y ejecuciones con desviaciones. Los códigos de este README corresponden a la numeración interna del proyecto.

| Archivo | Contenido |
| --- | --- |
| [Preprocesamiento_dataset.ipynb](Preprocesamiento_dataset.ipynb) | Organiza las repeticiones, normaliza los esqueletos, calcula las señales y separa a los participantes en conjuntos de entrenamiento, validación y prueba. |
| [Seleccion_caracteristicas.ipynb](Seleccion_caracteristicas.ipynb) | Compara combinaciones de señales y selecciona las características para cada ejercicio. |
| [Ajuste_modelo_movilidad.ipynb](Ajuste_modelo_movilidad.ipynb) | Construye las referencias DTW, calibra los umbrales y evalúa los métodos en la partición de preprocesamiento y mediante LOSO. |
| [asistente_movilidad.py](asistente_movilidad.py) | Implementa DTW, las comprobaciones geométricas y la lógica de evaluación. |
| [interfaz_espejo.py](interfaz_espejo.py) | Gestiona la webcam, el menú y las indicaciones del espejo. |

### Origen y licencia de los datos

Los archivos de `datos/` proceden de **University of Idaho Physical Rehabilitation Movements Data Set (UI-PRMD)**, de Vakanski, Jun, Paul y Baker. Se incluyen las repeticiones segmentadas de Kinect para los siete ejercicios del proyecto. La fuente original publica UI-PRMD bajo **Open Data Commons PDDL 1.0**. La entrega excluye conjuntos de datos cuyas licencias restrinjan la redistribución. [Página oficial del dataset](https://www.idahofallshighered.org/vakanski/ui-prmd.html) · [Descarga en Zenodo](https://zenodo.org/records/23104965) · [Licencia PDDL 1.0](https://opendatacommons.org/licenses/pddl/1.0/).

Si se recuperan los archivos de la fuente original, se deben usar las posiciones y ángulos de las repeticiones Kinect segmentadas de ambas clases. Se conserva la estructura de subcarpetas de `datos/` y se adapta el prefijo de cada archivo a la numeración del proyecto:

| Código original de UI-PRMD | Código en el proyecto |
| --- | --- |
| M07 | M01 |
| M04 | M02 |
| M05 | M03 |
| M06 | M04 |
| M01 | M05 |
| M08 | M06 |
| M10 | M07 |

### Reproducir los experimentos

1. Desde la raíz del proyecto, se instala JupyterLab y las dependencias de análisis en el entorno de Python.

   ```powershell
   .\.venv-espejo\Scripts\python.exe -m pip install jupyterlab pandas scipy scikit-learn
   .\.venv-espejo\Scripts\python.exe -m jupyterlab
   ```

2. Se ejecuta **`Preprocesamiento_dataset.ipynb`** de principio a fin. Lee `datos/` y genera las secuencias, las características, el inventario y las particiones en `datos_procesados/`. Se pueden utilizar los datos preprocesados incluidos para empezar desde el siguiente paso.
3. Se ejecuta **`Seleccion_caracteristicas.ipynb`** con la configuración de desarrollo. Genera `datos_procesados/seleccion/canales_seleccionados.json`.
4. Se ejecuta **`Ajuste_modelo_movilidad.ipynb`**. Los apartados 3 y 4 muestran las métricas de desarrollo. El apartado 5 ejecuta las diez rondas LOSO y presenta el F1 y la cobertura por ejercicio. **La celda de ajuste escribe el JSON que carga el espejo.** Para conservar el modelo distribuido, se puede reproducir el experimento en una copia del proyecto

## Referencias

- Vakanski et al. (2018). *A Data Set of Human Body Movements for Physical Rehabilitation Exercises*. [UI-PRMD](https://doi.org/10.3390/data3010002).
- Sakoe y Chiba (1978). *Dynamic Programming Algorithm Optimization for Spoken Word Recognition*. [DTW](https://doi.org/10.1109/TASSP.1978.1163055).

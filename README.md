# Asistente de movilidad

El espejo evalúa siete ejercicios. Usa MediaPipe para estimar la pose, reglas geométricas para guiar la ejecución y DTW para comparar el movimiento con referencias de UI-PRMD.

| Código | Ejercicio |
| --- | --- |
M01 | Sentadilla profunda
M02 | Zancada lateral
M03 | Sentarse y levantarse
M04 | Elevación de pierna recta de pie
M05 | Elevación lateral del brazo
M06 | Extensión de hombro de pie
M07 | Elevación del brazo hacia delante

Desde la carpeta del proyecto, abre el espejo con PowerShell.

```powershell
.\.venv-espejo\Scripts\python.exe .\interfaz_espejo.py
```

El modelo incluido se carga al abrir el espejo. Los notebooks de preprocesamiento, selección, ajuste y evaluación usan la misma numeración que el menú.

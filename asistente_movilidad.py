"""Detector DTW y avisos de postura para el asistente de movilidad."""

# El módulo prepara modelos a partir de repeticiones etiquetadas y evalúa poses en directo.
# AsistenteMovilidad puntúa repeticiones ya delimitadas. La última clase EvaluadorDirecto
# es la que usa el espejo para delimitar y comprobar el gesto fotograma a fotograma.
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
import numpy as np


# Configura un aviso: qué señal se vigila, en qué tramo y qué zona se destaca
@dataclass(frozen=True)
class Regla:
    senal: str
    sentido: str
    inicio: float
    fin: float
    mensaje: str
    zona: str


# Agrupa las señales de fase, el ángulo de referencia y los avisos de cada ejercicio
@dataclass(frozen=True)
class Ejercicio:
    fase: tuple
    angulo_base: str
    reglas: tuple


# Nombres de las señales compartidos con el dataset preprocesado y el modelo JSON
TRONCO = "tronco_inclinacion_deg"
LATERAL = "tronco_lateral_abs_deg"
RODILLA = "bilateral_max_rodilla_flexion_deg"
CADERA = "bilateral_max_cadera_flexion_geom_deg"
BRAZO = "bilateral_max_brazo_elevacion_deg"
CODO = "bilateral_max_codo_flexion_deg"
ALTURA = "pelvis_altura_rel"
PASO = "pies_diferencia_altura_rel"
PIES = "pies_separacion_rel"
BRAZO_IZQ = "izq_brazo_elevacion_deg"
BRAZO_DER = "der_brazo_elevacion_deg"

# Los intervalos indican en qué tramo puede aparecer cada aviso
# Sus límites de postura se calculan con las ejecuciones correctas de entrenamiento
EJERCICIOS = {
    # Sentadilla profunda
    "m01": Ejercicio((ALTURA, CADERA), RODILLA, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más erguido.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más las rodillas.", "rodillas"),
    )),
    # Zancada lateral
    "m02": Ejercicio((PIES, ALTURA), RODILLA, (
        Regla(LATERAL, "alto", .25, .75, "Reduce la inclinación lateral del tronco.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más la rodilla de apoyo.", "rodillas"),
    )),
    # Sentarse y levantarse
    "m03": Ejercicio((ALTURA, RODILLA), RODILLA, (
        Regla(LATERAL, "alto", .10, .90, "Mantén el tronco centrado al sentarte y levantarte.", "tronco"),
        Regla(TRONCO, "alto", .15, .85, "Reduce un poco la inclinación del tronco.", "tronco"),
    )),
    # Elevación de pierna recta de pie
    "m04": Ejercicio((PASO, CADERA), CADERA, (
        Regla(LATERAL, "alto", .20, .80, "Mantén el tronco centrado al elevar la pierna.", "tronco"),
        Regla("rodilla_pierna_elevada_deg", "alto", .25, .75, "Mantén más extendida la rodilla de la pierna elevada.", "rodilla_elevada"),
    )),
    # Elevación lateral del brazo
    "m05": Ejercicio((BRAZO_IZQ, BRAZO_DER), BRAZO, (
        Regla(LATERAL, "alto", .15, .90, "Endereza un poco el tronco.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Mantén el codo un poco más extendido.", "codo_elevado"),
    )),
    # Extensión de hombro de pie
    "m06": Ejercicio(("bilateral_min_brazo_profundidad_rel", "bilateral_max_brazo_profundidad_rel"), BRAZO, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más quieto al llevar el brazo hacia atrás.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Mantén el codo un poco más extendido.", "codo_elevado"),
    )),
    # Elevación del brazo hacia delante
    "m07": Ejercicio((BRAZO_IZQ, BRAZO_DER), BRAZO, (
        Regla(LATERAL, "alto", .15, .90, "Evita inclinar el tronco mientras elevas el brazo.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Extiende un poco más el codo al elevar el brazo.", "codo_elevado"),
    )),
}

# Cada entrada indica qué medidas comparan los dos lados y qué señal se devuelve del lado activo
DERIVADAS = {
    "rodilla_pierna_elevada_deg": (
        "izq_tobillo_altura_rel", "der_tobillo_altura_rel",
        "izq_rodilla_flexion_deg", "der_rodilla_flexion_deg",
    ),
    "codo_brazo_elevado_deg": (
        BRAZO_IZQ, BRAZO_DER, "izq_codo_flexion_deg", "der_codo_flexion_deg",
    ),
}

MIN_FOTOGRAMAS_VALIDOS = 5
MARGEN_ANGULO = 5.0
MARGEN_RELATIVO = 0.05


# Recupera una medida directa o la calcula para el lado activo cuando es derivada
def valor_senal(senales, nombre):
    """Admite un valor por fotograma o un vector con toda la repetición."""
    if nombre in senales:
        return senales[nombre]
    if nombre not in DERIVADAS:
        return np.nan

    # La señal indicadora elige el lado. La medida devuelta puede ser otra, como la flexión
    # del codo del brazo elevado
    indicador_izq, indicador_der, medida_izq, medida_der = DERIVADAS[nombre]
    if not all(clave in senales for clave in DERIVADAS[nombre]):
        return np.nan

    izquierda, derecha = senales[indicador_izq], senales[indicador_der]
    lado_valido = np.isfinite(izquierda) & np.isfinite(derecha)
    medida = np.where(np.asarray(izquierda) >= derecha, senales[medida_izq], senales[medida_der])
    return np.where(lado_valido, medida, np.nan)


# Lleva una secuencia válida a un número fijo de muestras mediante interpolación temporal
def remuestrear(senales, nombres, puntos, tiempos=None):
    columnas = [np.asarray(valor_senal(senales, nombre), dtype=float) for nombre in nombres]
    if not columnas or any(columna.ndim != 1 for columna in columnas):
        return None
    n = len(columnas[0])
    if n < MIN_FOTOGRAMAS_VALIDOS or any(len(columna) != n for columna in columnas):
        return None
    serie = np.column_stack(columnas)
    if not np.isfinite(serie).all():
        return None
    origen = np.arange(n, dtype=float) if tiempos is None else np.asarray(tiempos, dtype=float)
    if origen.shape != (n,) or not np.isfinite(origen).all() or np.any(np.diff(origen) <= 0):
        return None
    # Se conserva el tiempo real cuando está disponible. Si falta, se usa el orden de los fotogramas
    destino = np.linspace(origen[0], origen[-1], puntos)
    return np.column_stack([np.interp(destino, origen, columna) for columna in serie.T])


# Convierte las señales en grados a fracciones de 180 para moderar su peso en el coste
def escalar_dtw(serie, canales):
    salida = np.array(serie, dtype=float, copy=True)
    salida[:, [nombre.endswith("_deg") for nombre in canales]] /= 180.0
    return salida


# Alinea la secuencia con cada plantilla dentro de una banda alrededor de la diagonal
def distancias_dtw(serie, plantillas, radio):
    """Calcula una distancia por referencia con el coste de la selección."""
    # El coste local compara cada pareja de instantes en todos los canales a la vez
    diferencia = serie[:, None, None, :] - plantillas.transpose(1, 0, 2)[None, :, :, :]
    # Cada celda de coste representa un par de instantes y contiene un valor por plantilla
    local = np.mean(diferencia ** 2, axis=-1)
    n, m, n_plantillas = local.shape
    acumulado = np.full((n + 1, m + 1, n_plantillas), np.inf)
    # La programación dinámica permite avanzar en una secuencia o en ambas, dentro de la banda
    acumulado[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - radio), min(m, i + radio) + 1):
            acumulado[i, j] = local[i - 1, j - 1] + np.minimum(
                acumulado[i - 1, j - 1], np.minimum(acumulado[i - 1, j], acumulado[i, j - 1])
            )
    # Se divide por el número de muestras de entrada y se aplica la raíz al coste cuadrático
    return np.sqrt(acumulado[-1, -1] / n)


# Resume las distancias a las referencias mediante la mediana
def distancia_dtw(serie, plantillas, radio):
    return float(np.median(distancias_dtw(serie, plantillas, radio)))


# Selecciona la mejor coincidencia de cada persona y promedia hasta tres por clase
def distancias_por_clase(serie, banco, radio):
    distancias = distancias_dtw(serie, np.asarray(banco["series"]), radio)
    return [
        np.mean(np.sort([distancias[inicio:fin].min() for inicio, fin in grupos])[:3])
        for grupos in banco["grupos"]
    ]


# Calcula la puntuación a partir de la distancia a la clase correcta o de su proporción entre clases
def puntuacion_dtw_clases(distancias, metodo):
    correcta, desviada = distancias
    if metodo == "relativo":
        return float(correcta / max(correcta + desviada, 1e-10))
    return float(correcta)


# Busca en validación el umbral que maximiza el F1 de las ejecuciones desviadas
def mejor_umbral(etiquetas, puntuaciones):
    etiquetas = np.asarray(etiquetas, dtype=int)
    puntuaciones = np.asarray(puntuaciones, dtype=float)
    if set(etiquetas) != {0, 1} or not np.isfinite(puntuaciones).all():
        raise ValueError("La calibración requiere puntuaciones válidas de las dos clases.")

    # Probamos los puntos en que cambia la clasificación con distancia >= umbral
    candidatos = np.unique(puntuaciones)
    predicciones = puntuaciones[:, None] >= candidatos
    aciertos_positivos = (predicciones & (etiquetas[:, None] == 1)).sum(axis=0)
    f1 = 2 * aciertos_positivos / (predicciones.sum(axis=0) + etiquetas.sum())
    # Si varios cortes dan el mismo F1, se elige el más alto, que exige mayor distancia para
    # marcar desviación
    return float(candidatos[np.flatnonzero(f1 == f1.max())[-1]])


# Prepara las señales y puntúa la secuencia completa con la variante DTW del modelo
def puntuar_repeticion(modelo, senales, tiempos=None):
    canales = modelo["canales"]
    serie = remuestrear(senales, canales, modelo["puntos"], tiempos)
    if serie is None:
        return None
    serie = escalar_dtw(serie, canales)
    if "banco_dtw" in modelo:
        distancias = distancias_por_clase(serie, modelo["banco_dtw"], modelo["radio"])
        return puntuacion_dtw_clases(distancias, modelo["metodo_dtw"])
    return distancia_dtw(serie, np.asarray(modelo["plantillas"]), modelo["radio"])


# Mide cuánto se aleja el ángulo máximo del valor típico de una ejecución correcta
def puntuar_base(modelo, senales):
    serie = np.asarray(valor_senal(senales, modelo["angulo_base"]))
    if serie.ndim != 1 or len(serie) < MIN_FOTOGRAMAS_VALIDOS or not np.isfinite(serie).all():
        return None
    return abs(float(serie.max()) - modelo["maximo_base_referencia"])


# Construye el modelo de un ejercicio con referencias de entrenamiento y umbrales de validación
def ajustar_ejercicio(codigo, canales, entrenamiento, validacion, ajustes):
    """Cada repetición aporta persona, etiqueta, duración y un diccionario de señales."""
    spec = EJERCICIOS[codigo]
    puntos = int(ajustes["puntos_por_repeticion"])
    radio = int(ajustes["radio_banda_en_puntos"])
    n_ref = int(ajustes["referencias_por_comparacion"])
    if puntos < 5 or not 0 <= radio < puntos or n_ref < 1:
        raise ValueError("Revisa los ajustes DTW del JSON de selección.")

    correctas = [rep for rep in entrenamiento if rep["etiqueta"] == 0]
    referencias = [(rep, remuestrear(rep["senales"], canales, puntos)) for rep in correctas]
    referencias = [(rep, serie) for rep, serie in referencias if serie is not None]
    if len({rep["persona"] for rep, _ in referencias}) < n_ref:
        raise ValueError(f"{codigo}: faltan participantes con referencias DTW válidas.")
    # Se priorizan ejecuciones de duración típica y se guarda una plantilla por participante
    duracion_mediana = np.median([rep["duracion"] for rep, _ in referencias])
    referencias.sort(key=lambda par: abs(par[0]["duracion"] - duracion_mediana))

    plantillas = {}
    for rep, serie in referencias:
        plantillas.setdefault(rep["persona"], escalar_dtw(serie, canales).tolist())
        if len(plantillas) == n_ref:
            break

    modelo = {
        "canales": list(canales),
        "puntos": puntos,
        "radio": radio,
        "plantillas": list(plantillas.values()),
        "personas_plantilla": list(plantillas),
        "angulo_base": spec.angulo_base,
        "n_correctas_train": len(correctas),
    }

    # El método base conserva la mediana de los máximos observados en entrenamiento
    picos = []
    for rep in correctas:
        serie = remuestrear(rep["senales"], (spec.angulo_base,), puntos)
        if serie is not None:
            picos.append(float(np.max(valor_senal(rep["senales"], spec.angulo_base))))
    if not picos:
        raise ValueError(f"{codigo}: no hay referencias válidas para el ángulo máximo.")
    modelo["maximo_base_referencia"] = float(np.median(picos))

    for nombre, puntuar in (("umbral", puntuar_repeticion), ("umbral_base", puntuar_base)):
        pares = []
        for rep in validacion:
            puntuacion = puntuar(modelo, rep["senales"])
            if puntuacion is not None:
                pares.append((rep["etiqueta"], puntuacion))
        if not pares:
            raise ValueError(f"{codigo}: faltan repeticiones de validación para {nombre}.")
        etiquetas, puntuaciones = zip(*pares)
        try:
            modelo[nombre] = mejor_umbral(etiquetas, puntuaciones)
        except ValueError as error:
            raise ValueError(f"{codigo} ({nombre}): {error}") from error

    if codigo in ("m03", "m05"):
        ajustar_banco_dtw(modelo, entrenamiento, validacion)
    modelo["feedback"] = ajustar_feedback(spec, correctas, puntos)
    return modelo


# Comprueba si un banco de ambas clases mejora el F1 del modelo en validación
def ajustar_banco_dtw(modelo, entrenamiento, validacion):
    """Compara bancos DTW usando solo los participantes de validación."""
    canales, puntos, radio = (modelo[k] for k in ("canales", "puntos", "radio"))
    grupos = [defaultdict(list), defaultdict(list)]
    for rep in entrenamiento:
        serie = remuestrear(rep["senales"], canales, puntos)
        if serie is not None:
            grupos[rep["etiqueta"]][rep["persona"]].append(escalar_dtw(serie, canales).tolist())
    if not all(grupos):
        return

    # Los intervalos de índices mantienen juntas las repeticiones de cada persona dentro de su clase
    banco = {"series": [], "grupos": [[], []]}
    for etiqueta, personas in enumerate(grupos):
        for series in personas.values():
            inicio = len(banco["series"])
            banco["series"].extend(series)
            banco["grupos"][etiqueta].append([inicio, len(banco["series"])])

    etiquetas, original, por_clase = [], [], []
    plantillas = np.asarray(modelo["plantillas"])
    for rep in validacion:
        serie = remuestrear(rep["senales"], canales, puntos)
        if serie is None:
            continue
        serie = escalar_dtw(serie, canales)
        etiquetas.append(rep["etiqueta"])
        original.append(distancia_dtw(serie, plantillas, radio))
        por_clase.append(distancias_por_clase(serie, banco, radio))

    y = np.asarray(etiquetas, dtype=bool)

    # Calcula el F1 de la clase desviada para este conjunto de puntuaciones
    def f1(puntuaciones, umbral):
        desviacion = np.asarray(puntuaciones) >= umbral
        return 2 * np.sum(desviacion & y) / (np.sum(desviacion) + np.sum(y))

    mejor = f1(original, modelo["umbral"])
    for metodo in ("proximidad", "relativo"):
        puntuaciones = [puntuacion_dtw_clases(d, metodo) for d in por_clase]
        umbral = mejor_umbral(etiquetas, puntuaciones)
        resultado = f1(puntuaciones, umbral)
        if resultado > mejor:
            mejor = resultado
            # Solo se sustituye el método del modelo cuando la alternativa mejora estrictamente el F1
            modelo.update(banco_dtw=banco, metodo_dtw=metodo, umbral=umbral)


# Aprende la fase típica y los intervalos de postura que dan lugar a cada indicación
def ajustar_feedback(spec, correctas, puntos):
    # Remuestrea las ejecuciones correctas para comparar el mismo tramo temporal
    def perfiles(nombres):
        series = [remuestrear(rep["senales"], nombres, puntos) for rep in correctas]
        return np.asarray([serie for serie in series if serie is not None])

    fase = perfiles(spec.fase)
    if len(fase) < 3:
        raise ValueError("Faltan repeticiones correctas para aprender la trayectoria de fase.")
    centro = np.median(fase, axis=0)
    # Los percentiles delimitan la dispersión de la postura en cada punto de la fase
    q10, q90 = np.quantile(fase, (.10, .90), axis=0)
    recorrido = np.ptp(centro, axis=0)
    pisos = np.asarray([MARGEN_ANGULO if nombre.endswith("_deg") else MARGEN_RELATIVO for nombre in spec.fase])
    # La escala de fase tiene un mínimo por unidad para que las señales casi constantes no dominen el error
    escala = np.maximum.reduce([np.median(q90 - q10, axis=0), recorrido * .25, pisos])
    duraciones = np.array([rep["duracion"] for rep in correctas])
    mediana = float(np.median(duraciones))
    reglas = []
    for regla in spec.reglas:
        series = perfiles((regla.senal,))
        if len(series) < 3:
            continue
        bajo, alto = np.quantile(series[:, :, 0], (.10, .90), axis=0)
        margen = MARGEN_ANGULO if regla.senal.endswith("_deg") else MARGEN_RELATIVO
        # Los rangos de cada fase se amplían con un margen y se guarda una escala para comparar excesos
        reglas.append({
            **vars(regla), "bajo": (bajo - margen).tolist(), "alto": (alto + margen).tolist(),
            "escala": np.maximum(alto - bajo, margen).tolist(),
        })
    if not reglas:
        raise ValueError("Faltan trayectorias válidas para ajustar los avisos.")

    return {
        "senales_fase": list(spec.fase), "centro": centro.tolist(), "escala": escala.tolist(),
        "duracion_min": max(.3, min(float(np.quantile(duraciones, .10)), mediana * .65)),
        "duracion_max": max(float(np.quantile(duraciones, .90)), mediana * 1.50, .5),
        "reglas": reglas,
    }


# Evalúa repeticiones ya delimitadas y genera avisos a partir de sus señales
class AsistenteMovilidad:
    """Inicio, recepción de fotogramas y cierre de una repetición ya delimitada."""

    # Inicializa la configuración o el estado que se conservará entre fotogramas
    def __init__(self, modelos, permanencia_s=.20, pausa_max_s=.25, cobertura_min=.90):
        self.modelos = modelos
        self.permanencia_s = permanencia_s
        self.pausa_max_s = pausa_max_s
        self.cobertura_min = cobertura_min
        self.codigo = None

    # Carga los modelos guardados y comprueba la versión del archivo
    @classmethod
    def desde_json(cls, ruta, **opciones):
        with open(ruta, encoding="utf-8") as fichero:
            datos = json.load(fichero)
        if datos["version"] != 1:
            raise ValueError("Versión de modelo desconocida.")
        return cls(datos["ejercicios"], **opciones)

    # Selecciona el ejercicio y reinicia el estado de la sesión anterior
    def iniciar(self, codigo):
        self.modelo = self.modelos[codigo]
        self.codigo = codigo
        self.fase = 0
        # La señal pendiente debe durar lo suficiente antes de activar un aviso
        self._pendiente = None
        self._activo = None
        self._tiempos = []
        self._observadas = []
        self._pose = None
        self._hubo_aviso = False
        self._lado_brazo = None
        self._elevacion_maxima = 0.
        self._brazo_bajando = False
        self._brazo_terminado = False
        if codigo == "m05":
            # Para la webcam, el tiempo de espera al inicio no indica en qué fase está el brazo
            referencia = np.max(self.modelo["feedback"]["centro"], axis=1)
            n = len(referencia)
            self._reposo_brazo = float(np.quantile(referencia, .10))
            self._recorrido_brazo = max(30., float(referencia.max()) - self._reposo_brazo)
            sobre_pico = np.flatnonzero(referencia >= referencia.max() - .05 * self._recorrido_brazo)
            self._fase_pico_brazo = float(np.clip(np.median(sobre_pico) / (n - 1), .35, .65))

    # Comprueba que se haya iniciado una repetición antes de usarla
    def _exigir_repeticion(self):
        if self.codigo is None:
            raise RuntimeError("Llama a iniciar(codigo) antes de procesar una repetición.")

    # Construye una respuesta de espera o de falta de señal
    def _respuesta_gris(self, mensaje):
        self._pendiente = None
        self._activo = None
        return {"estado": "gris", "fase": None, "zona": None, "mensaje": mensaje}

    # Busca el tramo de la referencia compatible con las medidas y el tiempo transcurrido
    def _estimar_fase(self, senales, transcurrido):
        perfil = self.modelo["feedback"]
        medidas = np.asarray([valor_senal(senales, k) for k in perfil["senales_fase"]], dtype=float)
        if not np.isfinite(medidas).all():
            return None

        centro = np.asarray(perfil["centro"])
        ultimo = len(centro) - 1
        # Se acota la búsqueda con las duraciones de referencia y se conserva la fase anterior como límite inferior
        temprano = transcurrido / perfil["duracion_max"]
        tardio = transcurrido / perfil["duracion_min"]
        primero = max(self.fase, min(ultimo, int(max(0., temprano - .20) * ultimo)))
        limite = max(primero, min(ultimo, int((tardio + .12) * ultimo)))
        opciones = np.arange(primero, limite + 1)
        # Se compara la postura con cada fase candidata en unidades de su variabilidad habitual
        residuo = np.sqrt(np.mean(((centro[opciones] - medidas) / perfil["escala"]) ** 2, axis=1))
        tiempo_central = min(1., (temprano + tardio) / 2)
        # El coste combina cercanía de la postura y cercanía al progreso esperado según el reloj
        coste = residuo + .60 * np.abs(opciones / ultimo - tiempo_central)
        mejor = int(np.argmin(coste))
        # Una coincidencia temporal con postura muy alejada se considera insuficiente para asignar fase
        if residuo[mejor] > 2.5:
            return None
        return int(opciones[mejor])

    # Estima la fase de la elevación lateral y sigue el lado que realiza el gesto
    def _fase_elevacion_lateral(self, senales):
        elevaciones = {
            "izq": float(valor_senal(senales, BRAZO_IZQ)),
            "der": float(valor_senal(senales, BRAZO_DER)),
        }
        elegibles = [lado for lado, angulo in elevaciones.items() if np.isfinite(angulo)]
        if self._lado_brazo is not None:
            elegibles = [lado for lado in elegibles if lado == self._lado_brazo]
        if not elegibles:
            return None, "No se ve el brazo. Mantén visibles el hombro y el codo."

        # Se fija el lado al comenzar la elevación para evitar que el seguimiento salte de brazo
        lado = max(elegibles, key=elevaciones.get)
        elevacion = max(0., elevaciones[lado] - self._reposo_brazo)
        if self._lado_brazo is None:
            if elevacion < 15.:
                return None, "Levanta el brazo hacia el lado."
            self._lado_brazo = lado

        self._elevacion_maxima = max(self._elevacion_maxima, elevacion)
        # Una caída de diez grados desde el máximo marca la bajada. El retorno cerca del reposo cierra el gesto
        if self._elevacion_maxima - elevacion >= 10.:
            self._brazo_bajando = True
        if self._brazo_bajando and elevacion <= 8.:
            self._brazo_terminado = True
        if self._brazo_terminado:
            return None, "Movimiento completado. Pulsa Terminar repetición."

        pico = self._fase_pico_brazo
        if self._brazo_bajando:
            # La bajada ocupa el tramo desde el pico de la referencia hasta el final de la repetición
            progreso = 1. - (1. - pico) * elevacion / self._elevacion_maxima
        else:
            progreso = pico * min(1., elevacion / self._recorrido_brazo)
        fase = round(progreso * (self.modelo["puntos"] - 1))
        return max(self.fase, fase), None

    # Procesa una muestra y actualiza el estado del movimiento o el aviso en curso
    def actualizar(self, senales, tiempo_s, pose_fiable=True):
        """Recibe señales con la misma definición y unidades del preprocesamiento."""
        self._exigir_repeticion()
        tiempo_s = float(tiempo_s)
        if not np.isfinite(tiempo_s) or (self._tiempos and tiempo_s <= self._tiempos[-1]):
            raise ValueError("Usa tiempos finitos y estrictamente crecientes dentro de la repetición.")

        # Se registra también la pérdida de pose para poder comprobar la cobertura al cerrar
        salto = self._tiempos and tiempo_s - self._tiempos[-1] > self.pausa_max_s
        self._tiempos.append(tiempo_s)
        self._observadas.append([
            float(valor_senal(senales, nombre)) if pose_fiable else np.nan
            for nombre in self.modelo["canales"]
        ])
        if salto:
            self._pendiente = None
            self._activo = None
        if not pose_fiable:
            return self._respuesta_gris("No se ve bien la postura.")

        mensaje = "Buscando la fase del ejercicio."
        if self.codigo == "m05":
            fase, mensaje = self._fase_elevacion_lateral(senales)
        else:
            fase = self._estimar_fase(senales, tiempo_s - self._tiempos[0])
        if fase is None:
            return self._respuesta_gris(mensaje)

        self.fase = fase
        # Solo se comprueban las reglas previstas para el tramo actual del gesto
        progreso = fase / (self.modelo["puntos"] - 1)
        reglas = [r for r in self.modelo["feedback"]["reglas"] if r["inicio"] <= progreso <= r["fin"]]
        if not reglas:
            return self._respuesta_gris("Esperando el tramo del movimiento que se evalúa.")

        candidatas = []
        n_validas = 0
        for regla in reglas:
            nombre = regla["senal"]
            if self.codigo == "m05" and nombre == "codo_brazo_elevado_deg":
                nombre = f"{self._lado_brazo}_codo_flexion_deg"
            valor = float(valor_senal(senales, nombre))
            if not np.isfinite(valor):
                continue
            n_validas += 1
            exceso = 0.
            if regla["sentido"] in ("alto", "ambos"):
                exceso = max(exceso, valor - regla["alto"][fase])
            if regla["sentido"] in ("bajo", "ambos"):
                exceso = max(exceso, regla["bajo"][fase] - valor)
            if exceso > 0.:
                candidatas.append((exceso / regla["escala"][fase], regla))

        # Para indicar que la postura está bien deben estar disponibles todas las medidas de las reglas activas
        if not n_validas or (not candidatas and n_validas < len(reglas)):
            return self._respuesta_gris("Faltan medidas para valorar la postura.")

        # Se prioriza el exceso relativo más grande y se exige que el aviso persista
        aviso = max(candidatas, key=lambda par: par[0])[1] if candidatas else None
        clave = aviso["senal"] if aviso else "verde"
        if self._pendiente is None or self._pendiente[0] != clave:
            self._pendiente = (clave, tiempo_s)

        # La permanencia filtra cambios breves antes de que el aviso se haga visible
        if tiempo_s - self._pendiente[1] >= self.permanencia_s:
            self._activo = clave

        if aviso and self._activo == clave:
            self._hubo_aviso = True
            return {"estado": "rojo", "fase": progreso, "zona": aviso["zona"], "mensaje": aviso["mensaje"]}
        if not aviso and self._activo == "verde":
            return {"estado": "verde", "fase": progreso, "zona": None, "mensaje": "Bien, sigue así."}
        return {"estado": "gris", "fase": progreso, "zona": None, "mensaje": "Comprobando la postura."}

    # Devuelve el resultado del ejercicio con la información acumulada
    def terminar(self):
        """Clasifica la repetición completa si hay señal suficiente."""
        self._exigir_repeticion()
        sin_elevacion = self.codigo == "m05" and self._lado_brazo is None
        self.codigo = None
        respuesta = {"estado": "sin_evaluar", "distancia": None, "hubo_aviso": self._hubo_aviso}
        if sin_elevacion or len(self._tiempos) < MIN_FOTOGRAMAS_VALIDOS:
            return respuesta

        tiempos = np.asarray(self._tiempos)
        valores = np.asarray(self._observadas)
        validas = np.isfinite(valores).all(axis=1)
        if validas.mean() < self.cobertura_min or validas.sum() < MIN_FOTOGRAMAS_VALIDOS:
            return respuesta

        # Una cobertura alta puede ocultar un hueco largo. Se comprueba también su duración
        t_validos = tiempos[validas]
        if (t_validos[0] - tiempos[0] > self.pausa_max_s
                or tiempos[-1] - t_validos[-1] > self.pausa_max_s
                or np.max(np.diff(t_validos)) > self.pausa_max_s):
            return respuesta

        senales = dict(zip(self.modelo["canales"], valores[validas].T))
        distancia = puntuar_repeticion(self.modelo, senales, t_validos)
        # El veredicto de la repetición se decide por la distancia DTW al cierre
        estado = "desviacion" if distancia >= self.modelo["umbral"] else "referencia"
        return {"estado": estado, "distancia": distancia, "hubo_aviso": self._hubo_aviso}

    # Adapta las articulaciones 3D a las señales que usa el evaluador
    def actualizar_3d(self, puntos, tiempo_s, pose_fiable=True):
        """Adapta un fotograma 3D con Y arriba y posiciones en un marco fijo."""
        self._exigir_repeticion()
        if not pose_fiable:
            return self.actualizar({}, tiempo_s, pose_fiable=False)
        if self._pose is None:
            self._pose = Normalizador3D()
        senales = self._pose.extraer(puntos)
        if senales is None:
            return self.actualizar({}, tiempo_s, pose_fiable=False)
        return self.actualizar(senales, tiempo_s)


# Las mismas coordenadas y medidas que en Preprocesamiento_dataset.ipynb
ARTICULACIONES = [
    "pelvis", "columna", "pecho", "cuello", "cabeza", "punta_cabeza",
    "clavicula_izq", "hombro_izq", "codo_izq", "mano_izq",
    "clavicula_der", "hombro_der", "codo_der", "mano_der",
    "cadera_izq", "rodilla_izq", "tobillo_izq", "punta_pie_izq",
    "cadera_der", "rodilla_der", "tobillo_der", "punta_pie_der",
]
J = {nombre: i for i, nombre in enumerate(ARTICULACIONES)}


# Calcula en grados el ángulo entre dos vectores
def angulo_entre(a, b):
    divisor = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    coseno = np.divide(np.sum(a * b, axis=-1), divisor, out=np.full(divisor.shape, np.nan), where=divisor > 1e-8)
    # El recorte evita que el redondeo numérico deje al coseno fuera del dominio del arcocoseno
    return np.rad2deg(np.arccos(np.clip(coseno, -1, 1)))

# Extrae ángulos, alturas y desplazamientos a partir del esqueleto normalizado
def _obtener_senales_3d(puntos, desplazamiento):
    # Creamos un diccionario para acceder fácilmente a las coordenadas de cada articulación
    punto = {nombre: puntos[:, i] for nombre, i in J.items()}

    # Definimos los ejes de referencia del cuerpo para calcular las inclinaciones y movimientos
    vertical = np.array([0.0, 1.0, 0.0])
    torso = punto["pecho"] - punto["pelvis"]
    linea_hombros = punto["hombro_der"] - punto["hombro_izq"]

    # Calculamos los ejes lateral y de profundidad a partir de la posición de los hombros
    lateral = linea_hombros - np.sum(linea_hombros * vertical, axis=1)[:, None] * vertical
    norma_lateral = np.linalg.norm(lateral, axis=1, keepdims=True)
    lateral = np.divide(lateral, norma_lateral, out=np.full_like(lateral, np.nan), where=norma_lateral > 1e-8)
    # El producto vectorial da el eje perpendicular a la vertical y a la línea lateral de los hombros
    profundidad = np.cross(lateral, vertical)

    # Calculamos la inclinación lateral del tronco respecto a los ejes de referencia
    inclinacion_lateral = np.rad2deg(np.arctan2(np.sum(torso * lateral, axis=1), np.sum(torso * vertical, axis=1)))

    # Obtenemos las primeras señales, relacionadas con la postura general y el movimiento de la pelvis y los pies
    senales = {
        "tronco_inclinacion_deg": angulo_entre(torso, vertical),
        "tronco_lateral_abs_deg": np.abs(inclinacion_lateral),
        "pelvis_altura_rel": desplazamiento[:, 1],
        "pelvis_desplazamiento_horizontal_rel": np.linalg.norm(desplazamiento[:, [0, 2]], axis=1),
        "pies_separacion_rel": np.linalg.norm(punto["tobillo_der"] - punto["tobillo_izq"], axis=1),
        "pies_diferencia_altura_rel": np.abs(punto["tobillo_der"][:, 1] - punto["tobillo_izq"][:, 1]),
    }

    # Guardamos las medidas de ambos lados para calcular después sus valores mínimos y máximos
    pares = defaultdict(list)

    for lado in ("izq", "der"):
        # Usamos las articulaciones necesarias para analizar los brazos y las piernas de cada lado
        hombro, codo, mano, cadera, rodilla, tobillo = (punto[f"{nombre}_{lado}"] for nombre in ("hombro", "codo", "mano", "cadera", "rodilla", "tobillo"))

        brazo = codo - hombro
        antebrazo = mano - codo

        # Calculamos los ángulos y desplazamientos de las articulaciones de cada lado
        medidas = {
            "brazo_elevacion_deg": angulo_entre(brazo, -torso),
            "brazo_profundidad_rel": np.sum(brazo * profundidad, axis=1),
            "brazo_lateral_rel": np.abs(np.sum(brazo * lateral, axis=1)),
            # Se usa el complemento del ángulo interno para que un codo recto tenga una flexión cercana a cero
            "codo_flexion_deg": 180 - angulo_entre(-brazo, antebrazo),
            "antebrazo_vertical_deg": angulo_entre(antebrazo, vertical),
            "antebrazo_profundidad_rel": np.sum(antebrazo * profundidad, axis=1),
            "mano_altura_rel": mano[:, 1],
            "cadera_flexion_geom_deg": angulo_entre(rodilla - cadera, -torso),
            "rodilla_flexion_deg": 180 - angulo_entre(cadera - rodilla, tobillo - rodilla),
            "rodilla_altura_rel": rodilla[:, 1],
            "tobillo_altura_rel": tobillo[:, 1],
        }

        # Añadimos las medidas calculadas a las señales y guardamos los valores de cada lado
        for nombre, valores in medidas.items():
            senales[f"{lado}_{nombre}"] = valores
            pares[nombre].append(valores)

    # Calculamos el mínimo y el máximo entre el lado izquierdo y el derecho para cada medida
    for nombre, (izq, der) in pares.items():
        senales[f"bilateral_min_{nombre}"] = np.minimum(izq, der)
        senales[f"bilateral_max_{nombre}"] = np.maximum(izq, der)

    return senales


# Prepara poses 3D en una escala corporal común y conserva la referencia inicial
class Normalizador3D:
    """Acepta un diccionario con las articulaciones del preprocesamiento."""

    # Inicializa la configuración o el estado que se conservará entre fotogramas
    def __init__(self):
        self.origen_pelvis = None
        self.escala = None

    # Transforma un fotograma al marco corporal y devuelve las medidas disponibles
    def extraer(self, articulaciones):
        puntos = np.asarray([articulaciones.get(nombre, (np.nan, np.nan, np.nan)) for nombre in ARTICULACIONES], dtype=float)
        pelvis = puntos[J["pelvis"]]
        torso = puntos[J["pecho"]] - pelvis
        if not np.isfinite(torso).all():
            return None

        # La longitud inicial del torso se conserva como unidad durante la sesión
        if self.escala is None:
            escala = float(np.linalg.norm(torso))
            if escala <= 1e-8:
                return None
            self.escala = escala
            self.origen_pelvis = pelvis.copy()

        # Se separan la postura centrada en la pelvis y el desplazamiento de la pelvis desde el inicio
        centrado = (puntos - pelvis) / self.escala
        desplazamiento = (pelvis - self.origen_pelvis) / self.escala
        senales = _obtener_senales_3d(centrado[None, :, :], desplazamiento[None, :])
        return {nombre: float(serie[0]) for nombre, serie in senales.items()}


# Evaluación interactiva: no se confunde una postura intermedia con un éxito
# Los objetivos se obtienen de las trayectorias correctas del modelo existente
OBJETIVOS_DIRECTO = {
    "m01": (ALTURA, "min", "Baja un poco más en la sentadilla."),
    "m02": (ALTURA, "min", "Flexiona más la pierna de apoyo."),
    "m03": (ALTURA, "min", "Baja lentamente hasta sentarte."),
    "m04": (CADERA, "max", "Eleva más la pierna."),
    "m05": (BRAZO, "max", "Eleva el brazo hacia el lado."),
    "m06": ("profundidad_brazo", "excursion", "Lleva el brazo hacia atrás."),
    "m07": (BRAZO, "max", "Eleva el brazo en diagonal hacia delante."),
}

# Clase de geometría interactiva que aporta objetivos, comprobaciones y avisos
class EvaluadorDirecto:
    """Comprueba la postura objetivo durante un segundo continuo.

    Usa las referencias aprendidas del JSON; DTW queda para evaluar secuencias
    completas en el notebook, no para decidir si una postura sostenida es válida.
    """
    # Inicializa la configuración o el estado que se conservará entre fotogramas
    def __init__(self, modelos, permanencia=1.0, pausa_max=1.0):
        self.modelos = modelos
        self.permanencia = permanencia
        self.pausa_max = pausa_max
        self.codigo = None

    # Selecciona el ejercicio y reinicia el estado de la sesión anterior
    def iniciar(self, codigo):
        self.codigo = codigo
        self.modelo = self.modelos[codigo]
        self.pose = Normalizador3D()
        self.desde = self.ultimo = None
        self.completado = False
        self.reposo = None
        self.lado = None
        self.sentado = False
        self.senal, self.sentido, self.indicacion = OBJETIVOS_DIRECTO[codigo]
        perfil = self.modelo["feedback"]
        centro = np.asarray(perfil["centro"], dtype=float)
        nombres = perfil["senales_fase"]
        if self.senal == BRAZO:
            trayectoria = np.max(centro, axis=1)
        elif self.sentido == "excursion":
            # Las dos columnas representan los extremos bilaterales de profundidad
            cambios = centro - centro[0]
            fila, columna = np.unravel_index(np.argmax(np.abs(cambios)), cambios.shape)
            self.columna = columna
            self.signo = 1. if cambios[fila, columna] >= 0 else -1.
            trayectoria = self.signo * cambios[:, columna]
        else:
            trayectoria = centro[:, nombres.index(self.senal)]
        self.direccion = -1. if self.sentido == "min" else 1.
        # Se usa el signo de la dirección para que avanzar hacia el objetivo aumente el recorrido
        recorrido = self.direccion * (trayectoria - trayectoria[0])
        # Para pelvis y profundidad se compara el cambio respecto al inicio
        self.relativo = self.senal == ALTURA or self.sentido == "excursion"
        self.pico = int(np.argmax(recorrido))
        self.amplitud = float(recorrido[self.pico])
        self.objetivo = float(trayectoria[self.pico])
        if self.senal == BRAZO:
            self.objetivo = float(self.modelo["maximo_base_referencia"])
            self.amplitud = max(self.amplitud, self.objetivo - float(trayectoria[0]))
        # La tolerancia combina un mínimo en las unidades de la señal con una fracción de la amplitud de referencia
        margen = 8. if self.senal.endswith("_deg") else .06
        self.tolerancia = max(margen, .15 * self.amplitud)
        self.reglas = perfil["reglas"]
        self.nombres_fase = nombres

    # Empaqueta el estado visual, el mensaje, la fase y la zona para la interfaz
    def _respuesta(self, estado, mensaje, fase=0., zona=None):
        return {"estado": estado, "mensaje": mensaje, "fase": float(fase),
                "zona": zona, "completado": self.completado}

    # Adapta las articulaciones 3D a las señales que usa el evaluador
    def actualizar_3d(self, puntos, tiempo_s, pose_fiable=True):
        senales = self.pose.extraer(puntos) if pose_fiable else None
        return self.actualizar(senales or {}, tiempo_s, senales is not None)

    # Procesa una muestra y actualiza el estado del movimiento o el aviso en curso
    def actualizar(self, senales, tiempo_s, pose_fiable=True):
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        if self.ultimo is not None and tiempo_s - self.ultimo > self.pausa_max:
            self.desde = None
        self.ultimo = tiempo_s
        # Reinicia la permanencia y devuelve una corrección inmediata
        def fallo(mensaje, zona=None):
            self.desde = None
            return self._respuesta("rojo", mensaje, zona=zona)
        if not pose_fiable:
            return fallo("Colócate en el encuadre para que pueda ver tu postura.")
        if self.codigo == "m05":
            return self._evaluar_brazo_lateral(senales, tiempo_s, fallo)
        if self.senal == BRAZO:
            medidas = {lado: float(valor_senal(senales, f"{lado}_brazo_elevacion_deg")) for lado in ("izq", "der")}
            if self.lado is None:
                validas = {k:v for k,v in medidas.items() if np.isfinite(v)}
                if validas and max(validas.values()) >= 20:
                    self.lado = max(validas, key=validas.get)
            valor = medidas.get(self.lado, max((v for v in medidas.values() if np.isfinite(v)), default=np.nan))
        elif self.sentido == "excursion":
            valor = self.signo * float(valor_senal(senales, self.nombres_fase[self.columna]))
        else:
            valor = float(valor_senal(senales, self.senal))
        if not np.isfinite(valor):
            return fallo("No se ven todas las articulaciones necesarias. Ajusta el encuadre.")
        if self.reposo is None:
            self.reposo = valor
        # Para las señales relativas se mide desde el reposo. Para las demás se orienta la distancia al objetivo
        progreso = self.direccion * (valor - self.reposo) if self.relativo else self.direccion * (valor - self.objetivo) + self.amplitud
        if self.amplitud <= 1e-6:
            return fallo("La referencia no tiene suficiente movimiento para evaluar este ejercicio.")
        minimo = max(.65 * self.amplitud, self.amplitud - self.tolerancia)
        if self.codigo == "m03" and self.sentado:
            rodilla = float(valor_senal(senales, RODILLA))
            tronco = float(valor_senal(senales, TRONCO))
            if not np.isfinite([rodilla, tronco]).all():
                return fallo("Mantén las piernas y el tronco visibles.")
            if abs(valor - self.reposo) > self.tolerancia or rodilla > 25 or tronco > 25:
                return fallo("Levántate lentamente hasta quedar de pie.")
            if self.desde is None:
                self.desde = tiempo_s
            mantenido = (tiempo_s - self.desde) / self.permanencia
            if mantenido >= 1.:
                self.completado = True
                return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
            return self._respuesta("rojo", "Bien, mantente de pie un instante.", mantenido)
        if progreso < minimo:
            return fallo(self.indicacion)
        if self.codigo in ("m01", "m02", "m03"):
            rodilla = float(valor_senal(senales, RODILLA))
            if not np.isfinite(rodilla) or rodilla < 35:
                return fallo("Flexiona más las rodillas y mantén las piernas visibles.")
        # Evalúa las reglas en la postura objetivo, no según el tiempo transcurrido
        for regla in self.reglas:
            n = len(regla["alto"])
            fase = self.pico / max(1, len(self.modelo["feedback"]["centro"]) - 1)
            # El índice se limita al tramo de fase para el que se ajustó la regla de postura
            indice = round(np.clip(fase, regla["inicio"], regla["fin"]) * (n - 1))
            nombre = regla["senal"]
            if nombre == "codo_brazo_elevado_deg" and self.lado:
                nombre = f"{self.lado}_codo_flexion_deg"
            medida = float(valor_senal(senales, nombre))
            if not np.isfinite(medida):
                return fallo("No se ve bien la articulación que estoy evaluando.")
            if ((regla["sentido"] in ("alto", "ambos") and medida > regla["alto"][indice]) or
                (regla["sentido"] in ("bajo", "ambos") and medida < regla["bajo"][indice])):
                return fallo(regla["mensaje"], regla["zona"])
        # Comprobaciones de dirección para no confundir elevación frontal y lateral
        if self.codigo in ("m05", "m07") and self.lado:
            lateral = float(valor_senal(senales, f"{self.lado}_brazo_lateral_rel"))
            profundidad = float(valor_senal(senales, f"{self.lado}_brazo_profundidad_rel"))
            if not np.isfinite([lateral, profundidad]).all():
                return fallo("Mantén visible el brazo elevado.")
            if self.codigo == "m05" and lateral < abs(profundidad):
                return fallo("Eleva el brazo hacia el lado, no hacia delante.")
            if self.codigo == "m07" and (lateral < .08 or abs(profundidad) < .06):
                return fallo("Eleva el brazo en diagonal hacia delante.")
        if self.desde is None:
            self.desde = tiempo_s
        mantenido = (tiempo_s - self.desde) / self.permanencia
        if mantenido >= 1.:
            if self.codigo == "m03":
                self.sentado = True
                self.desde = None
                return self._respuesta("rojo", "Ahora levántate lentamente.")
            self.completado = True
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        return self._respuesta("rojo", "Bien, mantén esa postura un instante.", mantenido)

    # Procesa la elevación lateral del brazo a partir de las articulaciones visibles
    def actualizar_brazo_2d(self, pixeles, tiempo_s):
        """M05 frente a la cámara: hombro, codo y muñeca en píxeles."""
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        if self.ultimo is not None and tiempo_s - self.ultimo > 1.5:
            self.desde = None
        self.ultimo = tiempo_s
        candidatos = []
        for lado, ids in (("izq", (11, 13, 15)), ("der", (12, 14, 16))):
            if not all(i in pixeles for i in ids):
                continue
            h, c, m = (np.asarray(pixeles[i], dtype=float) for i in ids)
            brazo, antebrazo = c-h, m-c
            if min(np.linalg.norm(brazo), np.linalg.norm(antebrazo)) < 8:
                continue
            angulo = float(angulo_entre(brazo, np.array([0., 1.])))
            flexion = float(angulo_entre(brazo, antebrazo))
            error = max(0., 70-angulo, angulo-110, flexion-35)
            candidatos.append((error, lado, angulo, flexion))
        if not candidatos:
            self.desde = None
            return self._respuesta("rojo", "No veo el hombro, codo y muñeca. Aléjate un poco de la cámara.")
        error, lado, angulo, flexion = min(candidatos, key=lambda x: (x[0], x[1] != self.lado))
        if not all(i in pixeles for i in (11, 12, 23, 24)):
            self.desde = None
            return self._respuesta("gris", "Mantén el tronco y ambos hombros visibles.")
        pecho = (np.asarray(pixeles[11]) + pixeles[12]) / 2
        pelvis = (np.asarray(pixeles[23]) + pixeles[24]) / 2
        inclinacion = float(angulo_entre(pecho - pelvis, np.array([0., -1.])))
        if not np.isfinite(inclinacion):
            self.desde = None
            return self._respuesta("gris", "Mantén el tronco visible.")
        if angulo >= 30 and inclinacion > 25:
            self.desde = None
            return self._respuesta("rojo", "Endereza el tronco.", zona="tronco")
        if angulo >= 30 and flexion > 35:
            self.desde = None
            return self._respuesta("rojo", "Estira el codo.", zona="codo_elevado")
        if angulo < 70:
            self.desde = None
            return self._respuesta("gris", "Eleva el brazo hacia el lado hasta la altura del hombro.")
        if angulo > 110:
            self.desde = None
            return self._respuesta("rojo", "Baja un poco el brazo.")
        if self.desde is None or self.lado != lado:
            self.desde = tiempo_s
            self.lado = lado
            self.fotogramas_correctos = 0
        self.fotogramas_correctos += 1
        progreso = min(1., (tiempo_s-self.desde)/self.permanencia)
        if progreso >= 1. and self.fotogramas_correctos >= 3:
            self.completado = True
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        return self._respuesta("rojo", "Postura correcta. Mantén el brazo elevado.", progreso)

    # Procesa la extensión hacia atrás del hombro observada de perfil
    def actualizar_extension_2d(self, pixeles, tiempo_s):
        """M06 de perfil, en cualquiera de los dos sentidos."""
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        if self.ultimo is not None and tiempo_s - self.ultimo > 1.5:
            self.desde = None
        self.ultimo = tiempo_s

        # Reinicia la permanencia y devuelve una corrección inmediata
        def fallo(mensaje):
            self.desde = None
            return self._respuesta("rojo", mensaje)

        # Si la cara y los pies quedan fuera, se usa el perfil que indica la interfaz
        direccion = direccion_perfil(pixeles) or 1.
        candidatos = []
        for lado, ids in (("izq", (11, 13, 15, 23)), ("der", (12, 14, 16, 24))):
            if not all(i in pixeles for i in ids):
                continue
            h, c, m, pelvis = (np.asarray(pixeles[i], dtype=float) for i in ids)
            brazo, antebrazo, torso = c-h, m-c, pelvis-h
            if not np.isfinite([brazo, antebrazo, torso]).all():
                continue
            if min(np.linalg.norm(brazo), np.linalg.norm(antebrazo), np.linalg.norm(torso)) < 8:
                continue
            abajo = torso / np.linalg.norm(torso)
            atras = direccion * np.array([-abajo[1], abajo[0]])
            extension = float(np.degrees(np.arctan2(np.dot(brazo, atras), np.dot(brazo, abajo))))
            flexion = float(angulo_entre(brazo, antebrazo))
            inclinacion = float(angulo_entre(torso, np.array([0., 1.])))
            mensaje = None
            if inclinacion > 25:
                mensaje = "Mantén el tronco erguido."
            elif flexion > 35:
                mensaje = "Estira el codo."
            elif extension < EXTENSION_MIN_HOMBRO:
                lado_pantalla = "izquierda" if direccion > 0 else "derecha"
                mensaje = f"Lleva la mano hacia atrás ({lado_pantalla} de la pantalla), con el codo recto."
            elif extension > 70:
                mensaje = "Baja un poco el brazo, sin forzar."
            candidatos.append((mensaje is not None, abs(extension - 15.), lado, mensaje))
        if not candidatos:
            return fallo("Ponte de perfil y mantén visibles el hombro, el codo, la muñeca y la cadera.")
        _, _, lado, mensaje = min(candidatos)
        if mensaje:
            return fallo(mensaje)
        if self.desde is None or self.lado != lado:
            self.desde = tiempo_s
            self.lado = lado
            self.fotogramas_correctos = 0
        self.fotogramas_correctos += 1
        progreso = min(1., (tiempo_s-self.desde)/self.permanencia)
        if progreso >= 1. and self.fotogramas_correctos >= 3:
            self.completado = True
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        return self._respuesta("gris", "Mantén el brazo hacia atrás un instante.", progreso)

    # Procesa la elevación de la pierna recta y comprueba la postura de perfil
    def actualizar_pierna_2d(self, pixeles, tiempo_s):
        """M04: elevación frontal de pierna recta, de perfil."""
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        if self.ultimo is not None and tiempo_s - self.ultimo > 2.5:
            self.desde = None
        self.ultimo = tiempo_s

        # Reinicia la permanencia y devuelve una corrección inmediata
        def fallo(mensaje):
            self.desde = None
            return self._respuesta("rojo", mensaje)

        # Los pies y la nariz permiten reconocer hacia dónde mira la persona
        sentidos = []
        for talon, punta in ((29, 31), (30, 32)):
            if talon in pixeles and punta in pixeles:
                delta = pixeles[punta][0] - pixeles[talon][0]
                if abs(delta) >= 5:
                    sentidos.append(delta)
        if 0 in pixeles:
            for oreja in (7, 8):
                if oreja in pixeles:
                    delta = pixeles[0][0] - pixeles[oreja][0]
                    if abs(delta) >= 8:
                        sentidos.append(delta)
        direccion = 1. if not sentidos or np.median(sentidos) >= 0 else -1.
        candidatos = []
        for lado, ids in (("izq", (11, 23, 25, 27)), ("der", (12, 24, 26, 28))):
            h_id, c_id, r_id, t_id = ids
            if not all(i in pixeles for i in (c_id, r_id, t_id)):
                continue
            c, r, t = (np.asarray(pixeles[i], dtype=float) for i in (c_id, r_id, t_id))
            muslo, pierna = r-c, t-r
            if min(np.linalg.norm(muslo), np.linalg.norm(pierna)) < 6:
                continue
            h = pixeles.get(h_id, pixeles.get(12 if h_id == 11 else 11))
            inclinacion = 0.
            if h is not None:
                torso = c-np.asarray(h, dtype=float)
                if np.linalg.norm(torso) >= 6:
                    inclinacion = float(angulo_entre(torso, np.array([0., 1.])))
            completa = t-c
            elevacion = float(np.degrees(np.arctan2(direccion*completa[0], completa[1])))
            flexion = float(angulo_entre(muslo, pierna))
            mensaje = None
            if not np.isfinite([elevacion, flexion, inclinacion]).all():
                continue
            if elevacion < ELEVACION_MIN_PIERNA:
                mensaje = "Eleva un poco más la pierna hacia delante."
            elif flexion > 32:
                mensaje = "Mantén la rodilla más recta."
            elif inclinacion > 30:
                mensaje = "Mantén el tronco erguido."
            candidatos.append((mensaje is not None, lado != self.lado, -elevacion, lado, mensaje))
        if not candidatos:
            return fallo("Aléjate un poco: deben verse la cadera, la rodilla y el tobillo.")
        validos = [c for c in candidatos if not c[0]]
        if not validos:
            return fallo(min(candidatos, key=lambda c: c[2])[4])
        _, _, _, lado, _ = min(validos)
        if self.desde is None or self.lado != lado:
            self.desde = tiempo_s
            self.lado = lado
            self.fotogramas_correctos = 0
        self.fotogramas_correctos += 1
        progreso = min(1., (tiempo_s-self.desde)/self.permanencia)
        if progreso >= 1. and self.fotogramas_correctos >= 3:
            self.completado = True
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        return self._respuesta("rojo", "Postura correcta. Mantén la pierna elevada.", progreso)

    # Procesa la elevación hacia delante usando la información de plano que aporta la pose 3D
    def actualizar_escapular(self, pixeles, mundo, tiempo_s):
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        candidatos = [
            medidas for lado in IDS_2D
            if (medidas := medidas_2d("m07", pixeles, mundo, lado)) is not None
            and np.isfinite(medidas["diagonal"])
        ]
        if not candidatos:
            return self._respuesta("gris", "Mantén visibles el hombro, el codo y la muñeca del brazo.")
        medidas = max(candidatos, key=lambda f: f["amplitud"])
        if medidas["amplitud"] < 65:
            return self._respuesta("gris", "Eleva el brazo en diagonal hasta la altura del hombro.")
        mensaje = aviso_plano_escapular(medidas["diagonal"])
        if mensaje:
            return self._respuesta("rojo", mensaje)
        if medidas["amplitud"] > 115:
            return self._respuesta("rojo", "Baja un poco el brazo.")
        if medidas["flexion"] > 40:
            return self._respuesta("rojo", "Estira el codo.", zona="codo_elevado")
        if medidas["tronco"] > 25:
            return self._respuesta("rojo", "Mantén el tronco erguido.", zona="tronco")
        return self._respuesta("gris", "Mantén el brazo elevado en diagonal un instante.")

    # Comprueba la altura del brazo, el plano del gesto y el tiempo en la postura objetivo
    def _evaluar_brazo_lateral(self, senales, tiempo_s, fallo):
        # Para la webcam se comprueba directamente un brazo a la altura del hombro
        candidatos = []
        for lado in ("izq", "der"):
            valores = [float(valor_senal(senales, f"{lado}_{nombre}")) for nombre in (
                "brazo_elevacion_deg", "codo_flexion_deg", "brazo_lateral_rel", "brazo_profundidad_rel")]
            if np.isfinite(valores).all():
                candidatos.append((lado, *valores))
        if not candidatos:
            return fallo("Mantén visible el hombro, el codo y la muñeca del brazo.")
        tronco = float(valor_senal(senales, TRONCO))
        if not np.isfinite(tronco):
            return fallo("Mantén visibles los hombros y las caderas.")
        # Se acepta cualquiera de los dos brazos, sin bloquear el lado al comenzar
        # Mide el mayor incumplimiento geométrico para elegir el lado mejor situado
        def error(c):
            _, angulo, codo, lateral, profundidad = c
            return max(0., 75-angulo, angulo-110, codo-30, (abs(profundidad)-lateral*.85)*180)
        lado, angulo, codo, lateral, profundidad = min(candidatos, key=error)
        if angulo < 75:
            return fallo("Eleva el brazo hasta la altura del hombro.")
        if angulo > 110:
            return fallo("Baja un poco el brazo.")
        if codo > 30:
            return fallo("Estira el codo.", "codo_elevado")
        if tronco > 25:
            return fallo("Mantén el tronco erguido.", "tronco")
        if lateral < .08 or abs(profundidad) > lateral*.85:
            return fallo("Eleva el brazo hacia el lado, no hacia delante.")
        if self.desde is None or self.lado != lado:
            self.desde = tiempo_s
            self.lado = lado
            self.fotogramas_correctos = 0
        self.fotogramas_correctos += 1
        progreso = min(1., (tiempo_s-self.desde)/self.permanencia)
        if progreso >= 1. and self.fotogramas_correctos >= 3:
            self.completado = True
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        return self._respuesta("rojo", "Postura correcta. Mantén el brazo elevado.", progreso)

    # Devuelve el resultado del ejercicio con la información acumulada
    def terminar(self):
        self.codigo = None
        self.desde = None

# DTW sobre las mismas medidas proyectadas que utiliza el espejo
# Los límites geométricos originales delimitan la postura objetivo, no dan el verde
# Se conserva la clase anterior como base de las indicaciones y comprobaciones geométricas
GeometriaOriginal = EvaluadorDirecto
CICLOS_FLEXION = {"m01": (30., 65.), "m02": (32., 38.), "m03": (20., 45.)}
ACTIVOS_DTW = ("m01", "m02", "m03", "m04", "m05", "m06", "m07")
ELEVACION_MIN_PIERNA = 25.
EXTENSION_MIN_HOMBRO = 10.
OBJETIVO_2D = {'m04':ELEVACION_MIN_PIERNA,'m05':90.,'m06':30.,'m07':90.}
IDS_2D = {'izq':(11,13,15,23,25,27),'der':(12,14,16,24,26,28)}
MAPA_2D = {11:'hombro_izq',12:'hombro_der',13:'codo_izq',14:'codo_der',15:'mano_izq',16:'mano_der',23:'cadera_izq',24:'cadera_der',25:'rodilla_izq',26:'rodilla_der',27:'tobillo_izq',28:'tobillo_der',29:'tobillo_izq',30:'tobillo_der',31:'punta_pie_izq',32:'punta_pie_der',0:'cabeza'}


# Traduce las señales seleccionadas a los canales disponibles en el evaluador del espejo
def canales_proyectados(codigo, seleccionados):
    """Adaptamos los canales elegidos al lado activo y al plano de observación."""
    if codigo == "m07":
        # El plano se comprueba al final. Las caderas pueden quedar fuera de imagen
        return ["amplitud", "flexion"], {
            nombre: "flexion" if "codo_flexion" in nombre else "amplitud"
            for nombre in seleccionados if "codo_flexion" in nombre or "brazo_elevacion" in nombre
        }
    mapa = {}
    for nombre in seleccionados:
        if 'tronco' in nombre: destino='tronco'
        elif codigo=='m04' and 'rodilla_flexion' in nombre: destino='flexion'
        elif codigo=='m04' and ('cadera_flexion' in nombre or 'altura' in nombre): destino='amplitud'
        elif codigo!='m04' and 'codo_flexion' in nombre: destino='flexion'
        elif codigo!='m04' and ('brazo_elevacion' in nombre or 'brazo_profundidad' in nombre or 'brazo_lateral' in nombre or 'mano_altura' in nombre): destino='amplitud'
        else: continue
        mapa[nombre]=destino
    # La amplitud es imprescindible para delimitar el gesto, el resto son comprobaciones geométricas incluso si no aparecen en la selección
    extras = ['diagonal'] if codigo == 'm05' else []
    return list(dict.fromkeys(['amplitud','flexion','tronco',*extras,*mapa.values()])), mapa


# Deduce hacia qué lado mira la persona a partir de la cara y los pies
def direccion_perfil(pixeles):
    """Sentido horizontal del cuerpo en la imagen, con evidencia de cara o pies."""
    pares = ((7, 0), (8, 0), (29, 31), (30, 32))
    diferencias = [pixeles[b][0] - pixeles[a][0] for a, b in pares if a in pixeles and b in pixeles]
    indicios = [delta for delta in diferencias if abs(delta) >= 5]
    return np.sign(np.median(indicios)) if indicios else 0.


PLANO_ESCAPULAR_MIN = 12.


# Devuelve una corrección cuando la dirección del brazo queda fuera del plano esperado
def aviso_plano_escapular(diagonal):
    if diagonal < PLANO_ESCAPULAR_MIN:
        return "Lleva el brazo en diagonal hacia delante."
    return None


# Estima la flexión del codo y utiliza la proyección cuando la vista permite medirla
def flexion_escapular(brazo, antebrazo, hombro, codo, muneca, ancho_hombros):
    """Limita un pico de profundidad si la proyección del brazo es fiable."""
    flexion_3d = float(angulo_entre(brazo, antebrazo))
    brazo_imagen, antebrazo_imagen = codo - hombro, muneca - codo
    # Si el brazo aparece acortado en la imagen, se conserva la estimación 3D del codo
    longitud_minima = max(8., .20 * ancho_hombros)
    if min(np.linalg.norm(brazo_imagen), np.linalg.norm(antebrazo_imagen)) < longitud_minima:
        return flexion_3d
    flexion_imagen = float(angulo_entre(brazo_imagen, antebrazo_imagen))
    # Con suficiente longitud proyectada, se limita una flexión 3D posiblemente exagerada por la profundidad
    return min(flexion_3d, flexion_imagen + 15.)


# Mide separación de pies, flexión de rodillas y transferencia de peso en la zancada
def medidas_zancada(pix, mundo, lado):
    puntos = (11, 12, 23, 24, 25, 26, 27, 28)
    if not all(i in pix for i in puntos):
        return None
    h1, h2, p1, p2, _, _, t1, t2 = (np.asarray(pix[i], float) for i in puntos)
    # El segmento entre hombros y caderas aporta una escala corporal para las distancias en píxeles
    eje = (p1 + p2 - h1 - h2) / 2
    escala = np.linalg.norm(eje)
    if not np.isfinite(escala) or escala < 10:
        return None
    piernas = ((23, 25, 27), (24, 26, 28))
    # Se usa profundidad para la flexión si ambas piernas están completas en 3D. Si falta, se miden en imagen
    fuente = mundo if all(i in mundo for pierna in piernas for i in pierna) else pix
    angulos = []
    for h, r, t in piernas:
        cadera, rodilla, tobillo = (np.asarray(fuente[i], float) for i in (h, r, t))
        angulos.append(float(angulo_entre(rodilla - cadera, tobillo - rodilla)))
    if not np.isfinite(angulos).all():
        return None

    i = 0 if lado == "izq" else 1
    apoyo, opuesto = (t1, t2) if i == 0 else (t2, t1)
    centro_pies = (t1[0] + t2[0]) / 2
    centro_cadera = (p1[0] + p2[0]) / 2
    # El signo hace que el traslado sea positivo al desplazar la cadera hacia el pie evaluado
    direccion = np.sign(apoyo[0] - opuesto[0])
    proporcion = 100. / escala
    return dict(amplitud=abs(t1[0] - t2[0]) * proporcion,
                flexion=angulos[i], opuesta=angulos[1 - i],
                tronco=float(angulo_entre(eje, np.array([0., 1.]))),
                traslado=direccion * (centro_cadera - centro_pies) * proporcion,
                apoyo=opuesto, cadera_x=centro_cadera, largo_pierna=escala * 1.8)


# Extrae amplitud, flexión y otras señales del ejercicio para un lado del cuerpo
def medidas_2d(codigo,pix,mundo,lado):
    if codigo == "m02":
        return medidas_zancada(pix, mundo, lado)
    h,c,m,p,r,t=IDS_2D[lado]
    # Convierte la articulación proyectada a un vector numérico
    def v(i): return np.asarray(pix[i],float)
    try:
        if codigo in CICLOS_FLEXION or codigo == "m04":
            muslo=v(r)-v(p); pierna=v(t)-v(r); completa=v(t)-v(p)
            if min(np.linalg.norm(muslo),np.linalg.norm(pierna))<6: return None
            if codigo in CICLOS_FLEXION:
                largo = np.linalg.norm(muslo) + np.linalg.norm(pierna)
                amp = 100. * completa[1] / -largo
            else:
                sentidos=[pix[b][0]-pix[a][0] for a,b in ((29,31),(30,32)) if a in pix and b in pix and abs(pix[b][0]-pix[a][0])>=5]
                sentidos += [pix[0][0]-pix[i][0] for i in (7,8) if 0 in pix and i in pix and abs(pix[0][0]-pix[i][0])>=8]
                direccion=1. if not sentidos or np.median(sentidos)>=0 else -1.
                amp=float(np.degrees(np.arctan2(direccion*completa[0],completa[1])))
            flex=float(angulo_entre(muslo,pierna))
        else:
            if codigo == 'm07':
                if not all(i in pix and i in mundo for i in (h, c, m)):
                    return None
                hombro, codo, muneca = (np.asarray(mundo[i], float) for i in (h, c, m))
                brazo, ante = codo - hombro, muneca - codo
                if min(np.linalg.norm(brazo), np.linalg.norm(ante)) < 1e-6:
                    return None
                amp = float(angulo_entre(brazo, np.array([0., 1., 0.])))
                ancho = np.linalg.norm(v(11) - v(12)) if 11 in pix and 12 in pix else 0.
                flex = flexion_escapular(brazo, ante, v(h), v(c), v(m), ancho)
            else:
                brazo, ante = v(c) - v(h), v(m) - v(c)
                if min(np.linalg.norm(brazo), np.linalg.norm(ante)) < 8:
                    return None
                amp = float(angulo_entre(brazo, np.array([0., 1.])))
                flex = float(angulo_entre(brazo, ante))
            if codigo=='m06':
                direccion = direccion_perfil(pix) or 1.
                torso = v(p) - v(h)
                if np.linalg.norm(torso) < 8:
                    return None
                abajo = torso / np.linalg.norm(torso)
                atras = direccion * np.array([-abajo[1], abajo[0]])
                amp = float(np.degrees(np.arctan2(brazo @ atras, brazo @ abajo)))
        tronco=np.nan
        if codigo in ('m05','m07') and all(i in pix for i in (11,12,23,24)):
            tronco=float(angulo_entre((v(23)+v(24)-v(11)-v(12))/2,np.array([0.,1.])))
        elif h in pix and p in pix: tronco=float(angulo_entre(v(p)-v(h),np.array([0.,1.])))
        diagonal=np.nan
        if codigo in ("m05", "m07") and h in mundo and c in mundo:
            eje = np.array([1., 0., 0.])
            if 11 in mundo and 12 in mundo:
                hombros = np.asarray(mundo[11], float) - np.asarray(mundo[12], float)
                hombros[1] = 0.
                ancho = np.linalg.norm(hombros)
                if ancho > 1e-8:
                    eje = hombros / ancho
            elif codigo == "m05":
                return dict(amplitud=amp, flexion=flex, tronco=tronco, diagonal=diagonal)
            frente = np.cross(eje, [0., 1., 0.])
            if frente[2] > 0:
                frente = -frente
            brazo_mundo = np.asarray(mundo[c]) - np.asarray(mundo[h])
            diagonal = float(np.degrees(np.arctan2(brazo_mundo @ frente, abs(brazo_mundo @ eje))))
            if codigo == "m05":
                diagonal = abs(diagonal)
        if not np.isfinite([amp, flex]).all():
            return None
        medidas = dict(amplitud=amp, flexion=flex, tronco=tronco, diagonal=diagonal)
        if codigo in CICLOS_FLEXION:
            medidas.update(apoyo=v(t), cadera_x=float(v(p)[0]), largo_pierna=largo)
        return medidas
    except (KeyError,ValueError,ZeroDivisionError): return None


# Adapta el esqueleto Kinect al formato del espejo para simular una vista frontal o de perfil
def proyectar_kinect(codigo,esqueleto):
    """Proyección ortográfica: frente para brazos, perfil para pierna/extensión.
    El eje anterior se orienta mediante las puntas de los pies al inicio.
    No equivale a una grabación real de MediaPipe.
    """
    x=np.asarray(esqueleto,float); arriba=np.array([0.,1.,0.])
    lateral=np.median(x[:max(1,len(x)//10),J['hombro_der']]-x[:max(1,len(x)//10),J['hombro_izq']],axis=0); lateral[1]=0
    if np.linalg.norm(lateral)<1e-8: return
    # Los hombros fijan el eje lateral. Las puntas de los pies permiten orientar el eje anterior
    lateral/=np.linalg.norm(lateral); frente=np.cross(lateral,arriba)
    pies=np.median((x[:,J['punta_pie_izq']]-x[:,J['tobillo_izq']])+(x[:,J['punta_pie_der']]-x[:,J['tobillo_der']]),axis=0)
    if np.dot(pies,frente)<0: frente=-frente
    for fila in x:
        pix={}; mundo={}
        for i,n in MAPA_2D.items():
            q=fila[J[n]]
            if not np.isfinite(q).all(): continue
            # Los ejercicios de perfil se dibujan sobre el eje anterior y los demás sobre el lateral
            horizontal = frente if codigo in ('m01','m03','m04','m06') else lateral
            pix[i]=np.array([q@horizontal,-q[1]])*180+300
            mundo[i]=np.array([q@lateral,-q[1],-q@frente])
        yield pix,mundo


# Prepara la secuencia desde el reposo y aplica el remuestreo que usa el DTW del espejo
def _trayectoria(hist,canales,codigo=None,muestras_reposo=3):
    if len(hist)<5: return None
    x=np.asarray([[f.get(k,np.nan) for k in canales] for f in hist],float)
    # Un canal obligatorio no finito impide construir una trayectoria comparable
    if not np.isfinite(x).all(): return None
    # Solo la excursión principal se hace relativa al reposo
    # No se resta la flexión inicial del codo, que puede ser poco fiable
    x[:,0]-=np.median(x[:muestras_reposo,0]); x[:,0]=np.maximum(x[:,0],0)
    if codigo == "m02":
        # El ciclo ya comprueba distancia y carga mínimas.
        # DTW compara la forma del paso y de la transferencia, no el tamaño del paso
        for columna in (1, 3):
            x[:, columna] = np.maximum(0., x[:, columna] - x[0, columna])
        # En un paso lateral la separación aumenta y luego se recoge
        # Suprime caídas de seguimiento de tobillos en la zona de carga
        apoyo = int(np.argmax(x[:, 3]))
        x[:apoyo + 1, 0] = np.maximum.accumulate(x[:apoyo + 1, 0])
        x[apoyo:, 0] = np.maximum.accumulate(x[apoyo:, 0][::-1])[::-1]
        # El percentil 90 reduce el peso de los picos aislados al normalizar los canales de la zancada
        for columna, escala in ((0, 100.), (1, 70.), (3, 50.)):
            recorrido = np.percentile(x[:, columna], 90)
            if recorrido <= 1e-6:
                return None
            x[:, columna] = np.minimum(x[:, columna] / recorrido, 1.) * escala
    if codigo in ("m01", "m03"):
        # El ciclo ya exige un descenso mínimo
        # Acota los picos para que la altura de la silla y la oclusión al sentarse pesen menos
        tope_descenso, tope_rodilla = {"m01": (42., 100.), "m03": (35., 75.)}[codigo]
        x[:, 0] = np.minimum(x[:, 0], tope_descenso)
        x[:, 1] = np.minimum(x[:, 1], tope_rodilla)
        # La zona profunda exige que coincidan el descenso y la flexión de rodilla
        zona_silla = np.flatnonzero((x[:, 0] >= .85 * x[:, 0].max())
                                    & (x[:, 1] >= .85 * x[:, 1].max()))
        if len(zona_silla):
            inicio_silla, fin_silla = zona_silla[[0, -1]]
            duracion_sentada = fin_silla - inicio_silla + 1
            movimiento = len(x) - duracion_sentada
            # Una pausa larga sentada no debe ocupar casi toda la trayectoria
            max_pausa = max(3, movimiento // 3)
            if duracion_sentada > max_pausa:
                indices = np.linspace(inicio_silla, fin_silla, max_pausa).round().astype(int)
                x = np.concatenate((x[:inicio_silla], x[indices], x[fin_silla + 1:]))
    if codigo in ("m06", "m07"):
        # Comparamos la subida activa. El reposo y la espera en el objetivo varían entre Kinect y webcam y no forman parte del gesto
        pico = int(np.argmax(x[:, 0]))
        amplitud = x[pico, 0]
        if amplitud <= 0:
            return None
        inicio = int(np.argmax(x[:pico + 1, 0] >= .10 * amplitud))
        fin = int(np.argmax(x[:pico + 1, 0] >= .95 * amplitud))
        x = x[max(0, inicio - 1):fin + 1]
        if len(x) < 3:
            return None
    # Normalización temporal, no de amplitud: conserva movimientos insuficientes
    return np.column_stack([np.interp(np.linspace(0,1,20),np.linspace(0,1,len(x)),c) for c in x.T])


# Calcula DTW con tolerancias por canal y promedia las referencias más cercanas
def _distancia_2d(tr,p,margen):
    refs=np.asarray(p['plantillas'],float); x=np.asarray(tr,float)
    delta=x[:,None,None,:]-refs.transpose(1,0,2)[None,:,:,:]
    # Tolerancias de diseño, seleccionadas después con validación
    tolerancias=np.asarray(p['tolerancias'])*margen
    for j,k in enumerate(p['canales']):
        if (k in ('flexion','tronco') and not p.get('ciclo_completo')) or (k == 'tronco' and p.get('zancada_lateral')): delta[...,j]=np.maximum(delta[...,j],0)
        else: delta[...,j]=np.abs(delta[...,j])
    # Se resta la tolerancia antes de escalar y elevar al cuadrado el error por canal
    local=np.mean((np.maximum(delta-tolerancias,0)/np.asarray(p['escalas']))**2,axis=-1)
    n=len(x); a=np.full((n+1,n+1,len(refs)),np.inf); a[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-5),min(n,i+5)+1):
            a[i,j]=local[i-1,j-1]+np.minimum(a[i-1,j-1],np.minimum(a[i-1,j],a[i,j-1]))
    # Se promedian las tres distancias más bajas o todas las disponibles si hay menos referencias
    return float(np.mean(np.sort(np.sqrt(a[n,n]/n))[:min(3,len(refs))]))


# Puntúa el ciclo completo y contempla un margen adicional de tronco en ciclos profundos y estables
def distancia_ciclo_flexion(trayectoria, modelo):
    distancia = _distancia_2d(trayectoria, modelo, 1.)
    tolerancia = modelo.get("tolerancia_tronco_ciclo_estable")
    if tolerancia is None:
        return distancia

    descenso, rodilla, tronco = trayectoria.T
    zona_profunda = (descenso >= 30.) & (rodilla >= 70.)
    limite_tronco = modelo.get("limite_tronco_ciclo_estable", 45.)
    pico_tronco = float(tronco.max())
    muestras_profundas = modelo.get("muestras_zona_profunda", 3)
    if np.count_nonzero(zona_profunda) < muestras_profundas or pico_tronco > limite_tronco:
        return distancia
    referencia = modelo.get("referencia_tronco_ciclo_estable")
    if referencia is not None:
        base = modelo["tolerancias"][2]
        tolerancia = min(tolerancia, base + max(0., pico_tronco - referencia))
        if tolerancia == base:
            return distancia
    # Si las piernas y el descenso son claros, admite más variación del tronco entre la bajada y la subida sin eliminar ese canal del DTW
    ajustado = {**modelo, "tolerancias": [*modelo["tolerancias"][:2], tolerancia]}
    return min(distancia, _distancia_2d(trayectoria, ajustado, 1.))


# Envía el fotograma al método que corresponde al ejercicio activo
def actualizar_espejo(ev, codigo, pix, mundo, t):
    if codigo in CICLOS_FLEXION: return ev.actualizar_ciclo_flexion(pix, t, mundo)
    if codigo=='m04': return ev.actualizar_pierna_2d(pix,t)
    if codigo=='m05': return ev.actualizar_brazo_2d(pix,t,mundo)
    if codigo=='m06': return ev.actualizar_extension_2d(pix,t)
    if codigo == "m07": return ev.actualizar_escapular(pix,mundo,t)
    raise ValueError(f"{codigo}: ejercicio de cámara no admitido.")


# Reproduce landmarks capturados para medir veredictos, avisos, cobertura y latencias
def reproducir_espejo(codigo, modelos, pixeles, mundo, tiempos, inicio_desviacion=np.nan,
                       fin_desviacion=np.nan):
    """Repite la misma entrada de cámara sin vídeo ni interpolación de oclusiones."""
    if len(tiempos) < 5 or not np.isfinite(tiempos).all() or np.any(np.diff(tiempos) <= 0):
        raise ValueError("Se requieren al menos cinco tiempos crecientes y finitos.")
    if pixeles.shape != (len(tiempos), 33, 2) or mundo.shape != (len(tiempos), 33, 3):
        raise ValueError("La captura no contiene las coordenadas del espejo.")
    ev = EvaluadorDirecto(modelos, permanencia=.35)
    ev.iniciar(codigo)
    avisos, verdes = [], []
    cobertura = []
    for xy, xyz, instante in zip(pixeles, mundo, tiempos):
        # Una articulación con coordenadas no finitas se omite de la entrada, igual que una pose incompleta
        visibles = {i: p for i, p in enumerate(xy) if np.isfinite(p).all()}
        puntos = {i: p for i, p in enumerate(xyz) if np.isfinite(p).all()}
        cobertura.append(pose_evaluable(codigo, visibles, puntos, ev.hibrido))
        respuesta = actualizar_espejo(ev, codigo, visibles, puntos, float(instante))
        if respuesta.get("aviso_correccion", respuesta["estado"] == "rojo"):
            avisos.append(instante)
        if ev.completado:
            verdes.append(instante)
            break

    # Busca el primer evento dentro del intervalo anotado y mide el tiempo desde su inicio
    def latencia(eventos, inicio, fin=np.inf):
        return next((float(t - inicio) for t in eventos if inicio <= t < fin), np.nan)

    # Las métricas que dependen del momento real del error requieren una anotación temporal
    anotado = np.isfinite(inicio_desviacion)
    return {
        "prediccion": 0 if ev.completado else 1 if ev.rechazo_dtw or ev.rechazo_geometria else None,
        "hubo_rojo": bool(avisos),
        "aviso_fuera_desviacion": (any(t < inicio_desviacion or t >= fin_desviacion for t in avisos) if anotado else None),
        "latencia_aviso_s": latencia(avisos, inicio_desviacion, fin_desviacion if np.isfinite(fin_desviacion) else np.inf),
        "latencia_verde_s": latencia(verdes, fin_desviacion),
        "cobertura_senales": float(np.mean(cobertura)),
    }


# Reproduce Kinect proyectado y distingue aceptación, rechazo y falta de veredicto
def evaluar_hibrido_2d(codigo,modelo,rep):
    ev=EvaluadorDirecto({codigo:modelo},permanencia=.35)
    ev.iniciar(codigo, webcam=False)
    frames=list(proyectar_kinect(codigo,rep['esqueleto']))
    for i,(pix,mundo) in enumerate(frames):
        actualizar_espejo(ev,codigo,pix,mundo,i*rep['duracion']/max(1,len(frames)-1))
        if ev.completado: return 0
    # Un aviso transitorio mientras sube el brazo no clasifica la repetición
    # El rechazo exige un resultado DTW o un error de plano sostenido
    return 1 if ev.rechazo_dtw or ev.rechazo_geometria else None

# Puntuación conjunta: se conserva el DTW completo y la extracción 2D original
# Los límites siguientes son márgenes de diseño, no indicaciones clínicas
LIMITES_CONJUNTOS = {'m04':(ELEVACION_MIN_PIERNA,90.,32.,30.), 'm05':(70.,110.,35.,25.),
                     'm06':(EXTENSION_MIN_HOMBRO,70.,35.,25.), 'm07':(65.,115.,40.,25.)}

# Reúne las señales de DTW y las medidas geométricas necesarias para evaluar
def canales_obligatorios(codigo, calibracion):
    extra = "diagonal" if codigo == "m07" else "tronco"
    return set(calibracion["canales"]) | {extra}


# Comprueba si hay al menos un lado con todas las medidas requeridas y finitas
def pose_evaluable(codigo, pixeles, mundo, calibracion, lado=None):
    if not calibracion.get("habilitado"):
        return False
    requeridas = canales_obligatorios(codigo, calibracion)
    lados = IDS_2D if lado is None else (lado,)
    return any(
        (medidas := medidas_2d(codigo, pixeles, mundo, lado)) is not None
        and all(np.isfinite(medidas[k]) for k in requeridas)
        for lado in lados
    )


# Descarta posturas fuera del intervalo evaluable y cuantifica el error de las restantes
def _geometria_conjunta(codigo,f):
    a,b,c,d=LIMITES_CONJUNTOS[codigo]
    amp,flex,tronco=f['amplitud'],f['flexion'],f['tronco']
    # El margen permite pequeñas desviaciones, no una dirección equivocada
    if not np.isfinite([amp, flex]).all() or (codigo != "m07" and not np.isfinite(tronco)):
        return None
    # Los límites amplios descartan muestras extremas antes de medir el error cerca del objetivo
    if amp < max(8., a-12.) or amp>b+15 or flex>c+20 or tronco>d+15:
        return None
    # La penalización crece con el exceso de amplitud, flexión o inclinación respecto al rango previsto
    error_tronco = max(0., tronco-d)/15. if np.isfinite(tronco) else 0.
    errores = [max(0., a-amp, amp-b)/15., max(0.,flex-c)/20., error_tronco]
    if codigo == 'm04' and amp < ELEVACION_MIN_PIERNA:
        return None
    if codigo == 'm06' and amp < EXTENSION_MIN_HOMBRO:
        return None
    if codigo == 'm05' and np.isfinite(f['diagonal']):
        errores.append(max(0., f['diagonal'] - 25.) / 20.)
    if codigo=='m07':
        diag=f['diagonal']
        if not np.isfinite(diag) or aviso_plano_escapular(diag) or flex > c: return None
        errores.append(max(0., 30. - diag) / 20.)
    return float(np.mean(errores))

# Delimita un ciclo desde la postura de pie hasta el retorno tras alcanzar suficiente recorrido
@dataclass
class CicloFlexion:
    historial: list
    codigo: str
    reposo: float | None = None
    profundidad_alcanzada: bool = False
    ultimo: float | None = None
    posturas_de_pie: list = field(default_factory=list)
    webcam: bool = False
    apoyo_reposo: np.ndarray | None = None
    recorrido_insuficiente: bool = False

    # Vacía el historial y las referencias de reposo del ciclo
    def reiniciar(self):
        self.historial.clear()
        self.posturas_de_pie.clear()
        self.reposo = None
        self.profundidad_alcanzada = False
        self.apoyo_reposo = None

    # Estima la postura inicial con muestras estables y comprueba el apoyo de los pies en webcam
    def tomar_reposo(self, medidas, t):
        # En webcam se espera una ventana estable. En Kinect se usan las últimas muestras
        self.posturas_de_pie.append((t, medidas))
        if self.webcam:
            self.posturas_de_pie[:] = [(instante, f) for instante, f in self.posturas_de_pie if t - instante <= .42]
        else:
            self.posturas_de_pie[:] = self.posturas_de_pie[-4:]
        posturas = [f for _, f in self.posturas_de_pie]
        alturas = [f["amplitud"] for f in posturas]
        # Se permite más variación en la medida inicial de la zancada que en los ciclos de perfil
        dispersion = 12. if self.codigo == "m02" else 4.
        if len(alturas) < 3 or np.ptp(alturas) > dispersion:
            return
        if self.webcam:
            if t - self.posturas_de_pie[0][0] < .30:
                return
            pies = np.asarray([f["apoyo"] for f in posturas])
            caderas = [f["cadera_x"] for f in posturas]
            escala = medidas["largo_pierna"]
            # El apoyo y la cadera deben mantenerse estables respecto a la longitud estimada de la pierna
            if np.linalg.norm(np.ptp(pies, axis=0)) > .05 * escala or np.ptp(caderas) > .06 * escala:
                return
            self.apoyo_reposo = np.median(pies, axis=0)
        claves = ("amplitud", "flexion", "tronco", "traslado") if self.codigo == "m02" else ("amplitud", "flexion", "tronco")
        postura = {k: float(np.median([f[k] for f in posturas])) for k in claves}
        self.reposo = postura["amplitud"]
        self.historial[:] = [postura]

    # Procesa una muestra y actualiza el estado del movimiento o el aviso en curso
    def actualizar(self, medidas, t, canales):
        self.recorrido_insuficiente = False
        # Una pausa larga invalida el historial para evitar unir dos tramos separados
        if self.ultimo is not None and t - self.ultimo > .45:
            self.reiniciar()
        if medidas is None or not np.isfinite(medidas["tronco"]):
            if self.reposo is None:
                self.posturas_de_pie.clear()
            return None
        self.ultimo = t
        altura, rodilla = medidas["amplitud"], medidas["flexion"]
        lateral = self.codigo == "m02"
        de_pie = (
            max(rodilla, medidas["opuesta"]) <= 34. and abs(medidas["traslado"]) <= 35.
            if lateral else rodilla <= 24. and altura <= -80.
        )
        # Un desplazamiento del apoyo invalida el reposo anterior
        if self.apoyo_reposo is not None:
            paso = np.linalg.norm(medidas["apoyo"] - self.apoyo_reposo)
            if paso > .15 * medidas["largo_pierna"]:
                self.reiniciar()
        if self.reposo is None:
            if de_pie:
                self.tomar_reposo(medidas, t)
            else:
                self.posturas_de_pie.clear()
            return None

        descenso = altura - self.reposo
        margen_reposo = 10. if lateral else 6.
        if not self.profundidad_alcanzada and de_pie and descenso < margen_reposo:
            if len(self.historial) >= 5:
                self.recorrido_insuficiente = any(f["amplitud"] - self.reposo >= 8. for f in self.historial)
            if lateral:
                # Abrir los pies puede empezar con las rodillas rectas
                # La separación inicial debe mantenerse hasta el siguiente ciclo
                self.historial[:] = self.historial[:1]
            else:
                self.tomar_reposo(medidas, t)
            return None
        self.historial.append(medidas)
        if len(self.historial) > 360:
            self.reiniciar()
            return None
        # Se marca el punto de mayor recorrido antes de permitir que el retorno cierre el ciclo
        minimo_descenso, minima_flexion = CICLOS_FLEXION[self.codigo]
        carga_lateral = not lateral or (medidas["traslado"] >= 12. and rodilla - medidas["opuesta"] >= 12.)
        if descenso >= minimo_descenso and rodilla >= minima_flexion and carga_lateral:
            self.profundidad_alcanzada = True
        # El ciclo solo se cierra cuando, después de alcanzar profundidad, se recupera una postura cercana a la inicial
        margen_retorno = 28. if lateral else 9.
        if not self.profundidad_alcanzada or not de_pie or descenso > margen_retorno:
            return None
        # Cada ciclo conserva la misma referencia estable al empezar y al reintentar
        trayectoria = _trayectoria(self.historial, canales, self.codigo, muestras_reposo=1)
        self.reiniciar()
        self.tomar_reposo(medidas, t)
        return trayectoria


# Evaluador que usa el espejo. Añade a la geometría la comparación temporal por DTW
class EvaluadorDirecto(GeometriaOriginal):
    """El mismo evaluador causal se utiliza para calibrar y para la cámara."""
    # Selecciona el ejercicio y reinicia el estado de la sesión anterior
    def iniciar(self, codigo, *, webcam=True):
        super().iniciar(codigo)
        self.hibrido=self.modelo.get('hibrido_2d',{}); self.historial={l:[] for l in IDS_2D}
        self.ultimo_valido={l:None for l in IDS_2D}; self.racha={l:[] for l in IDS_2D}
        self.ultima_distancia=None; self.ultimo_debug=None; self.rechazo_dtw=False
        self.candidatos=[]; self.ultima_puntuacion=None
        self.lado_aceptado = None
        self.rechazo_geometria = False
        # La desviación de plano de M07 se cronometra por separado para cada brazo
        self.desde_fuera_del_plano = {lado: None for lado in IDS_2D}
        self.desde_error_sostenido = {lado: None for lado in IDS_2D}
        self.reposo_observado = {lado: False for lado in IDS_2D}
        if codigo in CICLOS_FLEXION:
            self.ciclos_flexion = {lado: CicloFlexion([], codigo, webcam=webcam) for lado in IDS_2D}
            self.rechazo_flexion_hasta = None
            self.mensaje_rechazo_flexion = ""
    # Sigue el ciclo de cada lado y aplica DTW cuando dispone de uno completo
    def actualizar_ciclo_flexion(self, pixeles, t, mundo=None):
        if self.completado:
            return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
        p = self.hibrido
        if not p.get("habilitado"):
            return self._respuesta("gris", "Este ejercicio aún no tiene referencias DTW.")
        visibles, trayectorias = [], []
        debug = self.ciclos_flexion["izq"].webcam and os.getenv("MOVILIDAD_DEBUG") == "1"
        for lado, ciclo in self.ciclos_flexion.items():
            f = medidas_2d(self.codigo, pixeles, mundo or {}, lado)
            inicio = ciclo.historial[0] if debug and ciclo.historial else {}
            n = len(ciclo.historial) if debug else 0
            tr = ciclo.actualizar(f, t, p["canales"])
            if tr is not None:
                trayectorias.append((distancia_ciclo_flexion(tr, p), lado, tr, inicio, n + 1))
            if f is not None and np.isfinite(f["tronco"]):
                visibles.append(ciclo)

        resultado_con_error = False
        # Con ciclos disponibles se usa la menor distancia DTW entre los lados evaluables
        if trayectorias:
            distancia, lado, tr, inicio, n = min(trayectorias, key=lambda candidato: candidato[0])
            self.ultima_distancia = distancia
            if debug:
                diagnostico = {
                    "dtw": round(distancia, 5), "limite": p["umbral"], "lado": lado,
                    "fotogramas": n, "inicio": {k: round(float(v), 1) for k, v in inicio.items()},
                    "distancia_por_lado": {v[1]: round(v[0], 5) for v in trayectorias},
                    "senales": {k: tr[:, i].round(1).tolist() for i, k in enumerate(p["canales"])},
                }
                print(f"{self.codigo.upper()} DIAGNOSTICO", json.dumps(diagnostico, separators=(",", ":")), flush=True)
            if distancia <= p["umbral"]:
                self.completado = True
                self.lado_aceptado = lado
                return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
            self.rechazo_dtw = True
            resultado_con_error = True
            # Se mantiene un tiempo el mensaje para que pueda leerse mientras se inicia el siguiente intento
            self.rechazo_flexion_hasta = t + 1.2
            self.mensaje_rechazo_flexion = "Ciclo completo detectado. La trayectoria quedó fuera del margen de comparación."
        elif any(ciclo.recorrido_insuficiente for ciclo in visibles) and not any(
            ciclo.profundidad_alcanzada for ciclo in visibles
        ):
            self.rechazo_geometria = True
            resultado_con_error = True
            self.rechazo_flexion_hasta = t + 1.2
            self.mensaje_rechazo_flexion = (
                "Da un paso lateral y lleva el peso sobre la rodilla que flexionas."
                if self.codigo == "m02" else "Baja un poco más flexionando las rodillas y vuelve a ponerte de pie."
            )

        # Sin medidas suficientes se pide ajustar el encuadre y se muestra el estado gris
        if not visibles:
            mensaje = (
                "Ponte de frente y mantén los dos pies y las rodillas en el encuadre."
                if self.codigo == "m02" else "Colócate de perfil con hombro, cadera, rodilla y tobillo visibles."
            )
            return self._respuesta("gris", mensaje)
        if self.rechazo_flexion_hasta is not None and t < self.rechazo_flexion_hasta:
            hay_movimiento = any(len(ciclo.historial) > 1 for ciclo in visibles)
            if resultado_con_error or not hay_movimiento:
                return self._respuesta("rojo", self.mensaje_rechazo_flexion)
            self.rechazo_flexion_hasta = None
        # Durante el ciclo se guía el regreso a la postura inicial con el estado gris
        if any(ciclo.profundidad_alcanzada for ciclo in visibles):
            respuesta = self._respuesta("gris", "Vuelve a ponerte de pie de forma controlada.", .65)
            if self.codigo == "m01":
                respuesta["senal_central"] = "SUBE"
            elif self.codigo == "m02":
                respuesta["mensaje"] = "Vuelve a juntar los pies y queda de pie."
                respuesta["senal_central"] = "VUELVE AL CENTRO"
            return respuesta
        if any(ciclo.reposo is not None for ciclo in visibles):
            mensaje, aviso = {
                "m01": ("Baja despacio flexionando las rodillas, con los pies apoyados.", "BAJA"),
                "m02": ("Da un paso lateral y flexiona la rodilla de ese lado.", "PASO LATERAL"),
                "m03": ("Siéntate despacio y apoya los pies en el suelo.", "SIÉNTATE"),
            }[self.codigo]
            respuesta = self._respuesta("gris", mensaje, .20)
            if not any(len(ciclo.historial) > 1 for ciclo in visibles):
                respuesta["senal_central"] = aviso
            return respuesta
        mensaje = {
            "m01": "Quédate de pie, de perfil y con los pies visibles.",
            "m02": "Quédate de pie, de frente y con los pies visibles.",
            "m03": "Acércate a la silla y quédate de pie, de perfil.",
        }[self.codigo]
        return self._respuesta("gris", mensaje)

    # Usa el evaluador de ciclos para la acción de sentarse y levantarse
    def actualizar_silla(self, pixeles, t):
        return self.actualizar_ciclo_flexion(pixeles, t)

    # Combina las indicaciones geométricas con el DTW y la persistencia en M04–M07
    def _registrar_error_sostenido(self, lado, medidas, t, reposo):
        """Registra errores geométricos sostenidos tras observar el reposo."""
        if medidas is None:
            self.reposo_observado[lado] = False
            self.desde_error_sostenido[lado] = None
            return

        amplitud = medidas["amplitud"]
        if abs(amplitud) <= reposo:
            self.reposo_observado[lado] = True
        _, _, flexion_maxima, tronco_maximo = LIMITES_CONJUNTOS[self.codigo]
        minimo = {"m04": 19., "m05": 55., "m06": 6., "m07": 65.}[self.codigo]
        direccion_incorrecta = self.codigo in ("m04", "m06") and amplitud < -minimo
        plano_incorrecto = self.codigo == "m05" and medidas["diagonal"] > 45.
        error = direccion_incorrecta or (
            amplitud > minimo
            and (medidas["flexion"] > flexion_maxima + 20.
                 or (np.isfinite(medidas["tronco"]) and medidas["tronco"] > tronco_maximo + 15.)
                 or plano_incorrecto)
        )
        if not self.reposo_observado[lado] or not error:
            self.desde_error_sostenido[lado] = None
            return

        inicio = self.desde_error_sostenido[lado]
        if inicio is None:
            self.desde_error_sostenido[lado] = t
        elif t - inicio >= .25:
            self.rechazo_geometria = True

    def _paso(self,metodo,pix,mundo,t):
        if self.completado: return self._respuesta('verde','Ejercicio realizado correctamente',1.)
        p=self.hibrido; self.candidatos=[]
        if not p.get('habilitado'): return self._respuesta('gris','Este ejercicio no tiene un ajuste DTW válido.')
        # Conservamos las indicaciones originales, pero no su decisión de éxito
        r=metodo(pix,mundo,t) if self.codigo=='m07' else metodo(pix,t)
        self.completado=False; validos=[]; pose_fiable=False
        siguiendo_movimiento = False
        movimiento_oculto = False
        en_postura_objetivo = False
        mostrar_debug = (
            os.getenv("MOVILIDAD_DEBUG") == "1"
            and (self.ultimo_debug is None or t - self.ultimo_debug >= .5)
        )
        diagnostico = {} if mostrar_debug and self.codigo == "m07" else None
        requeridas = canales_obligatorios(self.codigo, p)
        reposo = {"m04": 10., "m05": 25., "m06": 6., "m07": 25.}[self.codigo]
        # El rechazo geométrico añade evidencia para el veredicto; el verde sigue exigiendo DTW.
        evaluar_errores = not p.get("calibrando")
        # Cada lado mantiene su propio historial y su propia ventana de postura sostenida
        for lado in IDS_2D:
            f=medidas_2d(self.codigo,pix,mundo,lado); hist=self.historial[lado]; cola=self.racha[lado]
            if diagnostico is not None:
                diagnostico[lado] = (
                    {"bloqueo": "articulaciones incompletas"} if f is None else
                    {k: round(f[k], 1) for k in ("amplitud", "diagonal", "flexion", "tronco")}
                )
            # La falta de una articulación interrumpe la ventana de postura sostenida
            if f is None or not all(np.isfinite(f[k]) for k in requeridas):
                if hist and abs(hist[-1]["amplitud"]) > reposo:
                    movimiento_oculto = True
                if evaluar_errores:
                    self._registrar_error_sostenido(lado, None, t, reposo)
                cola.clear(); self.desde_fuera_del_plano[lado] = None; continue
            pose_fiable=True
            siguiendo_movimiento |= abs(f["amplitud"]) > reposo
            if self.ultimo_valido[lado] is not None and t-self.ultimo_valido[lado]>.45:
                hist.clear(); cola.clear()
                self.desde_fuera_del_plano[lado] = None
                if evaluar_errores:
                    self._registrar_error_sostenido(lado, None, t, reposo)
            self.ultimo_valido[lado]=t
            if evaluar_errores:
                self._registrar_error_sostenido(lado, f, t, reposo)
            if abs(f['amplitud'])<=reposo:
                if self.codigo == "m06":
                    if hist and abs(hist[-1]["amplitud"]) > reposo:
                        hist.clear()
                elif len(hist)>5:
                    hist[:]=[z for z in hist[-3:] if abs(z['amplitud'])<=reposo]
                cola.clear()
            # Para comparar una elevación se necesita haber observado primero el reposo
            if not hist and abs(f['amplitud'])>reposo:
                if diagnostico is not None:
                    diagnostico[lado]["bloqueo"] = "falta reposo inicial"
                continue
            hist.append(f); hist[:]=hist[-450:]
            if self.codigo == "m07":
                fuera = len(hist) >= 5 and 65 <= f["amplitud"] <= 115 and aviso_plano_escapular(f["diagonal"])
                desde = self.desde_fuera_del_plano[lado]
                self.desde_fuera_del_plano[lado] = (t if desde is None else desde) if fuera else None
                if fuera and desde is not None and t - desde >= .20:
                    self.rechazo_geometria = True
            g=_geometria_conjunta(self.codigo,f); tr=_trayectoria(hist,p['canales'],self.codigo)
            excursion_minima = {"m04": 18., "m05": 35., "m06": 8., "m07": 35.}[self.codigo]
            # La excursión desde el reposo evita aceptar una pose alta que apenas se haya movido
            excursion = f['amplitud'] - np.median([z['amplitud'] for z in hist[:3]])
            if g is None or tr is None or excursion < excursion_minima:
                if diagnostico is not None:
                    diagnostico[lado]["bloqueo"] = (
                        "geometría" if g is None else "trayectoria insuficiente" if tr is None
                        else "recorrido insuficiente"
                    )
                    diagnostico[lado]["recorrido"] = round(float(excursion), 1)
                cola.clear(); continue
            # Evaluamos una ventana sostenida; no basta con un fotograma favorable
            en_postura_objetivo = True
            cola.append((t,tr,g)); cola[:]=[z for z in cola if t-z[0]<=.65]
            permanencia = .20
            if len(cola)<3 or t-cola[0][0]<permanencia:
                if diagnostico is not None:
                    diagnostico[lado]["bloqueo"] = "esperando postura sostenida"
                continue
            # Se eligen tres instantes que cubren la permanencia mínima, incluso si llegan muchos fotogramas
            ventana=cola[-3:] if t-cola[-3][0]>=permanencia else [cola[0],cola[len(cola)//2],cola[-1]]
            self.candidatos.append(ventana)
            # Durante el ajuste se conservan ventanas candidatas para seleccionar los parámetros después
            if p.get('calibrando'): continue
            ds=[_distancia_2d(z[1],p,p['margen']) for z in ventana]
            gs=[z[2] for z in ventana]
            # Se toma la peor puntuación de la ventana combinando distancia DTW y error geométrico
            puntuacion=max(p['peso_dtw']*d/p['escala_dtw']+(1-p['peso_dtw'])*g for d,g in zip(ds,gs))
            validos.append((puntuacion,max(ds),max(gs),lado))
            if diagnostico is not None:
                diagnostico[lado].update(DTW=round(max(ds), 4), puntuacion=round(puntuacion, 4), limite=p["umbral"])
        if diagnostico is not None:
            self.ultimo_debug = t
            print("M07", r["mensaje"], diagnostico, flush=True)
        if validos:
            s,d,g,lado=min(validos); self.ultima_distancia=d; self.ultima_puntuacion=s
            if mostrar_debug and diagnostico is None:
                self.ultimo_debug=t; print(self.codigo,{'DTW':round(d,4),'geometria':round(g,3),'conjunta':round(s,3),'limite':p['umbral'],'peso_DTW':p['peso_dtw']},flush=True)
            # El umbral de aceptación y el de rechazo dejan una banda intermedia de incertidumbre
            if s<=p['umbral']:
                self.completado = True
                self.lado_aceptado = lado
                return self._respuesta("verde", "Ejercicio realizado correctamente", 1.)
            # El rechazo DTW solo se registra por encima del umbral rojo. Entre ambos cortes se puede seguir evaluando
            if s>p['umbral_rojo']: self.rechazo_dtw=True
        if not pose_fiable or (movimiento_oculto and not siguiendo_movimiento):
            return self._respuesta("gris", "Mantén visibles las articulaciones del ejercicio.")

        mensaje = r["mensaje"]
        if mensaje.startswith(("No veo", "Mantén visible", "Aléjate", "Ponte de perfil")):
            return self._respuesta("gris", mensaje)
        en_espera = mensaje.startswith(("Postura correcta", "Ejercicio realizado", "Mantén el brazo hacia atrás",
                                       "Mantén el brazo elevado en diagonal"))
        if r["estado"] == "rojo" and not en_espera:
            return self._respuesta("rojo", mensaje, min(.9, r["fase"]), r.get("zona"))
        if validos and t - self.racha[lado][0][0] >= .5:
            repetir = {
                "m04": "Baja la pierna y vuelve a elevarla hacia delante con la rodilla recta.",
                "m05": "Baja el brazo y vuelve a elevarlo hacia el lado desde el reposo.",
                "m06": "Baja el brazo y vuelve a elevarlo un poco hacia atrás.",
                "m07": "Baja el brazo y vuelve a elevarlo hacia delante desde el reposo.",
            }
            return self._respuesta("rojo", repetir[self.codigo])
        if en_postura_objetivo:
            # El rojo visual indica que aún falta validar la postura. 
            # La espera por sí sola no cuenta como aviso de error al evaluar
            return {**self._respuesta("rojo", "Mantén la postura un instante.", .85),
                    "aviso_correccion": False}
        if en_espera or r["estado"] == "verde":
            mensaje = "Vuelve a la posición inicial y repite el movimiento."
        return self._respuesta("rojo", mensaje, min(.9, r["fase"]), r.get("zona"))
    # Procesa la elevación lateral del brazo a partir de las articulaciones visibles
    def actualizar_brazo_2d(self,pixeles,tiempo_s,mundo=None): return self._paso(super().actualizar_brazo_2d,pixeles,mundo or {},tiempo_s)

    # Procesa la elevación de la pierna recta y comprueba la postura de perfil
    def actualizar_pierna_2d(self,pixeles,tiempo_s): return self._paso(super().actualizar_pierna_2d,pixeles,{},tiempo_s)

    # Procesa la extensión hacia atrás del hombro observada de perfil
    def actualizar_extension_2d(self,pixeles,tiempo_s): return self._paso(super().actualizar_extension_2d,pixeles,{},tiempo_s)

    # Procesa la elevación hacia delante usando la información de plano que aporta la pose 3D
    def actualizar_escapular(self,pixeles,mundo,tiempo_s): return self._paso(super().actualizar_escapular,pixeles,mundo,tiempo_s)


# Extrae ciclos evaluables de una repetición Kinect para formar referencias o calibrar
def trayectorias_ciclo_completo(codigo, rep, canales):
    ciclos = {lado: CicloFlexion([], codigo) for lado in IDS_2D}
    n = len(rep["esqueleto"])
    trayectorias = {}
    for i, (pixeles, mundo) in enumerate(proyectar_kinect(codigo, rep["esqueleto"])):
        t = i * rep["duracion"] / max(1, n - 1)
        for lado, ciclo in ciclos.items():
            f = medidas_2d(codigo, pixeles, mundo, lado)
            tr = ciclo.actualizar(f, t, canales)
            if tr is not None and lado not in trayectorias:
                trayectorias[lado] = tr
    return list(trayectorias.values())


# Construye plantillas por persona y selecciona el umbral de aceptación de los ciclos
def ajustar_ciclo_completo(codigo, modelo, entrenamiento, validacion):
    canales = ["amplitud", "flexion", "tronco"]
    if codigo == "m02":
        canales.append("traslado")
    p = {"canales": canales, "ciclo_completo": True, "habilitado": False}
    modelo["hibrido_2d"] = p
    grupos = defaultdict(list)
    for rep in entrenamiento:
        if rep["etiqueta"] == 0:
            grupos[rep["persona"]].extend(trayectorias_ciclo_completo(codigo, rep, canales))
    # Se obtiene una plantilla mediana por persona para evitar que quien aporta más ciclos pese más
    refs = [np.median(series, axis=0) for series in grupos.values() if series]
    if len(refs) < 2:
        p["motivo"] = "Faltan ciclos completos de dos participantes."
        return p

    p.update(plantillas=np.asarray(refs).tolist(), escalas=[50., 95., 45.],
             tolerancias=[15., 20., 16.])
    if codigo == "m03":
        p["tolerancia_tronco_ciclo_estable"] = 24.
    elif codigo == "m01":
        p.update(tolerancia_tronco_ciclo_estable=34., limite_tronco_ciclo_estable=60.,
                 referencia_tronco_ciclo_estable=36., muestras_zona_profunda=2)
    elif codigo == "m02":
        p.update(zancada_lateral=True, escalas=[100., 70., 40., 50.], tolerancias=[32., 24., 16., 22.])
    # Se conservan las puntuaciones de validación para elegir el corte sin usar datos de prueba
    puntuaciones = []
    for rep in validacion:
        series = trayectorias_ciclo_completo(codigo, rep, canales)
        d = min((distancia_ciclo_flexion(tr, p) for tr in series), default=np.inf)
        puntuaciones.append((rep["etiqueta"], d))
    buenas = [d for y, d in puntuaciones if y == 0 and np.isfinite(d)]
    if not buenas or not any(y == 1 for y, _ in puntuaciones):
        p["motivo"] = "Faltan ciclos correctos completos o desviaciones en validación."
        return p
    y, d = (np.asarray(v) for v in zip(*puntuaciones))
    # La proyección de Kinect y una webcam producen pequeñas diferencias geométricas
    minimo_transferencia = .016 if codigo == "m02" else .006
    # El suelo del umbral deja un margen de transferencia entre el esqueleto proyectado y la webcam
    candidatos = np.unique(np.r_[minimo_transferencia, d[np.isfinite(d) & (d >= minimo_transferencia)]])
    # Ordena los umbrales por separación entre correctas y desviadas, con criterios de desempate
    def calidad(corte):
        ac, ai = np.mean(d[y == 0] <= corte), np.mean(d[y == 1] <= corte)
        return ac - ai, ac, -corte
    umbral = float(max((c for c in candidatos if c >= min(buenas)), key=calidad))
    p.update(habilitado=True, motivo="", umbral=umbral, margen=1., peso_dtw=1.,
             correctas_val=float(np.mean(d[y == 0] <= umbral)),
             incorrectas_val=float(np.mean(d[y == 1] <= umbral)))
    return p


# Ajusta plantillas, tolerancia y umbral del evaluador con las particiones de entrenamiento y validación
def ajustar_hibrido_2d(codigo,modelo,train,val):
    if codigo in CICLOS_FLEXION:
        return ajustar_ciclo_completo(codigo, modelo, train, val)
    canales,mapa=canales_proyectados(codigo,modelo['canales'])
    p=dict(canales=canales,mapa_seleccion=mapa,habilitado=False,motivo='')
    modelo['hibrido_2d']=p; grupos=defaultdict(list)
    for rep in train:
        if rep['etiqueta']!=0: continue
        frames=list(proyectar_kinect(codigo,rep['esqueleto']))
        for lado in IDS_2D:
            hist=[medidas_2d(codigo,pix,mundo,lado) for pix,mundo in frames]
            if not hist or any(f is None or not all(np.isfinite(f[k]) for k in canales) for f in hist): continue
            amp=np.asarray([f['amplitud'] for f in hist]); base=np.median(amp[:3]); pico=int(np.argmax(amp))
            if amp[pico]-base<.4*OBJETIVO_2D[codigo]: continue
            # La referencia termina al alcanzar la amplitud objetivo o en el pico si el gesto no llega a esa altura
            cruces=np.flatnonzero(amp>=OBJETIVO_2D[codigo]); fin=int(cruces[0]) if len(cruces) else pico
            tr=_trayectoria(hist[:fin+1],canales,codigo)
            if tr is not None: grupos[rep['persona']].append(tr)
    if len(grupos)<2: p['motivo']='Faltan referencias proyectadas de dos personas.'; return p
    refs=np.asarray([np.median(v,axis=0) for v in grupos.values()]); p['plantillas']=refs.tolist()
    p['escalas']=[max(30.,float(np.ptp(refs[:,:,i]))) for i in range(len(canales))]
    p['tolerancias']=[15. if k in ('amplitud','diagonal') else 10. for k in canales]
    # La calibración recopila ventanas con el evaluador en directo antes de elegir el peso y los umbrales
    p.update(habilitado=True,calibrando=True)
    registros=[]
    for rep in val:
        ev=EvaluadorDirecto({codigo:modelo},permanencia=.35); ev.iniciar(codigo); ventanas=[]
        frames=list(proyectar_kinect(codigo,rep['esqueleto']))
        for i,(pix,mundo) in enumerate(frames):
            actualizar_espejo(ev,codigo,pix,mundo,i*rep['duracion']/max(1,len(frames)-1)); ventanas.extend(ev.candidatos)
        registros.append((rep['etiqueta'],ventanas))
    p.pop('calibrando'); y=np.asarray([r[0] for r in registros]); opciones=[]
    if set(y)!={0,1}: p.update(habilitado=False,motivo='Validación sin ambas clases.'); return p
    margenes = (2.,) if codigo == "m06" else (1., 1.5, 2.)
    # Se exploran pesos, tolerancias y cortes con las ventanas de las personas de validación
    for margen in margenes:
        datos=[]
        for _,vs in registros:
            datos.append([(np.asarray([_distancia_2d(z[1],p,margen) for z in v]),np.asarray([z[2] for z in v])) for v in vs])
        fin=[float(d.max()) for vs in datos for d,g in vs]
        if not fin: continue
        # La escala típica de DTW permite combinar su distancia con el error geométrico
        escala=max(.10,float(np.median(fin)))
        for peso in (.25,.5,.75):
            # Por repetición se elige la mejor ventana y por ventana se exige que sus muestras sean suficientemente buenas
            s=np.asarray([min((float(np.max(peso*d/escala+(1-peso)*g)) for d,g in vs),default=np.inf) for vs in datos])
            # Evita exigir una coincidencia casi exacta con las coordenadas Kinect
            # En M07 se reserva un margen de 0,5 % en la distancia DTW normalizada
            # Una extensión corta es sensible a pequeños errores de posición
            margen_dtw_minimo = {"m06": .01, "m07": .005}.get(codigo, 0.)
            suelo = margen_dtw_minimo * peso / escala
            for corte in np.unique(np.r_[suelo, s[np.isfinite(s) & (s >= suelo)]]):
                ac=float(np.mean(s[y==0]<=corte)); ai=float(np.mean(s[y==1]<=corte))
                # La utilidad equilibra la aceptación de correctas y el rechazo de desviadas, con penalización extra al superar un 10 % de falsas aceptaciones
                utilidad=.5*(ac+1-ai)-.5*max(0.,ai-.10)
                minimo_correctas = .8 if codigo == "m06" else 0.
                if ac >= minimo_correctas and ac > 0 and ac-ai>.05:
                    opciones.append((utilidad,ac,-ai,peso,margen,float(corte),escala))
    # Si ningún corte separa las clases lo suficiente en validación, se deshabilita el detector
    if not opciones: p.update(habilitado=False,motivo='No hay separación útil en validación conjunta.'); return p
    _,ac,negai,peso,margen,corte,escala=max(opciones)
    p.update(habilitado=True,margen=margen,peso_dtw=peso,escala_dtw=escala,umbral=corte,umbral_rojo=corte+max(.05,.2*corte),correctas_val=ac,incorrectas_val=-negai,motivo='')
    return p

"""Detector DTW y avisos de postura para el asistente de movilidad."""

from collections import defaultdict
from dataclasses import dataclass
import json

import numpy as np


@dataclass(frozen=True)
class Regla:
    senal: str
    sentido: str
    inicio: float
    fin: float
    mensaje: str
    zona: str


@dataclass(frozen=True)
class Ejercicio:
    fase: tuple
    angulo_base: str
    reglas: tuple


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
ANTEBRAZO_I = "bilateral_min_antebrazo_profundidad_rel"
ANTEBRAZO_D = "bilateral_max_antebrazo_profundidad_rel"

# Los intervalos indican en qué tramo puede aparecer cada aviso.
# Sus límites de postura se calculan con las ejecuciones correctas de entrenamiento.
EJERCICIOS = {
    # Sentadilla profunda
    "m01": Ejercicio((ALTURA, CADERA), RODILLA, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más erguido.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más las rodillas.", "rodillas"),
    )),
    # Paso sobre un obstáculo
    "m02": Ejercicio((PASO, CADERA), CADERA, (
        Regla(TRONCO, "alto", .15, .85, "Mantén el tronco más erguido durante el paso.", "tronco"),
        Regla(LATERAL, "alto", .15, .85, "Reduce la inclinación lateral del tronco.", "tronco"),
    )),
    # Zancada en línea
    "m03": Ejercicio((ALTURA, RODILLA), RODILLA, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más erguido durante la zancada.", "tronco"),
        Regla(LATERAL, "alto", .20, .80, "Evita inclinar el tronco hacia un lado.", "tronco"),
    )),
    # Zancada lateral
    "m04": Ejercicio((PIES, ALTURA), RODILLA, (
        Regla(LATERAL, "alto", .25, .75, "Reduce la inclinación lateral del tronco.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más la rodilla de apoyo.", "rodillas"),
    )),
    # Sentarse y levantarse
    "m05": Ejercicio((ALTURA, RODILLA), RODILLA, (
        Regla(LATERAL, "alto", .10, .90, "Mantén el tronco centrado al sentarte y levantarte.", "tronco"),
        Regla(TRONCO, "alto", .15, .85, "Reduce un poco la inclinación del tronco.", "tronco"),
    )),
    # Elevación de pierna recta de pie
    "m06": Ejercicio((PASO, CADERA), CADERA, (
        Regla(LATERAL, "alto", .20, .80, "Mantén el tronco centrado al elevar la pierna.", "tronco"),
        Regla("rodilla_pierna_elevada_deg", "alto", .25, .75, "Mantén más extendida la rodilla de la pierna elevada.", "rodilla_elevada"),
    )),
    # Elevación lateral del brazo
    "m07": Ejercicio((BRAZO_IZQ, BRAZO_DER), BRAZO, (
        Regla(LATERAL, "alto", .15, .90, "Endereza un poco el tronco.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Mantén el codo un poco más extendido.", "codo_elevado"),
    )),
    # Extensión de hombro de pie
    "m08": Ejercicio(("bilateral_min_brazo_profundidad_rel", "bilateral_max_brazo_profundidad_rel"), BRAZO, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más quieto al llevar el brazo hacia atrás.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Mantén el codo un poco más extendido.", "codo_elevado"),
    )),
    # Rotación interna y externa del hombro
    "m09": Ejercicio((ANTEBRAZO_I, ANTEBRAZO_D), "bilateral_max_antebrazo_vertical_deg", (
        Regla(LATERAL, "alto", .15, .85, "Mantén el tronco centrado al girar el brazo.", "tronco"),
        Regla("codo_brazo_elevado_deg", "ambos", .20, .80, "Mantén la flexión del codo durante el giro.", "codo_elevado"),
    )),
    # Elevación del brazo en el plano escapular
    "m10": Ejercicio((BRAZO_IZQ, BRAZO_DER), BRAZO, (
        Regla(LATERAL, "alto", .15, .90, "Evita inclinar el tronco mientras elevas el brazo.", "tronco"),
        Regla("codo_brazo_elevado_deg", "alto", .25, .75, "Extiende un poco más el codo al elevar el brazo.", "codo_elevado"),
    )),
}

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


def valor_senal(senales, nombre):
    """Admite un valor por fotograma o un vector con toda la repetición."""
    if nombre in senales:
        return senales[nombre]
    if nombre not in DERIVADAS:
        return np.nan

    indicador_izq, indicador_der, medida_izq, medida_der = DERIVADAS[nombre]
    if not all(clave in senales for clave in DERIVADAS[nombre]):
        return np.nan

    izquierda, derecha = senales[indicador_izq], senales[indicador_der]
    lado_valido = np.isfinite(izquierda) & np.isfinite(derecha)
    medida = np.where(np.asarray(izquierda) >= derecha, senales[medida_izq], senales[medida_der])
    return np.where(lado_valido, medida, np.nan)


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
    destino = np.linspace(origen[0], origen[-1], puntos)
    return np.column_stack([np.interp(destino, origen, columna) for columna in serie.T])


def escalar_dtw(serie, canales):
    salida = np.array(serie, dtype=float, copy=True)
    salida[:, [nombre.endswith("_deg") for nombre in canales]] /= 180.0
    return salida


def distancia_dtw(serie, plantillas, radio):
    """Distancia mediana a las plantillas, con el mismo coste de la selección."""
    diferencia = serie[:, None, None, :] - plantillas.transpose(1, 0, 2)[None, :, :, :]
    local = np.mean(diferencia ** 2, axis=-1)
    n, m, n_plantillas = local.shape
    acumulado = np.full((n + 1, m + 1, n_plantillas), np.inf)
    acumulado[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - radio), min(m, i + radio) + 1):
            acumulado[i, j] = local[i - 1, j - 1] + np.minimum(
                acumulado[i - 1, j - 1], np.minimum(acumulado[i - 1, j], acumulado[i, j - 1])
            )
    return float(np.median(np.sqrt(acumulado[-1, -1] / n)))


def mejor_umbral(etiquetas, puntuaciones):
    etiquetas = np.asarray(etiquetas, dtype=int)
    puntuaciones = np.asarray(puntuaciones, dtype=float)
    if set(etiquetas) != {0, 1} or not np.isfinite(puntuaciones).all():
        raise ValueError("La calibración requiere puntuaciones válidas de las dos clases.")

    # Probamos los puntos en que cambia la clasificación con distancia >= umbral.
    candidatos = np.unique(puntuaciones)
    predicciones = puntuaciones[:, None] >= candidatos
    aciertos_positivos = (predicciones & (etiquetas[:, None] == 1)).sum(axis=0)
    f1 = 2 * aciertos_positivos / (predicciones.sum(axis=0) + etiquetas.sum())
    return float(candidatos[np.flatnonzero(f1 == f1.max())[-1]])


def puntuar_repeticion(modelo, senales, tiempos=None):
    canales = modelo["canales"]
    serie = remuestrear(senales, canales, modelo["puntos"], tiempos)
    if serie is None:
        return None
    plantillas = np.asarray(modelo["plantillas"])
    return distancia_dtw(escalar_dtw(serie, canales), plantillas, modelo["radio"])


def puntuar_base(modelo, senales):
    serie = np.asarray(valor_senal(senales, modelo["angulo_base"]))
    if serie.ndim != 1 or len(serie) < MIN_FOTOGRAMAS_VALIDOS or not np.isfinite(serie).all():
        return None
    return abs(float(serie.max()) - modelo["maximo_base_referencia"])


def ajustar_ejercicio(codigo, canales, entrenamiento, validacion, ajustes):
    """Cada repetición aporta persona, etiqueta, duración y un diccionario de señales."""
    spec = EJERCICIOS[codigo]
    puntos = int(ajustes["puntos_por_repeticion"])
    radio = int(ajustes["radio_banda_en_puntos"])
    n_ref = int(ajustes["referencias_por_comparacion"])
    if puntos < 5 or not 0 <= radio < puntos or n_ref < 1:
        raise ValueError("Revisa los ajustes DTW del JSON de selección.")

    correctas = [rep for rep in entrenamiento if rep["etiqueta"] == 0]
    referencias = [
        (rep, remuestrear(rep["senales"], canales, puntos))
        for rep in correctas
    ]
    referencias = [(rep, serie) for rep, serie in referencias if serie is not None]
    if len({rep["persona"] for rep, _ in referencias}) < n_ref:
        raise ValueError(f"{codigo}: faltan participantes con referencias DTW válidas.")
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

    modelo["feedback"] = ajustar_feedback(spec, correctas, puntos)
    return modelo


def ajustar_feedback(spec, correctas, puntos):
    def perfiles(nombres):
        series = [remuestrear(rep["senales"], nombres, puntos) for rep in correctas]
        return np.asarray([serie for serie in series if serie is not None])

    fase = perfiles(spec.fase)
    if len(fase) < 3:
        raise ValueError("Faltan repeticiones correctas para aprender la trayectoria de fase.")
    centro = np.median(fase, axis=0)
    q10, q90 = np.quantile(fase, (.10, .90), axis=0)
    recorrido = np.ptp(centro, axis=0)
    pisos = np.asarray([MARGEN_ANGULO if nombre.endswith("_deg") else MARGEN_RELATIVO for nombre in spec.fase])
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


class AsistenteMovilidad:
    """Inicio, recepción de fotogramas y cierre de una repetición ya delimitada."""

    def __init__(self, modelos, permanencia_s=.20, pausa_max_s=.25, cobertura_min=.90):
        self.modelos = modelos
        self.permanencia_s = permanencia_s
        self.pausa_max_s = pausa_max_s
        self.cobertura_min = cobertura_min
        self.codigo = None

    @classmethod
    def desde_json(cls, ruta, **opciones):
        with open(ruta, encoding="utf-8") as fichero:
            datos = json.load(fichero)
        if datos["version"] != 1:
            raise ValueError("Versión de modelo desconocida.")
        return cls(datos["ejercicios"], **opciones)

    def iniciar(self, codigo):
        self.modelo = self.modelos[codigo]
        self.codigo = codigo
        self.fase = 0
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
        if codigo == "m07":
            # Para la webcam, el tiempo de espera al inicio no indica en qué fase está el brazo.
            referencia = np.max(self.modelo["feedback"]["centro"], axis=1)
            n = len(referencia)
            self._reposo_brazo = float(np.quantile(referencia, .10))
            self._recorrido_brazo = max(30., float(referencia.max()) - self._reposo_brazo)
            sobre_pico = np.flatnonzero(referencia >= referencia.max() - .05 * self._recorrido_brazo)
            self._fase_pico_brazo = float(np.clip(np.median(sobre_pico) / (n - 1), .35, .65))

    def _exigir_repeticion(self):
        if self.codigo is None:
            raise RuntimeError("Llama a iniciar(codigo) antes de procesar una repetición.")

    def _respuesta_gris(self, mensaje):
        self._pendiente = None
        self._activo = None
        return {"estado": "gris", "fase": None, "zona": None, "mensaje": mensaje}

    def _estimar_fase(self, senales, transcurrido):
        perfil = self.modelo["feedback"]
        medidas = np.asarray([valor_senal(senales, k) for k in perfil["senales_fase"]], dtype=float)
        if not np.isfinite(medidas).all():
            return None

        centro = np.asarray(perfil["centro"])
        ultimo = len(centro) - 1
        temprano = transcurrido / perfil["duracion_max"]
        tardio = transcurrido / perfil["duracion_min"]
        primero = max(self.fase, min(ultimo, int(max(0., temprano - .20) * ultimo)))
        limite = max(primero, min(ultimo, int((tardio + .12) * ultimo)))
        opciones = np.arange(primero, limite + 1)
        residuo = np.sqrt(np.mean(((centro[opciones] - medidas) / perfil["escala"]) ** 2, axis=1))
        tiempo_central = min(1., (temprano + tardio) / 2)
        coste = residuo + .60 * np.abs(opciones / ultimo - tiempo_central)
        mejor = int(np.argmin(coste))
        if residuo[mejor] > 2.5:
            return None
        return int(opciones[mejor])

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

        lado = max(elegibles, key=elevaciones.get)
        elevacion = max(0., elevaciones[lado] - self._reposo_brazo)
        if self._lado_brazo is None:
            if elevacion < 15.:
                return None, "Levanta el brazo hacia el lado."
            self._lado_brazo = lado

        self._elevacion_maxima = max(self._elevacion_maxima, elevacion)
        if self._elevacion_maxima - elevacion >= 10.:
            self._brazo_bajando = True
        if self._brazo_bajando and elevacion <= 8.:
            self._brazo_terminado = True
        if self._brazo_terminado:
            return None, "Movimiento completado. Pulsa Terminar repetición."

        pico = self._fase_pico_brazo
        if self._brazo_bajando:
            progreso = 1. - (1. - pico) * elevacion / self._elevacion_maxima
        else:
            progreso = pico * min(1., elevacion / self._recorrido_brazo)
        fase = round(progreso * (self.modelo["puntos"] - 1))
        return max(self.fase, fase), None

    def actualizar(self, senales, tiempo_s, pose_fiable=True):
        """Recibe señales con la misma definición y unidades del preprocesamiento."""
        self._exigir_repeticion()
        tiempo_s = float(tiempo_s)
        if not np.isfinite(tiempo_s) or (self._tiempos and tiempo_s <= self._tiempos[-1]):
            raise ValueError("Usa tiempos finitos y estrictamente crecientes dentro de la repetición.")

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
        if self.codigo == "m07":
            fase, mensaje = self._fase_elevacion_lateral(senales)
        else:
            fase = self._estimar_fase(senales, tiempo_s - self._tiempos[0])
        if fase is None:
            return self._respuesta_gris(mensaje)

        self.fase = fase
        progreso = fase / (self.modelo["puntos"] - 1)
        reglas = [r for r in self.modelo["feedback"]["reglas"] if r["inicio"] <= progreso <= r["fin"]]
        if not reglas:
            return self._respuesta_gris("Esperando el tramo del movimiento que se evalúa.")

        candidatas = []
        n_validas = 0
        for regla in reglas:
            nombre = regla["senal"]
            if self.codigo == "m07" and nombre == "codo_brazo_elevado_deg":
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

        if not n_validas or (not candidatas and n_validas < len(reglas)):
            return self._respuesta_gris("Faltan medidas para valorar la postura.")

        aviso = max(candidatas, key=lambda par: par[0])[1] if candidatas else None
        clave = aviso["senal"] if aviso else "verde"
        if self._pendiente is None or self._pendiente[0] != clave:
            self._pendiente = (clave, tiempo_s)

        if tiempo_s - self._pendiente[1] >= self.permanencia_s:
            self._activo = clave

        if aviso and self._activo == clave:
            self._hubo_aviso = True
            return {"estado": "rojo", "fase": progreso, "zona": aviso["zona"], "mensaje": aviso["mensaje"]}
        if not aviso and self._activo == "verde":
            return {"estado": "verde", "fase": progreso, "zona": None, "mensaje": "Bien, sigue así."}
        return {"estado": "gris", "fase": progreso, "zona": None, "mensaje": "Comprobando la postura."}

    def terminar(self):
        """Clasifica la repetición completa si hay señal suficiente."""
        self._exigir_repeticion()
        sin_elevacion = self.codigo == "m07" and self._lado_brazo is None
        self.codigo = None
        respuesta = {"estado": "sin_evaluar", "distancia": None, "hubo_aviso": self._hubo_aviso}
        if sin_elevacion or len(self._tiempos) < MIN_FOTOGRAMAS_VALIDOS:
            return respuesta

        tiempos = np.asarray(self._tiempos)
        valores = np.asarray(self._observadas)
        validas = np.isfinite(valores).all(axis=1)
        if validas.mean() < self.cobertura_min or validas.sum() < MIN_FOTOGRAMAS_VALIDOS:
            return respuesta

        t_validos = tiempos[validas]
        if (t_validos[0] - tiempos[0] > self.pausa_max_s
                or tiempos[-1] - t_validos[-1] > self.pausa_max_s
                or np.max(np.diff(t_validos)) > self.pausa_max_s):
            return respuesta

        senales = dict(zip(self.modelo["canales"], valores[validas].T))
        distancia = puntuar_repeticion(self.modelo, senales, t_validos)
        estado = "desviacion" if distancia >= self.modelo["umbral"] else "referencia"
        return {"estado": estado, "distancia": distancia, "hubo_aviso": self._hubo_aviso}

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


# Las mismas coordenadas y medidas que en Preprocesamiento_dataset(3).ipynb.
ARTICULACIONES = [
    "pelvis", "columna", "pecho", "cuello", "cabeza", "punta_cabeza",
    "clavicula_izq", "hombro_izq", "codo_izq", "mano_izq",
    "clavicula_der", "hombro_der", "codo_der", "mano_der",
    "cadera_izq", "rodilla_izq", "tobillo_izq", "punta_pie_izq",
    "cadera_der", "rodilla_der", "tobillo_der", "punta_pie_der",
]
J = {nombre: i for i, nombre in enumerate(ARTICULACIONES)}


def angulo_entre(a, b):
    divisor = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    coseno = np.divide(np.sum(a * b, axis=-1), divisor, out=np.full(divisor.shape, np.nan), where=divisor > 1e-8)
    return np.rad2deg(np.arccos(np.clip(coseno, -1, 1)))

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


class Normalizador3D:
    """Acepta un diccionario con las articulaciones del preprocesamiento."""

    def __init__(self):
        self.origen_pelvis = None
        self.escala = None

    def extraer(self, articulaciones):
        puntos = np.asarray([
            articulaciones.get(nombre, (np.nan, np.nan, np.nan))
            for nombre in ARTICULACIONES
        ], dtype=float)
        pelvis = puntos[J["pelvis"]]
        torso = puntos[J["pecho"]] - pelvis
        if not np.isfinite(torso).all():
            return None

        if self.escala is None:
            escala = float(np.linalg.norm(torso))
            if escala <= 1e-8:
                return None
            self.escala = escala
            self.origen_pelvis = pelvis.copy()

        centrado = (puntos - pelvis) / self.escala
        desplazamiento = (pelvis - self.origen_pelvis) / self.escala
        senales = _obtener_senales_3d(centrado[None, :, :], desplazamiento[None, :])
        return {nombre: float(serie[0]) for nombre, serie in senales.items()}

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
    "m01": Ejercicio((RODILLA, CADERA), RODILLA, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más erguido.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más las rodillas.", "rodillas"),
    )),
    # Paso sobre un obstáculo
    "m02": Ejercicio((PASO, CADERA), CADERA, (
        Regla(TRONCO, "alto", .15, .85, "Mantén el tronco más erguido durante el paso.", "tronco"),
        Regla(LATERAL, "alto", .15, .85, "Reduce la inclinación lateral del tronco.", "tronco"),
    )),
    # Zancada en línea
    "m03": Ejercicio((CADERA, RODILLA), RODILLA, (
        Regla(TRONCO, "alto", .20, .80, "Mantén el tronco más erguido durante la zancada.", "tronco"),
        Regla(LATERAL, "alto", .20, .80, "Evita inclinar el tronco hacia un lado.", "tronco"),
    )),
    # Zancada lateral
    "m04": Ejercicio((PIES, RODILLA), RODILLA, (
        Regla(LATERAL, "alto", .25, .75, "Reduce la inclinación lateral del tronco.", "tronco"),
        Regla(RODILLA, "bajo", .38, .62, "Flexiona un poco más la rodilla de apoyo.", "rodillas"),
    )),
    # Sentarse y levantarse
    "m05": Ejercicio((CADERA, RODILLA), RODILLA, (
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


def ajustar_ejercicio(codigo, canales, entrenamiento, validacion, ajustes, canales_directo=None):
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
    modelo["parcial"] = ajustar_directo(codigo, canales_directo or canales, entrenamiento, validacion)
    modelo["directo"] = ajustar_ciclo(codigo, modelo, entrenamiento, validacion)
    modelo["objetivo"] = ajustar_objetivo(codigo, modelo, entrenamiento, validacion)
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
        pelvis = (puntos[J["cadera_izq"]] + puntos[J["cadera_der"]]) / 2
        pecho = (puntos[J["hombro_izq"]] + puntos[J["hombro_der"]]) / 2
        puntos[J["pelvis"]] = pelvis
        puntos[J["pecho"]] = pecho
        torso = pecho - pelvis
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


# Evaluación online: las señales de fase se fijan por su significado, pero sus
# límites, referencias, escalas y umbrales se aprenden de los datos.
ANCLAS = {
    'm01': (RODILLA, CADERA), 'm02': (PASO, CADERA),
    'm03': (RODILLA, CADERA), 'm04': (PIES, RODILLA),
    'm05': (RODILLA, CADERA), 'm06': (CADERA, PASO),
    'm07': (BRAZO,), 'm08': ('bilateral_min_brazo_profundidad_rel', 'bilateral_max_brazo_profundidad_rel'),
    'm09': (ANTEBRAZO_I, ANTEBRAZO_D), 'm10': (BRAZO,),
}
EXCLUIDAS_DIRECTO = {'pelvis_altura_rel', 'pelvis_desplazamiento_horizontal_rel'}


def _matriz(rep, canales):
    return remuestrear(rep, canales, len(next(iter(rep.values())))) if rep else None


def _remuestrear_matriz(x, n):
    t = np.linspace(0, 1, len(x))
    return np.column_stack([np.interp(np.linspace(0, 1, n), t, c) for c in x.T])


def _excursion(x, p):
    indices = p['indices_anclas']
    return np.sqrt(np.mean(((np.asarray(x)[..., indices] - np.asarray(p['reposo'])[indices]) / np.asarray(p['escala'])[indices]) ** 2, axis=-1))


def _distancia_directo(x, p):
    serie = (_remuestrear_matriz(x, p['puntos']) - p['reposo']) / p['escala']
    plantillas = np.asarray(p['plantillas'])
    dtw = distancia_dtw(serie, plantillas, p['radio'])
    extremo = np.median(np.sqrt(np.mean((plantillas[:, -1] - serie[-1]) ** 2, axis=1)))
    return float(max(dtw, extremo))


def _recorte(x, p):
    e = _excursion(x, p)
    pico = int(np.argmax(e))
    if pico < 4:
        return None
    if 'excursion_min' in p:
        if e[pico] < p['excursion_min']:
            return None
        # Igual que en directo: comenzar en el último fotograma de reposo.
        reposos = np.flatnonzero(e[:pico] <= p['reposo_max'])
        if not len(reposos):
            return None
        inicio = int(reposos[-1])
    else:
        inicio = 0
    fin = pico
    if p['modo'] == 'completo':
        vuelta = np.flatnonzero(e[pico+1:] <= p.get('reposo_max', np.inf))
        if not len(vuelta):
            return None
        fin = pico+1+int(vuelta[0]) if 'reposo_max' in p else len(x)-1
    rec = x[inicio:fin+1]
    return rec if len(rec) >= MIN_FOTOGRAMAS_VALIDOS else None


def puntuar_prefijo(modelo, senales):
    p = modelo.get('parcial', modelo['directo'])
    if not p['habilitado']:
        return None
    x = _matriz(senales, p['canales'])
    if x is None:
        return None
    x = _recorte(x, p)
    return None if x is None else _distancia_directo(x, p)


def _ajustar_referencias(codigo, canales, entrenamiento):
    canales = list(dict.fromkeys([*ANCLAS[codigo], *[k for k in canales if k not in EXCLUIDAS_DIRECTO]]))
    correctas = [(r, _matriz(r['senales'], canales)) for r in entrenamiento if r['etiqueta'] == 0]
    correctas = [(r, x) for r, x in correctas if x is not None]
    if len({r['persona'] for r, x in correctas}) < 2:
        raise ValueError('Faltan referencias correctas de personas distintas.')
    muestras = np.concatenate([_remuestrear_matriz(x, 24) for _, x in correctas])
    escala = np.maximum(np.quantile(muestras, .95, axis=0)-np.quantile(muestras, .05, axis=0), [1. if k.endswith('_deg') else .01 for k in canales])
    reposo = np.median([x[0] for _, x in correctas], axis=0)
    p = dict(canales=canales, reposo=reposo.tolist(), escala=escala.tolist(), puntos=24, radio=6,
             indices_anclas=[canales.index(k) for k in ANCLAS[codigo]], modo='completo' if codigo=='m05' else 'parcial')
    excursiones = [_excursion(x, p) for _, x in correctas]
    reposos = [float(e[0]) for e in excursiones]
    if p['modo'] == 'completo':
        reposos += [float(e[-1]) for e in excursiones]
    p['reposo_max'] = float(np.quantile(reposos, .95))
    p['excursion_min'] = float(np.quantile([e.max() for e in excursiones], .10))
    if p['excursion_min'] <= p['reposo_max']:
        p.update(habilitado=False, motivo='No se separa el reposo del movimiento.')
        return p
    grupos = defaultdict(list)
    picos, inicios, finales, duraciones = [], [], [], []
    extremos = []
    for r, x in correctas:
        rec = _recorte(x, p)
        if rec is None:
            continue
        grupos[r['persona']].append((_remuestrear_matriz(rec, p['puntos'])-reposo)/escala)
        extremos.append(rec[-1])
        e = _excursion(x, p)
        picos.append(float(e.max())); inicios.append(float(e[0])); finales.append(float(e[-1]))
        duraciones.append(r['duracion'])
    if len(grupos) < 2:
        raise ValueError('Faltan secuencias con movimiento observable.')
    p['plantillas'] = [np.median(xs, axis=0).tolist() for xs in grupos.values()]
    p['personas_plantilla'] = list(grupos)
    p['extremo_bajo'] = np.quantile(extremos, .10, axis=0).tolist()
    p['extremo_alto'] = np.quantile(extremos, .90, axis=0).tolist()
    p['duracion_max'] = float(max(duraciones)*3 + 2)
    p['habilitado'] = p['excursion_min'] > p['reposo_max']
    p['motivo'] = '' if p['habilitado'] else 'No se separa el reposo del movimiento.'
    return p


def ajustar_directo(codigo, canales, entrenamiento, validacion):
    try:
        p = _ajustar_referencias(codigo, canales, entrenamiento)
    except ValueError as error:
        return dict(canales=list(dict.fromkeys([*ANCLAS[codigo], *canales])), habilitado=False, motivo=str(error), modo='completo' if codigo=='m05' else 'parcial')
    if not p['habilitado']:
        return p
    pares = [(r['etiqueta'], puntuar_prefijo({'directo':p}, r['senales'])) for r in validacion]
    pares = [(y,d) for y,d in pares if d is not None]
    if set(y for y,d in pares) != {0,1}:
        p.update(habilitado=False, motivo='Validación sin ambas clases evaluables.')
        return p
    y,d = map(np.asarray, zip(*pares))
    # Optimización equilibrada: aceptar correctas y rechazar desviaciones.
    # Una banda estrecha alrededor del corte permite abstenerse.
    cortes = np.unique(d)
    candidatos = []
    for corte in cortes:
        aceptacion = np.mean(d[y==0] < corte)
        rechazo = np.mean(d[y==1] >= corte)
        candidatos.append(((aceptacion+rechazo)/2, min(aceptacion,rechazo), corte))
    _,_,corte = max(candidatos)
    p['umbral_verde'] = float(corte)
    p['umbral_rojo'] = float(max(corte, np.quantile(d[y==1], .25)))
    p['habilitado'] = bool(np.any(d[y==0]<p['umbral_verde']) and np.any(d[y==1]>=p['umbral_rojo']))
    p['motivo'] = '' if p['habilitado'] else 'Sin separación útil en validación.'
    return p


def seleccionar_canales_directo(codigo, candidatos, entrenamiento, validacion, base=(), fps=30):
    """Búsqueda hacia delante limitada a tres señales adicionales, sin test."""
    opciones = [k for k in dict.fromkeys(candidatos) if k not in EXCLUIDAS_DIRECTO and k not in ANCLAS[codigo]]
    pruebas = {}
    def evaluar(extra):
        clave = tuple(sorted(set(extra)))
        if clave in pruebas:
            return pruebas[clave]
        try:
            p = ajustar_directo(codigo, clave, entrenamiento, validacion)
        except ValueError:
            p = {'habilitado':False}
        correctas = [r for r in validacion if r['etiqueta']==0]
        incorrectas = [r for r in validacion if r['etiqueta']==1]
        def acierto(r):
            d = puntuar_prefijo({'directo':p},r['senales']) if p['habilitado'] else None
            return d is not None and (d < p['umbral_verde'] if r['etiqueta']==0 else d >= p['umbral_rojo'])
        a = float(np.mean([acierto(r) for r in correctas])) if correctas else 0.
        b = float(np.mean([acierto(r) for r in incorrectas])) if incorrectas else 0.
        pruebas[clave] = ((a+b)/2, min(a,b), -len(clave))
        return pruebas[clave]
    evaluar(())
    evaluar([k for k in base if k in opciones])
    actual = ()
    for _ in range(min(3,len(opciones))):
        actual = max([tuple(sorted((*actual,k))) for k in opciones if k not in actual],key=evaluar)
    # Validamos también la decisión causal del espejo en las tres mejores
    # combinaciones offline: evita elegir solo por la distancia al pico real.
    mejores = sorted(pruebas, key=pruebas.get, reverse=True)[:3]
    puntuaciones_online = {}
    for extra in mejores:
        perfil = ajustar_directo(codigo, extra, entrenamiento, validacion)
        aceptadas, rechazadas = [], []
        for rep in validacion:
            ev = EvaluadorParcial({codigo: {'directo':perfil}})
            ev.iniciar(codigo)
            hubo_rojo = False
            for i, valores in enumerate(zip(*rep['senales'].values())):
                respuesta = ev.actualizar(dict(zip(rep['senales'], valores)), i/fps)
                hubo_rojo |= respuesta['estado']=='rojo'
                if ev.completado:
                    break
            if rep['etiqueta']==0:
                aceptadas.append(ev.completado)
            else:
                rechazadas.append(hubo_rojo and not ev.completado)
        a = float(np.mean(aceptadas)) if aceptadas else 0.
        b = float(np.mean(rechazadas)) if rechazadas else 0.
        puntuaciones_online[extra] = ((a+b)/2, min(a,b), pruebas[extra][0], -len(extra))
    mejor = max(puntuaciones_online, key=puntuaciones_online.get)
    return list(dict.fromkeys([*ANCLAS[codigo], *mejor])), puntuaciones_online[mejor][0]


def mensaje_desviacion(p, x):
    """Indicación orientativa basada en la desviación respecto al rango aprendido."""
    bajo, alto = np.asarray(p['extremo_bajo']), np.asarray(p['extremo_alto'])
    diferencias = np.maximum(bajo-x, x-alto) / np.asarray(p['escala'])
    # Solo damos avisos interpretables, y únicamente tras clasificar en rojo.
    mensajes = []
    for i, nombre in enumerate(p['canales']):
        if diferencias[i] <= 0:
            continue
        alto_valor = x[i] > alto[i]
        if nombre.endswith('codo_flexion_deg'):
            mensaje = 'Estira un poco el codo.' if alto_valor else 'Flexiona un poco más el codo.'
        elif nombre.endswith('rodilla_flexion_deg'):
            mensaje = 'Reduce un poco la flexión de la rodilla.' if alto_valor else 'Flexiona un poco más la rodilla.'
        elif nombre == TRONCO or nombre == LATERAL:
            if not alto_valor:
                continue
            mensaje = 'Mantén el tronco más erguido y estable.'
        elif nombre.endswith('brazo_elevacion_deg'):
            mensaje = 'Baja un poco el brazo.' if alto_valor else 'Eleva un poco más el brazo.'
        else:
            continue
        mensajes.append((diferencias[i], mensaje))
    return max(mensajes)[1] if mensajes else 'El movimiento se aparta de la referencia. Vuelve al inicio y repítelo despacio.'


class EvaluadorParcial:
    """Mismo DTW aprendido en la prueba offline y en la webcam, sin límites angulares manuales."""
    def __init__(self, modelos, permanencia=.35, pausa_max=1.):
        self.modelos=modelos; self.permanencia=permanencia; self.pausa_max=pausa_max
        self.codigo=None

    def iniciar(self,codigo):
        self.codigo=codigo; self.perfil=self.modelos[codigo]['directo']
        self.pose=Normalizador3D(); self.completado=False; self.ultimo=None
        self._reiniciar(); self.ultima_distancia=None

    def _reiniciar(self):
        self.buffer=[]; self.inicio=None; self.desde=None; self.pico=0.; self.ultimo_calculo=None
        self.anterior=None

    def _respuesta(self,estado,mensaje,fase=0.):
        return dict(estado=estado,mensaje=mensaje,fase=float(np.clip(fase,0,1)),zona=None,completado=self.completado)

    def actualizar_3d(self,puntos,tiempo_s,pose_fiable=True):
        senales=self.pose.extraer(puntos) if pose_fiable else None
        return self.actualizar(senales or {},tiempo_s,senales is not None)

    def actualizar(self,senales,tiempo_s,pose_fiable=True):
        if self.completado:
            return self._respuesta('verde','Ejercicio realizado correctamente',1.)
        p=self.perfil
        if not p['habilitado']:
            return self._respuesta('gris','Este ejercicio no tiene una referencia suficientemente fiable.')
        if self.ultimo is not None and (tiempo_s <= self.ultimo or tiempo_s-self.ultimo>self.pausa_max):
            self._reiniciar()
        self.ultimo=tiempo_s
        x=np.asarray([valor_senal(senales,k) for k in p['canales']],dtype=float)
        if not pose_fiable or not np.isfinite(x).all():
            self._reiniciar()
            return self._respuesta('gris','No se ven bien las articulaciones. Ajusta el encuadre.')
        e=float(_excursion(x,p)); minimo=p['excursion_min']; reposo=p['reposo_max']
        if e<=reposo and (p['modo']!='completo' or self.pico<minimo):
            self._reiniciar(); self.buffer=[x]; self.inicio=tiempo_s
            return self._respuesta('gris','Realiza el movimiento.')
        if self.inicio is None:
            return self._respuesta('gris','Colócate en la posición inicial.')
        if tiempo_s-self.inicio>p['duracion_max']:
            self._reiniciar()
            return self._respuesta('gris','Vuelve a la posición inicial para repetir el ejercicio.')
        self.buffer.append(x); self.pico=max(self.pico,e)
        progreso=.8*min(1., self.pico/minimo)
        listo=(self.pico>=minimo and e<=reposo) if p['modo']=='completo' else e>=minimo
        if not listo or len(self.buffer)<5:
            self.desde=None; self.anterior=None
            return self._respuesta('gris','Continúa el movimiento.',progreso)
        # Limita el coste de DTW en tiempo real; los fotogramas siguen entrando.
        if self.ultimo_calculo is not None and tiempo_s-self.ultimo_calculo<.10 and self.anterior is not None:
            return self.anterior
        self.ultimo_calculo=tiempo_s
        serie=np.asarray(self.buffer)
        if p['modo']=='parcial':
            # Evalúa el prefijo observado hasta el pico, con extremo actual.
            pico=int(np.argmax(_excursion(serie,p)))
            if pico<4:
                return self._respuesta('gris','Comprobando el movimiento.',progreso)
            serie=serie[:pico+1]
        d=_distancia_directo(serie,p)
        actual=(x-p['reposo'])/p['escala']
        extremo=float(np.median(np.sqrt(np.mean((np.asarray(p['plantillas'])[:,-1]-actual)**2,axis=1))))
        d=max(d,extremo); self.ultima_distancia=d
        if d<p['umbral_verde']:
            if self.desde is None: self.desde=tiempo_s
            fraccion=(tiempo_s-self.desde)/max(self.permanencia,1e-6)
            if p['modo']=='completo' or fraccion>=1:
                self.completado=True
                resp=self._respuesta('verde','Ejercicio realizado correctamente',1.)
            else:
                resp=self._respuesta('gris','Mantén la postura un instante.',.8+.2*fraccion)
        else:
            self.desde=None
            if d>=p['umbral_rojo']:
                resp=self._respuesta('rojo',mensaje_desviacion(p,x),progreso)
            else:
                resp=self._respuesta('gris','No puedo valorar el movimiento con suficiente seguridad.',progreso)
        self.anterior=resp
        # Si el ciclo completo no se acepta, permitimos un nuevo intento.
        if p['modo']=='completo' and not self.completado:
            self._reiniciar()
        return resp

    def terminar(self):
        self.codigo=None; self._reiniciar()


# Detector de ciclos completos. Las anclas delimitan la repetición; la decisión
# final utiliza exclusivamente la distancia DTW sobre los canales seleccionados.
# Criterios de decisión fijados antes de consultar nuevos resultados de prueba.
MODOS_CICLO = ('original', 'moderada', 'flexible')
PESOS_CICLO = (0., .5, .75)
MAX_FALSAS_ACEPTACIONES_VAL = .10


def distancias_ciclo(modelo, senales, tiempos=None):
    """Tres distancias: absoluta y dos adaptaciones acotadas por entrenamiento.

    Conservamos parte de la distancia absoluta para no borrar diferencias de
    amplitud. No compensamos las señales con poca excursión.
    """
    canales = modelo['canales']
    x = remuestrear(senales, canales, modelo['puntos'], tiempos)
    if x is None:
        return None
    x = escalar_dtw(x, canales)
    refs = np.asarray(modelo['plantillas'], float)
    absoluta = distancia_dtw(x, refs, modelo['radio'])
    perfil = modelo['directo']
    suelo = np.asarray(perfil['suelo_amplitud'])
    limites = np.asarray(perfil['limites_factor'])
    reposo = np.asarray(perfil['tolerancia_reposo'])
    amp = np.ptp(x, axis=0)
    distancias = [absoluta]
    for fuerza, peso in ((.5, .5), (1., .75)):
        adaptadas = []
        for ref in refs:
            amplitud = np.ptp(ref, axis=0)
            variable = (amplitud > suelo) & (amp > suelo)
            factor = np.ones_like(amp)
            inferior = 1. + fuerza * (limites[0] - 1.)
            superior = 1. + fuerza * (limites[1] - 1.)
            factor[variable] = np.clip(amplitud[variable] / amp[variable],
                                       inferior[variable], superior[variable])
            desplazamiento = np.where(variable, np.clip(ref[0]-x[0],
                                         -fuerza*reposo, fuerza*reposo), 0.)
            adaptado = x[0] + desplazamiento + (x-x[0])*factor
            adaptadas.append(distancia_dtw(adaptado, ref[None], modelo['radio']))
        distancias.append((1-peso)*absoluta + peso*float(np.median(adaptadas)))
    return np.asarray(distancias)


def calibrar_decision_ciclo(pares, total):
    """Compara los tres modos sobre idénticos ciclos causales de validación.

    Los ciclos sin decisión cuentan en los denominadores. Exigimos como
    máximo un 10 % de falsas aceptaciones en validación. Es un criterio de
    diseño, no un umbral de postura ni una garantía sobre nuevas personas.
    """
    y = np.asarray([r[0] for r in pares], dtype=int)
    ds = np.asarray([r[1] for r in pares], dtype=float)
    total = np.asarray(total, dtype=int)
    if set(y) != {0, 1} or ds.shape != (len(y), 3) or not np.isfinite(ds).all() or np.any(total <= 0):
        raise ValueError('Validación causal insuficiente para comparar los modos.')
    resultados = []
    for j, modo in enumerate(MODOS_CICLO):
        d = ds[:, j]
        # Cada pareja de cortes define verde, incertidumbre y rojo.
        cortes = np.unique(np.r_[0., d, np.nextafter(d.max(), np.inf)])
        mejor = None
        for verde in cortes:
            ac = float(np.sum((y==0)&(d<verde))/total[0])
            ai = float(np.sum((y==1)&(d<verde))/total[1])
            if ai > MAX_FALSAS_ACEPTACIONES_VAL + 1e-12:
                continue
            for rojo in cortes[cortes>=verde]:
                ri = float(np.sum((y==1)&(d>=rojo))/total[1])
                rc = float(np.sum((y==0)&(d>=rojo))/total[0])
                cobertura = float(np.sum((d<verde)|(d>=rojo))/total.sum())
                utilidad = .5*(ac+ri)-ai-.5*rc
                clave = (utilidad, ac+ri, -ai, -rc, cobertura, ac, -(rojo-verde))
                if mejor is None or clave > mejor[0]:
                    mejor = (clave, dict(modo=modo, indice=j, umbral_verde=float(verde),
                        umbral_rojo=float(rojo), utilidad=float(utilidad),
                        correctas_aceptadas=ac, incorrectas_aceptadas=ai,
                        incorrectas_rechazadas=ri, correctas_rechazadas=rc,
                        cobertura=cobertura))
        resultados.append(mejor[1])
    # Si hay empate, preferimos el modo con menor adaptación.
    elegido = max(resultados, key=lambda r: (r['utilidad'],
        r['correctas_aceptadas']+r['incorrectas_rechazadas'],
        -r['incorrectas_aceptadas'], -r['correctas_rechazadas'],
        r['cobertura'], -r['indice']))
    return elegido, resultados


def ajustar_ciclo(codigo, modelo, entrenamiento, validacion):
    anclas = list(ANCLAS[codigo])
    parcial = modelo['parcial']
    canales = list(dict.fromkeys([*modelo['canales'], *anclas, *parcial['canales']]))
    # Las señales opcionales de feedback no bloquean la clasificación final.
    matrices = [_matriz(r['senales'], anclas) for r in entrenamiento if r['etiqueta'] == 0]
    matrices = [x for x in matrices if x is not None]
    if len(matrices) < 3:
        raise ValueError(f'{codigo}: faltan referencias para delimitar el movimiento.')
    muestras = np.concatenate([_remuestrear_matriz(x, 32) for x in matrices])
    escala = np.maximum(np.quantile(muestras,.95,axis=0)-np.quantile(muestras,.05,axis=0),
                        [1. if k.endswith('_deg') else .01 for k in anclas])
    excursiones = [np.sqrt(np.mean(((x-x[0])/escala)**2,axis=1)) for x in matrices]
    picos = np.array([e.max() for e in excursiones])
    finales = np.array([e[-1] for e in excursiones])
    ruido = np.array([np.max(e[:max(1,len(e)//20)]) for e in excursiones])
    amplitud = float(np.quantile(picos,.10))
    # Fracciones de amplitud para segmentar, no para juzgar la postura.
    inicio = float(np.clip(np.quantile(ruido,.90), .05*amplitud, .25*amplitud))
    retorno = float(np.clip(np.quantile(finales,.90), inicio, .65*amplitud))
    pico = max(retorno*1.1, .40*amplitud)
    duraciones = [r['duracion'] for r in entrenamiento if r['etiqueta']==0]
    p = dict(modo='ciclo_completo', habilitado=bool(amplitud>1e-8), motivo='',
             canales=canales, anclas=anclas, escala_anclas=escala.tolist(),
             inicio=inicio, retorno=retorno, pico_min=pico,
             duracion_min=max(.15,float(np.quantile(duraciones,.10))*.45),
             duracion_max=max(5.,float(np.quantile(duraciones,.95))*4),
             umbral_verde=float(modelo['umbral']), umbral_rojo=float(modelo['umbral']),
             calibracion='umbral DTW completo', n_validacion=0)
    # Variabilidad observada exclusivamente en ejecuciones correctas de entrenamiento.
    completas = [remuestrear(r['senales'], modelo['canales'], modelo['puntos'])
                 for r in entrenamiento if r['etiqueta']==0]
    completas = np.array([escalar_dtw(x,modelo['canales']) for x in completas if x is not None])
    amplitudes = np.ptp(completas,axis=1)
    med = np.median(amplitudes,axis=0)
    suelo = np.maximum(.25*med, [2/180 if k.endswith('_deg') else .015 for k in modelo['canales']])
    bajo = np.quantile(amplitudes,.10,axis=0); alto = np.quantile(amplitudes,.90,axis=0)
    factor = np.clip(alto/np.maximum(bajo,suelo),1.,2.)
    # Limitar la compensación de reposo a la variabilidad observada.
    tolerancia = np.minimum(np.ptp(np.quantile(completas[:,0,:],[.10,.90],axis=0),axis=0), .25*med)
    p.update(suelo_amplitud=suelo.tolist(), limites_factor=[(1/factor).tolist(),factor.tolist()],
             tolerancia_reposo=tolerancia.tolist(), peso_adaptacion=0., feedback_validado=False,
             modo_adaptacion='original', indice_adaptacion=0, comparacion_validacion=[],
             decision_calibrada=False)
    modelo['directo']=p
    # Calibramos con exactamente el mismo recorte causal utilizado en la webcam.
    pares=[]
    for r in validacion:
        ev=EvaluadorDirecto({codigo:modelo}, feedback=False)
        ev.iniciar(codigo)
        n=len(next(iter(r['senales'].values())))
        for i, fila in enumerate(zip(*r['senales'].values())):
            ev.actualizar(dict(zip(r['senales'],fila)), i*r['duracion']/max(1,n-1))
            if ev.ultima_decision is not None:
                if ev.ultimas_distancias is not None and np.isfinite(ev.ultimas_distancias).all():
                    pares.append((r['etiqueta'],ev.ultimas_distancias))
                break
    p['n_validacion']=len(pares)
    if {y for y,d in pares} == {0,1}:
        total = [sum(r['etiqueta']==i for r in validacion) for i in (0,1)]
        elegido, comparacion = calibrar_decision_ciclo(pares, total)
        p.update(peso_adaptacion=PESOS_CICLO[elegido['indice']],
                 modo_adaptacion=elegido['modo'], indice_adaptacion=elegido['indice'],
                 umbral_verde=elegido['umbral_verde'], umbral_rojo=elegido['umbral_rojo'],
                 calibracion='validación causal: selección entre tres modos',
                 decision_calibrada=True, comparacion_validacion=comparacion,
                 aceptacion_correctas_val=elegido['correctas_aceptadas'],
                 aceptacion_incorrectas_val=elegido['incorrectas_aceptadas'],
                 cobertura_val=elegido['cobertura'])
    else:
        p['motivo']='Validación causal sin ambas clases: no se emite decisión final.'
    if parcial.get('habilitado'):
        p['feedback_validado']=True
        avisos={0:[],1:[]}
        for r in validacion:
            ev=EvaluadorDirecto({codigo:modelo}); ev.iniciar(codigo)
            n=len(next(iter(r['senales'].values())))
            hubo=False
            for i,fila in enumerate(zip(*r['senales'].values())):
                respuesta=ev.actualizar(dict(zip(r['senales'],fila)),i*r['duracion']/max(1,n-1))
                if ev.ultima_decision is not None: break
                hubo |= respuesta['estado']=='rojo'
            avisos[r['etiqueta']].append(hubo)
        p['feedback_validado']=bool(avisos[0] and avisos[1] and not any(avisos[0]) and any(avisos[1]))
    return p


class EvaluadorDirecto:
    """Segmenta un ciclo y lo clasifica con DTW completo. Feedback parcial opcional."""
    def __init__(self, modelos, permanencia=.15, pausa_max=1., feedback=True):
        self.modelos=modelos; self.permanencia=permanencia; self.pausa_max=pausa_max
        self.feedback=feedback; self.codigo=None

    def iniciar(self,codigo):
        self.codigo=codigo; self.modelo=self.modelos[codigo]; self.perfil=self.modelo['directo']
        if self.perfil.get('modo')!='ciclo_completo':
            raise ValueError('Regenera el JSON con el notebook de ajuste actualizado.')
        self.pose=Normalizador3D(); self.completado=False; self.ultimo=None
        self.ultima_distancia=None; self.ultimas_distancias=None; self.ultima_decision=None; self._limpiar()

    def _limpiar(self):
        self.base=None; self.buffer=[]; self.tiempos=[]; self.activo=False
        self.pico=0.; self.retorno_desde=None; self.ultimo_aviso=None
        self.aviso=None; self.inicio=None; self.ultimo_valido=None; self.perdidos=0; self.recibidos=0

    def _respuesta(self,estado,mensaje,fase=0.):
        return dict(estado=estado,mensaje=mensaje,fase=float(np.clip(fase,0,1)),zona=None,completado=self.completado)

    def actualizar_3d(self,puntos,tiempo_s,pose_fiable=True):
        senales=self.pose.extraer(puntos) if pose_fiable else None
        return self.actualizar(senales or {},tiempo_s,senales is not None)

    def actualizar(self,senales,tiempo_s,pose_fiable=True):
        if self.completado:
            return self._respuesta('verde','Ejercicio realizado correctamente',1.)
        p=self.perfil; m=self.modelo
        if not p['habilitado']:
            return self._respuesta('gris','No hay referencias suficientes para delimitar este ejercicio.')
        x=np.array([valor_senal(senales,k) for k in m['canales']],float)
        a=np.array([valor_senal(senales,k) for k in p['anclas']],float)
        if self.ultimo is not None and (tiempo_s<=self.ultimo or tiempo_s-self.ultimo>self.pausa_max):
            self._limpiar()
        self.ultimo=tiempo_s
        if not pose_fiable or not np.isfinite(np.r_[x,a]).all():
            if self.activo:
                self.recibidos += 1; self.perdidos += 1
            self.aviso=None
            if self.ultimo_valido is not None and tiempo_s-self.ultimo_valido>.35:
                self._limpiar()
            return self._respuesta('gris','No se ven bien las articulaciones. Ajusta el encuadre.')
        if self.ultimo_valido is not None and tiempo_s-self.ultimo_valido>.35:
            self._limpiar()
        self.ultimo_valido=tiempo_s
        if self.base is None:
            self.base=a.copy(); self.buffer=[dict(senales)]; self.tiempos=[tiempo_s]
            return self._respuesta('gris','Empieza desde la posición inicial.')
        e=float(np.sqrt(np.mean(((a-self.base)/p['escala_anclas'])**2)))
        if not self.activo:
            if e<p['inicio']:
                self.buffer=[dict(senales)]; self.tiempos=[tiempo_s]
                if self.ultima_decision=='rojo':
                    return self._respuesta('rojo','El movimiento se aparta de la referencia. Inténtalo otra vez.')
                return self._respuesta('gris','Realiza el movimiento completo.')
            self.activo=True; self.inicio=tiempo_s; self.ultima_decision=None
            self.ultima_distancia=None; self.ultimas_distancias=None
        self.recibidos += 1
        self.buffer.append(dict(senales)); self.tiempos.append(tiempo_s)
        self.pico=max(self.pico,e)
        duracion=tiempo_s-self.tiempos[0]
        if duracion>p['duracion_max']:
            self._limpiar(); return self._respuesta('gris','Vuelve a la posición inicial para repetir el ejercicio.')
        progreso=.5*min(1.,self.pico/max(p['pico_min'],1e-8))
        if self.pico>=p['pico_min']:
            progreso=.5+.4*np.clip(1-e/max(self.pico,1e-8),0,1)
        if e<=p['retorno'] and self.pico>=p['pico_min']:
            if self.retorno_desde is None: self.retorno_desde=tiempo_s
            if duracion>=p['duracion_min'] and len(self.buffer)>=MIN_FOTOGRAMAS_VALIDOS:
                # El primer retorno válido termina el ciclo; no exige mantener el pico.
                serie={k:np.array([valor_senal(r,k) for r in self.buffer]) for k in m['canales']}
                ds = distancias_ciclo(m,serie,self.tiempos) if self.perdidos/max(1,self.recibidos)<=.20 else None
                self.ultimas_distancias=ds
                if 'indice_adaptacion' not in p:
                    raise ValueError('Regenera el JSON con el notebook de ajuste actualizado.')
                d=float(ds[p['indice_adaptacion']]) if ds is not None else None
                self.ultima_distancia=d
                if d is None or not np.isfinite(d):
                    self.ultima_decision='gris'; self._limpiar()
                    return self._respuesta('gris','No hay una secuencia válida. Repite el ejercicio.')
                if not p.get('decision_calibrada', False):
                    self.ultima_decision='gris'; self._limpiar()
                    return self._respuesta('gris','No hay calibración suficiente para valorar este ejercicio.')
                if d<p['umbral_verde']:
                    self.completado=True; self.ultima_decision='verde'
                    return self._respuesta('verde','Ejercicio realizado correctamente',1.)
                if d>=p['umbral_rojo']:
                    self.ultima_decision='rojo'; self._limpiar()
                    return self._respuesta('rojo','El movimiento se aparta de la referencia. Inténtalo otra vez.')
                self.ultima_decision='gris'; self._limpiar()
                return self._respuesta('gris','No puedo valorar el movimiento con seguridad. Repite el ejercicio.')
        else:
            self.retorno_desde=None
        # Aviso parcial solo cerca del extremo y con todas las señales fiables.
        parcial=m.get('parcial',{})
        if self.feedback and p.get('feedback_validado',False) and parcial.get('habilitado') and parcial.get('modo')=='parcial' and e>=.9*self.pico and self.pico>=p['pico_min']:
            v=np.array([valor_senal(senales,k) for k in parcial['canales']],float)
            if np.isfinite(v).all() and (self.ultimo_aviso is None or tiempo_s-self.ultimo_aviso>=.15):
                self.ultimo_aviso=tiempo_s
                serie=np.array([[valor_senal(r,k) for k in parcial['canales']] for r in self.buffer])
                if len(serie)>=5 and np.isfinite(serie).all() and _excursion(v,parcial)>=parcial['excursion_min']:
                    d=_distancia_directo(serie,parcial)
                    self.aviso=mensaje_desviacion(parcial,v) if d>=parcial['umbral_rojo'] else None
                else: self.aviso=None
            elif not np.isfinite(v).all(): self.aviso=None
            if self.aviso:
                return self._respuesta('rojo',self.aviso,progreso)
        else: self.aviso=None
        mensaje='Vuelve a la posición inicial.' if self.pico>=p['pico_min'] and e<.9*self.pico else 'Continúa el movimiento.'
        return self._respuesta('gris',mensaje,progreso)

    def terminar(self):
        self.codigo=None; self._limpiar()

# Detector de llegada a la postura objetivo. El ciclo completo se conserva
# para el estudio experimental y para ejercicios que requieren un retorno.
def _distancia_objetivo(perfil, ventana, base=None):
    """Distancia a una familia de posturas aprendidas, no a un ángulo exacto.

    Solo se adapta la amplitud de las anclas; el tronco y las demás medidas
    conservan su información absoluta. La compensación del reposo es acotada.
    """
    x = np.asarray(ventana, float)
    refs = np.asarray(perfil['referencias'], float)
    escala = np.asarray(perfil['escala'], float)
    ids = perfil['indices_anclas']
    fuerza = perfil['adaptacion']
    dif = x[:, None, :] - refs[None, :, :]
    if fuerza and base is not None:
        reposos = np.asarray(perfil['reposos_referencia'])
        limite = fuerza * np.asarray(perfil['tolerancia_reposo'])
        cambio = np.clip(np.asarray(base)[None, :] - reposos, -limite, limite)
        dif[:, :, ids] -= cambio[None, :, ids]
        # No se borra la amplitud: solo se resta una tolerancia aprendida y acotada.
        margen = fuerza * np.asarray(perfil['tolerancia_amplitud'])[ids]
        dif[:, :, ids] = np.sign(dif[:, :, ids]) * np.maximum(
            np.abs(dif[:, :, ids]) - margen, 0.)
    normal = np.abs(dif) / escala
    d = np.sqrt(np.mean(normal**2, axis=2))
    tronco = [i for i,k in enumerate(perfil['canales']) if k in (TRONCO,LATERAL)]
    if tronco:
        # Evitar que una desviación del tronco desaparezca al promediar canales.
        d = np.maximum(d, np.max(normal[:,:,tronco],axis=2))
    return float(np.max(np.min(d, axis=1)))


def _ventanas_objetivo(p, x, tiempos):
    """Mismas ventanas causales que en el espejo, sin etiquetas por fotograma."""
    ids = p['indices_anclas']; escala = np.asarray(p['escala'])[ids]
    base = x[0]; ventana = []
    for t, fila in zip(tiempos, x):
        if ventana and t-ventana[-1][0]>p['pausa_max']: ventana=[]
        e = np.sqrt(np.mean(((fila[ids]-base[ids])/escala)**2))
        if e < p['excursion_min']:
            ventana=[]; continue
        ventana.append((t,fila))
        while len(ventana)>1 and t-ventana[1][0]>=p['permanencia']: ventana.pop(0)
        if t-ventana[0][0]>p['ventana_max']:
            ventana=[]; continue
        if len(ventana)>=3 and t-ventana[0][0]>=p['permanencia']:
            yield np.asarray([v for _,v in ventana]), base


def ajustar_objetivo(codigo, modelo, entrenamiento, validacion):
    if codigo == 'm05':
        return {'modo':'ciclo','habilitado':bool(modelo['directo']['decision_calibrada']), 'motivo':'Requiere sentarse y levantarse.'}
    canales=list(dict.fromkeys([*ANCLAS[codigo], *modelo['canales'], LATERAL, TRONCO]))
    canales=[k for k in canales if k not in EXCLUIDAS_DIRECTO]
    p={'modo':'objetivo','habilitado':False,'canales':canales,'motivo':'Referencias insuficientes.'}
    correctas=[(r,_matriz(r['senales'],canales)) for r in entrenamiento if r['etiqueta']==0]
    correctas=[(r,x) for r,x in correctas if x is not None]
    if len({r['persona'] for r,x in correctas})<2: return p
    muestras=np.concatenate([_remuestrear_matriz(x,32) for r,x in correctas])
    escala=np.maximum(np.ptp(np.quantile(muestras,[.05,.95],axis=0),axis=0),[5. if k.endswith('_deg') else .03 for k in canales])
    ids=[canales.index(k) for k in ANCLAS[codigo]]
    grupos=defaultdict(list); bases=defaultdict(list); extremos=[]; excursiones=[]; reposos=[]; amplitudes=[]
    for r,x in correctas:
        e=np.sqrt(np.mean(((x[:,ids]-x[0,ids])/escala[ids])**2,axis=1)); pico=int(np.argmax(e))
        if pico<2 or e[pico]<=1e-8: continue
        cerca=x[e>=.90*e[pico]]; extremo=np.median(cerca,axis=0)
        grupos[r['persona']].append(extremo); bases[r['persona']].append(x[0])
        extremos.extend(cerca.tolist()); excursiones.append(e[pico]); reposos.append(x[0]); amplitudes.append(np.abs(extremo-x[0]))
    if len(grupos)<2: return p
    extremos=np.asarray(extremos); reposos=np.asarray(reposos); amplitudes=np.asarray(amplitudes)
    bajo,alto=np.quantile(extremos,[.10,.90],axis=0)
    amplitud_med=np.median(amplitudes,axis=0)
    margen=np.minimum(np.maximum(alto-bajo,.10*amplitud_med),.25*amplitud_med)
    reposo=np.minimum(np.ptp(np.quantile(reposos,[.10,.90],axis=0),axis=0),.20*amplitud_med)
    p.update(referencias=[np.median(xs,axis=0).tolist() for xs in grupos.values()],
        reposos_referencia=[np.median(bases[k],axis=0).tolist() for k in grupos],
        escala=escala.tolist(),indices_anclas=ids,excursion_objetivo=float(np.median(excursiones)),
        extremo_bajo=bajo.tolist(),extremo_alto=alto.tolist(),tolerancia_reposo=reposo.tolist(),
        tolerancia_amplitud=margen.tolist(),permanencia=.25,ventana_max=.9,pausa_max=.9)
    total=[sum(r['etiqueta']==i for r in validacion) for i in (0,1)]
    if min(total)==0: return p
    datos=[]
    for r in validacion:
        x=_matriz(r['senales'],canales)
        if x is not None and r['duracion']>0: datos.append((r['etiqueta'],x,np.linspace(0,r['duracion'],len(x))))
    alternativas=[]
    for fuerza in (0.,.5,1.):
        for fraccion in (.45,.65,.85):
            q=dict(p,adaptacion=fuerza,excursion_min=float(fraccion*np.quantile(excursiones,.10)))
            pares=[]
            for y,x,t in datos:
                ds=[_distancia_objetivo(q,w,b) for w,b in _ventanas_objetivo(q,x,t)]
                if ds: pares.append((y,min(ds),max(ds)))
            if {r[0] for r in pares}!={0,1}: continue
            y,d,peor=map(np.asarray,zip(*pares)); cortes=np.unique(np.r_[0.,d,np.nextafter(d.max(),np.inf)])
            for c in cortes:
                ac=float(np.sum((y==0)&(d<c))/total[0]); ai=float(np.sum((y==1)&(d<c))/total[1])
                if ai>MAX_FALSAS_ACEPTACIONES_VAL+1e-12: continue
                clave=(ac-2*ai,ac,-ai,-fuerza,fraccion)
                rojo=float(max(c,np.nextafter(np.max(peor[y==0]),np.inf)))
                alternativas.append((clave,dict(adaptacion=fuerza,fraccion_excursion=fraccion,excursion_min=q['excursion_min'],
                    umbral_verde=float(c),umbral_rojo=rojo,aceptacion_correctas_val=ac,aceptacion_incorrectas_val=ai)))
    if not alternativas:
        p['motivo']='Validación sin ambas clases evaluables.'; return p
    p.update(max(alternativas,key=lambda par:par[0])[1]); p['habilitado']=p['aceptacion_correctas_val']>0
    p['motivo']='' if p['habilitado'] else 'No se encontró aceptación útil con el límite de falsas aceptaciones.'
    return p


class EvaluadorObjetivo(EvaluadorDirecto):
    """Evaluación causal de llegada al objetivo, sin exigir retorno salvo M05."""
    def iniciar(self,codigo):
        super().iniciar(codigo)
        self.obj=self.modelo['objetivo']; self.ventana=[]; self.base_obj=None
        self.ultimo_obj=None; self.ultima_distancia=None

    def actualizar(self,senales,tiempo_s,pose_fiable=True):
        p=self.obj
        if p['modo']=='ciclo': return super().actualizar(senales,tiempo_s,pose_fiable)
        if self.completado: return self._respuesta('verde','Ejercicio realizado correctamente',1.)
        if not p['habilitado']:
            return self._respuesta('gris','Este ejercicio todavía no dispone de una evaluación fiable.')
        x=np.array([valor_senal(senales,k) for k in p['canales']],float)
        if not pose_fiable or not np.isfinite(x).all():
            self.ventana=[]; self.ultima_decision=None
            return self._respuesta('gris','No se ven bien las articulaciones. Ajusta el encuadre.')
        if self.ultimo_obj is not None and (tiempo_s<=self.ultimo_obj or tiempo_s-self.ultimo_obj>p['pausa_max']): self.ventana=[]
        self.ultimo_obj=tiempo_s
        ids=p['indices_anclas']; escala=np.asarray(p['escala'])[ids]
        if self.base_obj is None: self.base_obj=x.copy()
        e=float(np.sqrt(np.mean(((x[ids]-self.base_obj[ids])/escala)**2)))
        progreso=.85*min(1.,e/max(p['excursion_objetivo'],1e-8))
        if e<p['excursion_min']:
            self.ventana=[]; self.ultima_decision=None
            return self._respuesta('gris','Continúa el movimiento hacia la postura indicada.',progreso)
        self.ventana.append((tiempo_s,x))
        while len(self.ventana)>1 and tiempo_s-self.ventana[1][0]>=p['permanencia']: self.ventana.pop(0)
        if len(self.ventana)<3 or tiempo_s-self.ventana[0][0]<p['permanencia']:
            return self._respuesta('gris','Mantén la postura un instante.',progreso)
        if tiempo_s-self.ventana[0][0]>p['ventana_max']:
            self.ventana=[]; return self._respuesta('gris','Comprobando la postura.',progreso)
        d=_distancia_objetivo(p,[v for t,v in self.ventana],self.base_obj); self.ultima_distancia=d
        if d<p['umbral_verde']:
            self.completado=True; self.ultima_decision='verde'
            return self._respuesta('verde','Ejercicio realizado correctamente',1.)
        if d>=p['umbral_rojo']:
            self.ultima_decision='rojo'
            mensaje=mensaje_desviacion(p,x).replace('El movimiento se aparta de la referencia. Vuelve al inicio y repítelo despacio.','Ajusta la postura según las instrucciones del ejercicio.')
            return self._respuesta('rojo',mensaje,progreso)
        self.ultima_decision=None
        return self._respuesta('gris','Sigue ajustando la postura.',progreso)

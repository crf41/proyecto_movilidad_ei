"""Interfaz local del espejo. 
Ejecuta python interfaz_espejo.py --help."""

import argparse
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox
import cv2 as cv
import numpy as np
from PIL import Image, ImageTk, ImageOps
from asistente_movilidad import (
    ACTIVOS_DTW, CICLOS_FLEXION, 
    AsistenteMovilidad, 
    EvaluadorDirecto,
    actualizar_espejo, 
    pose_evaluable,
)

# Rutas relativas a la carpeta del proyecto, para no depender del directorio desde el que se ejecute
RAIZ = Path(__file__).resolve().parent
MODELO_PROYECTO = RAIZ / "datos_procesados" / "modelo_movilidad" / "modelo_movilidad.json"
MODELO_POSE = RAIZ / "pose_landmarker_lite.task"

# Aquí se relaciona el identificador de cada ejercicio con el nombre que ve el usuario
# Los códigos de ejercicio son los mismos que en el modelo de movilidad
EJERCICIOS = {
    "m05": "Sentadilla profunda",
    "m02": "Zancada lateral",
    "m03": "Sentarse y levantarse",
    "m04": "Elevación de pierna recta de pie",
    "m01": "Elevación lateral del brazo",
    "m06": "Extensión de hombro de pie",
    "m07": "Elevación del brazo hacia delante",
}

# Ejercicios que se deben realizar de lado (o perfil) respecto a la cámara
EJERCICIOS_DE_PERFIL = {"m05", "m03", "m04", "m06"}

# Intrucciones que se muestran al usuario para cada ejercicio
INSTRUCCIONES = {
    "m05": "Pulsa Listo y cuando aparezca «BAJA», baja de forma controlada en la sentadilla. Vuelve a ponerte de pie cuando aparezca «SUBE».",
    "m02": "Pulsa Listo y cuando aparezca «PASO LATERAL», da un paso hacia un lado y flexiona esa rodilla. Vuelve al centro cuando se indique.",
    "m03": "Pulsa Listo y acércate a la silla. Quédate de pie, de perfil y con el cuerpo entero visible. Cuando aparezca «SIÉNTATE», baja despacio a la silla y levántate.",
    "m04": "Con todo el cuerpo visible y la rodilla recta, eleva una pierna hacia delante y mantén la postura unos segundos",
    "m01": "Eleva un brazo hacia el lado aproximadamente hasta la altura del hombro, con el codo extendido y sin inclinar el tronco. Mantén el brazo elevado un instante.",
    "m06": "De perfil eleva un poco el brazo visible hacia atrás. Mantén el codo recto y el tronco erguido. Mantén la postura un segundo.",
    "m07": "Eleva el brazo hacia delante hasta la altura del hombro. Puedes hacerlo en diagonal. Mantén el codo recto un instante.",
}

# Añade a cada instrucción la orientación que debe tener la persona respecto a la cámara
INSTRUCCIONES = {
    codigo: f"{'PONTE DE PERFIL' if codigo in EJERCICIOS_DE_PERFIL else 'PONTE DE FRENTE'}\n{texto}"
    for codigo, texto in INSTRUCCIONES.items()
}

# Índices de las articulaciones (puntos) que devuelve MediaPipe y su nombre interno
ARTICULACIONES_MP = {
    11: "hombro_izq", 12: "hombro_der", 13: "codo_izq", 14: "codo_der",
    15: "mano_izq", 16: "mano_der", 23: "cadera_izq", 24: "cadera_der",
    25: "rodilla_izq", 26: "rodilla_der", 27: "tobillo_izq", 28: "tobillo_der",
}

# Pares de articulaciones que forman los segmentos del esqueleto que se dibujan en pantalla
TRONCO = ((11, 12), (11, 23), (12, 24), (23, 24))
BRAZOS = {11: ((11, 13), (13, 15)), 12: ((12, 14), (14, 16))}
PIERNAS = {27: ((23, 25), (25, 27)), 28: ((24, 26), (26, 28))}
ENLACES = TRONCO + BRAZOS[11] + BRAZOS[12] + PIERNAS[27] + PIERNAS[28]

# Colores de la interfaz y del esqueleto dibujado sobre la cámara
# Son los estados de evaluación: gris (neutral), verde (correcto), rojo (incorrecto + corrección)
COLORES = {"gris": "#b2c5d6", "verde": "#86edd1", "rojo": "#ff9d9a"}
COLOR_VIDEO = {estado: tuple(bytes.fromhex(color[1:])[::-1]) for estado, color in COLORES.items()}
FONDO = "#08131f"
PANEL = "#102332"
PANEL_ALT = "#182f41"
BORDE = "#345265"
TEXTO = "#f4f9ff"
SUAVE = "#c2d4e4"
ACENTO = "#9ce9d9"
# Confianza mínima de MediaPipe para considerar fiable una articulación
UMBRAL_VISIBILIDAD = .55
FUENTE = "Segoe UI"


# Comprueba qu un punto detectado tiene suficiente confianza y coordenadas válidas
def visible(punto, comprobar_limites=False):
    confianza = getattr(punto, "visibility", None)
    if confianza is None or confianza < UMBRAL_VISIBILIDAD:
        return False
    if not np.isfinite((punto.x, punto.y, punto.z)).all():
        return False
    return not comprobar_limites or (0 <= punto.x <= 1 and 0 <= punto.y <= 1)


# Construye la matriz de cámara a partir del ancho, alto y campo de visión horizontal
def matriz_camara(ancho, alto, fov):
    focal = ancho / (2 * np.tan(np.deg2rad(fov / 2)))
    return np.array([[focal, 0, (ancho - 1) / 2], [0, focal, (alto - 1) / 2], [0, 0, 1]])


# Ajusta la pose 3D del modelo a la cámara usando correspondencias entre puntos 3D y píxeles
def situar_en_camara(puntos, imagen, ancho, alto, fov):
    """Estima un marco fijo a partir de correspondencias 3D y 2D de la webcam."""
    if len(puntos) < 6:
        return None

    ids = list(puntos)
    objetos = np.asarray([puntos[i] for i in ids], dtype=np.float64)
    pixeles = np.asarray([(imagen[i].x * ancho, imagen[i].y * alto) for i in ids], dtype=np.float64)
    camara = matriz_camara(ancho, alto, fov)
    tolerancia = max(5., ancho * .015)
    try:
        ok, rotacion, traslado, validos = cv.solvePnPRansac(
            objetos, pixeles, camara, None, iterationsCount=60, reprojectionError=tolerancia,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or validos is None or len(validos) < max(5, np.ceil(len(ids) * .65)):
            return None
        matriz, _ = cv.Rodrigues(rotacion)
    except cv.error:
        return None

    en_camara = objetos @ matriz.T + traslado.reshape(1, 3)
    if not np.isfinite(en_camara).all() or np.any(en_camara[:, 2] <= .1):
        return None

    return {ids[j]: en_camara[j] for j in validos.ravel()}


# Convierte la salida de MediaPipe en coordenadas de píxeles (2D) y puntos 3D para evaluar movimientos
def adaptar_pose(resultado, ancho, alto, fov, usa_traslacion):
    """Devuelve píxeles para dibujar y 3D para el motor de movilidad."""
    if not resultado.pose_landmarks:
        return {}, {}

    imagen = resultado.pose_landmarks[0]
    pixeles = {
        i: (ancho - 1 - min(ancho - 1, round(imagen[i].x * ancho)),
            min(alto - 1, round(imagen[i].y * alto)))
        for i in ARTICULACIONES_MP if visible(imagen[i], comprobar_limites=True)
    }
    if not resultado.pose_world_landmarks:
        return pixeles, {}

    mundo = resultado.pose_world_landmarks[0]
    crudos = {
        i: np.array([mundo[i].x, mundo[i].y, mundo[i].z])
        for i in pixeles if visible(mundo[i])
    }
    # En los casos que hace falta, se estima la posición de la persona respecto a la cámara
    if usa_traslacion:
        crudos = situar_en_camara(crudos, imagen, ancho, alto, fov)
        if crudos is None:
            return pixeles, {}

    puntos = {ARTICULACIONES_MP[i]: v * (1., -1., -1.) for i, v in crudos.items()}
    # Calcula los puntos centrales que MediaPipe no devuelve directamente
    for centro, izq, der in (
        ("pecho", "hombro_izq", "hombro_der"), ("pelvis", "cadera_izq", "cadera_der"),
    ):
        if izq in puntos and der in puntos:
            puntos[centro] = (puntos[izq] + puntos[der]) / 2

    return pixeles, puntos


ARTICULACIONES_BRAZO = (11, 12, 13, 14, 15, 16, 23, 24)
ARTICULACIONES_PERFIL = (0, 7, 8, 29, 30, 31, 32)


# Selecciona solo las articulaciones que se necesitan para evaluar el ejercicio y que son visibles en la imagen
def observacion_espejo(pose, ancho, alto, codigo):
    """Devuelve las articulaciones visibles que usa el evaluador del espejo."""
    if not pose.pose_landmarks:
        return {}, {}
    # La selección de articulaciones depende del ejercicio, porque algunos se hacen de perfil y otros de frente
    if codigo in CICLOS_FLEXION or codigo == "m04":
        indices = ARTICULACIONES_PERFIL + (11, 12, 23, 24, 25, 26, 27, 28)
    elif codigo == "m06":
        indices = ARTICULACIONES_BRAZO + ARTICULACIONES_PERFIL
    else:
        indices = ARTICULACIONES_BRAZO
    pixeles = {}
    umbral = .25 if codigo == "m04" else .35
    for i in indices:
        p = pose.pose_landmarks[0][i]
        if p.visibility >= umbral and 0 <= p.x <= 1 and 0 <= p.y <= 1:
            pixeles[i] = (round((1 - p.x) * (ancho - 1)), round(p.y * (alto - 1)))

    mundo = {}
    if codigo in ("m02", "m01", "m07") and pose.pose_world_landmarks:
        indices_mundo = (23, 24, 25, 26, 27, 28) if codigo == "m02" else (11, 12, 13, 14, 15, 16)
        for i in indices_mundo:
            p = pose.pose_world_landmarks[0][i]
            if i in pixeles and np.isfinite([p.x, p.y, p.z]).all():
                mundo[i] = (p.x, p.y, p.z)
    return pixeles, mundo


# Calcula la orientación lateral del tronco combinando hombros y caderas
def eje_orientacion(pose):
    """Estima el eje lateral horizontal del tronco cuando es visible."""
    if not pose.pose_landmarks or not pose.pose_world_landmarks:
        return None

    imagen = pose.pose_landmarks[0]
    mundo = pose.pose_world_landmarks[0]
    ejes = []
    for izquierda, derecha in ((11, 12), (23, 24)):
        if not all(
            imagen[i].visibility >= .55 and 0 <= imagen[i].x <= 1 and 0 <= imagen[i].y <= 1
            for i in (izquierda, derecha)
        ):
            continue
        a, b = mundo[izquierda], mundo[derecha]
        eje = np.array([a.x - b.x, a.z - b.z])
        longitud = np.linalg.norm(eje)
        if np.isfinite(longitud) and longitud > 1e-6:
            ejes.append(eje / longitud)
    if not ejes:
        return None
    # Si hombros y caderas apuntan en direcciones distintas, la estimación no es fiable
    if len(ejes) == 2 and np.dot(ejes[0], ejes[1]) < .65:
        return None

    return np.mean(ejes, axis=0)


# Indica si la orientación del cuerpo no coincide con la que se pide para el ejercicio y da instrucciones de corrección
def correccion_orientacion(pose, codigo):
    """Indica una vista incompatible cuando el eje del cuerpo es fiable."""
    eje = eje_orientacion(pose)
    if eje is None:
        return None
    x, z = eje
    if codigo in EJERCICIOS_DE_PERFIL:
        if abs(x) >= .82:
            if codigo == "m06":
                return "Ponte de perfil y mira hacia la derecha de la imagen del espejo."
            return "Ponte de perfil. Gira el cuerpo para que la cámara te vea desde el lado."
        # En la imagen reflejada, un eje hacia +Z corresponde a mirar a la izquierda
        if codigo == "m06" and z >= .86:
            return "Gira al otro lado. Mira hacia la derecha de la imagen del espejo."
    elif x <= .48:
        return "Ponte de frente. Mira hacia la cámara y gira el pecho hacia ella."
    return None


# Comprueba si la persona está de perfil, y usa la cara como alternativa si los hombros no son visibles
def perfil_para_flexion(pose):
    eje = eje_orientacion(pose)
    if eje is not None:
        return abs(eje[1]) >= .70
    if not pose.pose_landmarks:
        return False

    # De perfil puede quedar oculto un hombro. En ese caso se usa la cara
    # de lado cuando la nariz y una oreja se distinguen con claridad
    imagen = pose.pose_landmarks[0]
    nariz = imagen[0]
    if nariz.visibility < .55 or not (0 <= nariz.x <= 1 and 0 <= nariz.y <= 1):
        return False
    orejas = [
        nariz.x - imagen[i].x for i in (7, 8)
        if imagen[i].visibility >= .55 and 0 <= imagen[i].x <= 1 and 0 <= imagen[i].y <= 1
    ]
    indicios = [delta for delta in orejas if abs(delta) >= .012]
    return bool(indicios) and (len(orejas) == 1 or all(d * indicios[0] > 0 for d in orejas))


# Devuelve los segmentos del esqueleto que se deben destacar en rojo para hacer la corrección
def zona_visible(zona, puntos):
    if zona == "tronco":
        return TRONCO
    if zona == "rodillas":
        return PIERNAS[27] + PIERNAS[28]
    if zona == "rodilla_elevada":
        lados = [i for i in PIERNAS if ARTICULACIONES_MP[i] in puntos]
        return PIERNAS[max(lados, key=lambda i: puntos[ARTICULACIONES_MP[i]][1])] if lados else ()
    # Para el codo elevado mira qué brazo está más levantado respecto al tronco
    if zona == "codo_elevado":
        lados = [i for i in BRAZOS if all(ARTICULACIONES_MP[j] in puntos for j in BRAZOS[i][0])]
        if not lados or not {"pelvis", "pecho"}.issubset(puntos):
            return ()
        torso = puntos["pelvis"] - puntos["pecho"]

        def elevacion(i):
            hombro, codo = (puntos[ARTICULACIONES_MP[j]] for j in BRAZOS[i][0])
            brazo = codo - hombro
            norma = np.linalg.norm(torso) * np.linalg.norm(brazo)
            return -np.dot(brazo, torso) / norma if norma > 1e-8 else -np.inf

        return BRAZOS[max(lados, key=elevacion)]
    return ()


# Dibuja las articulaciones y los segmentos sobre la imagen reflejada de la cámara
def dibujar_esqueleto(fotograma, pixeles, estado, zona, puntos):
    destacados = zona_visible(zona, puntos) if estado == "rojo" else ()
    color = COLOR_VIDEO.get(estado, COLOR_VIDEO["gris"])
    for a, b in ENLACES:
        if a in pixeles and b in pixeles:
            cv.line(fotograma, pixeles[a], pixeles[b], color, 3, cv.LINE_AA)
    for xy in pixeles.values():
        cv.circle(fotograma, xy, 4, color, -1, cv.LINE_AA)
    for a, b in destacados:
        if a in pixeles and b in pixeles:
            cv.line(fotograma, pixeles[a], pixeles[b], COLOR_VIDEO["rojo"], 6, cv.LINE_AA)
    return fotograma


# Clase que dibuja un texto con sombra sobre la cámara, sin fondo, para que se lea bien
class TextoSobreEspejo:
    """Texto sin fondo, con sombra para que se lea sobre la cámara."""
    def __init__(self, canvas, text="", fg=TEXTO, font=(FUENTE, 16, "bold")):
        self.canvas = canvas
        self.sombra = canvas.create_text(0, 0, text=text, fill="#202020", font=font, anchor="s", justify="center")
        self.item = canvas.create_text(0, 0, text=text, fill=fg, font=font, anchor="s", justify="center")

    def configure(self, **opciones):
        if "fg" in opciones:
            self.canvas.itemconfigure(self.item, fill=opciones.pop("fg"))
        if "wraplength" in opciones:
            opciones["width"] = opciones.pop("wraplength")
        if opciones:
            self.canvas.itemconfigure(self.item, **opciones)
            self.canvas.itemconfigure(self.sombra, **opciones)

    def colocar(self, x, y):
        self.canvas.coords(self.sombra, x + 2, y + 2)
        self.canvas.coords(self.item, x, y)


# Controla la interfaz, la cámara, ña detección de pose y la evaluación de los ejercicios
class Espejo:
    # Inicializa la ventana, la cámara y el modelo de movilidad
    def __init__(self, ventana, argumentos):
        self.ventana = ventana
        self.args = argumentos
        self.asistente = AsistenteMovilidad.desde_json(argumentos.modelo)
        self.directo = EvaluadorDirecto(self.asistente.modelos, permanencia=.35)
        self.opciones = []
        for codigo, nombre in sorted(EJERCICIOS.items()):
            modelo = self.asistente.modelos.get(codigo, {})
            if codigo in ACTIVOS_DTW and modelo.get("hibrido_2d", {}).get("habilitado"):
                self.opciones.append(f"{codigo.upper()} · {nombre}")
        if not self.opciones:
            raise ValueError("Ninguno de los ejercicios tiene calibración DTW válida. Revisa la tabla de validación del notebook y comprueba que has generado el nuevo modelo JSON.")

        # Recursos y variables que describen el estado actual de la aplicación
        self.camara = None
        self.landmarker = None
        self.programado = None
        self.estado = "apagada"
        self.ultimo_timestamp = -1
        self.fallos = 0
        self.ultima_respuesta = {}
        self.foto = None
        self.pantalla_completa = True
        self.camara_fallida = False
        self.mensaje_visible = None
        self.tamano_canvas = None

        self.ventana.title("Espejo de movilidad")
        self.ventana.configure(background=FONDO)
        self.ventana.geometry("1280x780")
        self.ventana.minsize(960, 600)
        self.ventana.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.ventana.bind("<space>", self.conmutar_repeticion)
        self.ventana.bind("<Escape>", self.salir_pantalla_completa)
        self.ventana.bind("<F11>", self.conmutar_pantalla_completa)
        self.crear_interfaz()
        self.sincronizar_botones()
        try:
            self.ventana.state("zoomed")
        except tk.TclError:
            pass
        self.ventana.attributes("-fullscreen", True)

    # Crea los elementos de la interfaz y los coloca en la ventana
    # (El lienzo del video, el panel lateral, los botones y los textos sobre la cámara)
    def crear_interfaz(self):
        self.video = tk.Canvas(self.ventana, bg=FONDO, highlightthickness=0)
        self.video.pack(fill="both", expand=True)
        self.video.bind("<Configure>", self.centrar_video)
        self.video_img = self.video.create_image(0, 0, anchor="center")
        self.panel = self.video.create_polygon(0, 0, 0, 0, 0, 0, smooth=True, splinesteps=20,
                                               fill=PANEL, outline=BORDE, width=2)
        self.sombra_reloj = self.video.create_text(0, 0, text="", fill=FONDO, justify="center")
        self.video_reloj = self.video.create_text(0, 0, text="", fill=ACENTO, justify="center")

        self.ejercicio = tk.StringVar(value="")
        self.selector = tk.Frame(self.ventana, bg=PANEL)
        self.botones_ejercicio = []
        for opcion in self.opciones:
            boton = tk.Button(
                self.selector, text=opcion, command=lambda valor=opcion: self.seleccionar_ejercicio(valor),
                bg=PANEL_ALT, fg=TEXTO, activebackground=ACENTO, activeforeground=FONDO,
                anchor="w", justify="left", padx=13, pady=5, borderwidth=0,
                highlightthickness=1, highlightbackground=PANEL_ALT, highlightcolor=ACENTO,
                relief="flat", cursor="hand2",
            )
            boton.pack(fill="x", pady=(0, 5))
            self.botones_ejercicio.append(boton)

        self.boton_repeticion = self.boton("Listo", self.conmutar_repeticion)
        self.boton_reintentar = self.boton("Reintentar cámara", self.abrir_camara)
        self.boton_salir = tk.Button(
            self.ventana, text="×", command=self.cerrar, font=(FUENTE, -26, "bold"),
            bg=PANEL_ALT, fg=TEXTO, activebackground="#793845", activeforeground="#ffffff",
            relief="flat", borderwidth=0, highlightthickness=1,
            highlightbackground=BORDE, highlightcolor=TEXTO, cursor="hand2",
        )

        self.titulo_ejercicio = TextoSobreEspejo(self.video)
        self.orientacion = TextoSobreEspejo(self.video, fg=ACENTO)
        self.instrucciones = TextoSobreEspejo(self.video, fg=SUAVE)
        self.aviso = TextoSobreEspejo(self.video, "Iniciando la cámara…")
        self.fase = tk.DoubleVar(value=0)
        self.fondo_progreso = self.video.create_rectangle(0, 0, 0, 0, fill=BORDE, outline="")
        self.barra_progreso = self.video.create_rectangle(0, 0, 0, 0, fill=ACENTO, outline="")
        self.fase.trace_add("write", lambda *_: self.actualizar_progreso())

    # Construye un botón con el estilo de la interfaz y lo devuelve
    def boton(self, texto, accion):
        return tk.Button(
            self.ventana, text=texto, command=accion, font=(FUENTE, -25, "bold"),
            bg=ACENTO, fg=FONDO, activebackground="#c0f7eb", activeforeground=FONDO,
            relief="flat", padx=27, pady=10, cursor="hand2", borderwidth=0,
            highlightthickness=2, highlightbackground=PANEL, highlightcolor=TEXTO,
        )

    # Ajusta las coordenadas de un polígono para dibujar un panel con esquinas redondas
    def situar_panel(self, item, x1, y1, x2, y2, radio=22):
        r = min(radio, (x2-x1)/2, (y2-y1)/2)
        self.video.coords(item, x1+r, y1, x2-r, y1, x2, y1, x2, y1+r,
                          x2, y2-r, x2, y2, x2-r, y2, x1+r, y2,
                          x1, y2, x1, y2-r, x1, y1+r, x1, y1)

    # Muestra u oculta el texto principal con sus sombra
    def mostrar_texto(self, etiqueta, visible):
        for item in (etiqueta.item, etiqueta.sombra):
            self.video.itemconfigure(item, state="normal" if visible else "hidden")

    def centrar_video(self, _evento):
        self.colocar_mensajes()

    @staticmethod
    def ancho_panel(ancho):
        return min(540, max(365, int(ancho * .34)))

    # Adapta tamaños de letra y botones al tamaño actual de la ventana
    def ajustar_tipografia(self, ancho, alto, ancho_panel, ancho_camara):
        tamano = (ancho, alto)
        if tamano == self.tamano_canvas:
            return
        self.tamano_canvas = tamano
        escala = min(ancho / 1200, alto / 700)
        def fuente(base, minimo, maximo, peso="bold"):
            return FUENTE, -int(max(minimo, min(maximo, base * escala))), peso

        self.titulo_ejercicio.configure(font=fuente(37, 27, 47))
        self.orientacion.configure(font=fuente(29, 23, 36))
        self.instrucciones.configure(font=fuente(26, 21, 33, "normal"))
        self.aviso.configure(font=fuente(33, 25, 45))
        fuente_central = fuente(72, 49, 102)
        for item in (self.sombra_reloj, self.video_reloj):
            self.video.itemconfigure(item, font=fuente_central, width=int(ancho_camara * .90))
        fuente_control = fuente(27, 22, 36)
        for boton in (self.boton_repeticion, self.boton_reintentar):
            boton.configure(font=fuente_control)
        for boton in self.botones_ejercicio:
            boton.configure(font=fuente(22, 19, 28), wraplength=ancho_panel - 70)

    # Recalcula la distribucuón de los elementos según el estado y dimensiones de la pantalla
    def colocar_mensajes(self):
        ancho, alto = self.video.winfo_width(), self.video.winfo_height()
        if ancho <= 1 or alto <= 1:
            return

        ancho_panel = self.ancho_panel(ancho)
        ancho_camara = ancho - ancho_panel - 22
        izquierda = ancho_camara + 9
        derecha = ancho - 12
        x = (izquierda + derecha) / 2
        centro_camara = ancho_camara / 2
        interior = ancho_panel - 44
        self.ajustar_tipografia(ancho, alto, ancho_panel, ancho_camara)
        self.situar_panel(self.panel, izquierda, 12, derecha, alto-12)
        self.boton_salir.place(x=derecha-14, y=22, anchor="ne", width=42, height=39)
        self.boton_salir.lift()
        self.video.coords(self.video_img, centro_camara, alto/2)
        self.video.coords(self.video_reloj, centro_camara, alto/2)
        self.video.coords(self.sombra_reloj, centro_camara+3, alto/2+4)

        lista = self.estado == "lista"
        en_curso = self.estado == "repeticion"
        seleccion = self.estado in ("seleccion", "correcto", "finalizado")
        for etiqueta in (self.titulo_ejercicio, self.orientacion, self.instrucciones):
            self.mostrar_texto(etiqueta, lista)
            if lista:
                etiqueta.configure(wraplength=interior)
        self.mostrar_texto(self.aviso, not lista)
        self.aviso.configure(wraplength=interior)

        if lista or en_curso:
            y_boton = alto - 34
            self.boton_repeticion.place(x=x, y=y_boton, anchor="s")
            limite = y_boton - self.boton_repeticion.winfo_reqheight() - 22
            if lista:
                grupo = ((self.instrucciones, 14), (self.orientacion, 16), (self.titulo_ejercicio, 0))
                # Centra el conjunto entre el borde superior y el botón
                # El alto real incluye las líneas envueltas para cada ejercicio
                alturas = []
                for etiqueta, margen in grupo:
                    caja = self.video.bbox(etiqueta.item, etiqueta.sombra)
                    alturas.append((caja[3] - caja[1] if caja else 0) + margen)
                limite = (limite + min(limite, sum(alturas) + 52.)) / 2
                for etiqueta, margen in grupo:
                    etiqueta.colocar(x, limite)
                    caja = self.video.bbox(etiqueta.item, etiqueta.sombra)
                    if caja:
                        limite = caja[1] - margen
            else:
                self.aviso.colocar(x, alto*.53)
                caja = self.video.bbox(self.aviso.item, self.aviso.sombra)
                if caja:
                    self.aviso.colocar(x, min(limite-25, alto*.50 + (caja[3]-caja[1])/2))
                self.video.coords(self.fondo_progreso, x-interior*.40, limite-7, x+interior*.40, limite)
        elif seleccion:
            self.aviso.colocar(x, alto*.19)
            caja = self.video.bbox(self.aviso.item, self.aviso.sombra)
            fin_titulo = alto*.19
            if caja:
                # Deja el título completo por debajo del botón de salir
                # antes de colocar la lista de ejercicios bajo el mensaje
                if caja[1] < 72:
                    self.aviso.colocar(x, fin_titulo + 72 - caja[1])
                    caja = self.video.bbox(self.aviso.item, self.aviso.sombra)
                fin_titulo = caja[3]
            self.selector.place(x=x, y=fin_titulo+18, anchor="n", width=interior)
        elif self.camara_fallida:
            self.aviso.colocar(x, alto*.46)
            self.boton_reintentar.place(x=x, y=alto*.55, anchor="n")
        else:
            self.aviso.colocar(x, alto*.49)

        for item in (self.fondo_progreso, self.barra_progreso):
            self.video.itemconfigure(item, state="normal" if en_curso else "hidden")
        self.actualizar_progreso()

    # Actualiza la longitud de la barra según el porcentaje del ejercicio que se haya completado
    def actualizar_progreso(self):
        x1,y1,x2,y2 = self.video.coords(self.fondo_progreso)
        fraccion = max(0., min(1., self.fase.get() / 100.))
        self.video.coords(self.barra_progreso, x1, y1, x1 + (x2-x1)*fraccion, y2)

    # Actualiza el mensaje, su color y la señal central evitando que se repita el mismo texto en la misma situación
    def mostrar_estado(self, estado, mensaje, senal_central=""):
        central = senal_central if self.estado == "repeticion" else ""
        visible = self.estado, estado, mensaje, central
        if visible == self.mensaje_visible:
            return
        self.mensaje_visible = visible
        for item in (self.sombra_reloj, self.video_reloj):
            self.video.itemconfigure(item, text=central)
        self.aviso.configure(text=mensaje, fg=COLORES[estado] if estado != "gris" else TEXTO)
        self.colocar_mensajes()

    # Hace visibles solo los controles permitidos en el estado actual
    def sincronizar_botones(self):
        if self.estado not in ("seleccion", "correcto", "finalizado"):
            self.selector.place_forget()
        if self.estado not in ("lista", "repeticion"):
            self.boton_repeticion.place_forget()
        if self.estado != "apagada" or not self.camara_fallida:
            self.boton_reintentar.place_forget()
        self.boton_repeticion.configure(text="Finalizar ejercicio" if self.estado == "repeticion" else "Listo")
        self.colocar_mensajes()

    # Devuelve el código del ejercicio seleccionado.
    def codigo(self):
        return self.ejercicio.get().split(" · ", 1)[0].lower()

    # Indica si esta interzad tiene que ajustar la posición 3D respecto a la cámara
    def usa_traslacion(self):
        return False

    # Guarda la selección y actualiza las intrucciones del ejercicio
    def seleccionar_ejercicio(self, opcion):
        self.ejercicio.set(opcion)
        self.cambiar_ejercicio(None)

    # Reinicia el progreso y prepara la pantalla de instrucciones para el nuevo ejercicio
    def cambiar_ejercicio(self, _evento):
        self.fase.set(0)
        self.ultima_respuesta = {}
        self.titulo_ejercicio.configure(text=EJERCICIOS[self.codigo()])
        orientacion, instrucciones = INSTRUCCIONES[self.codigo()].split("\n", 1)
        self.orientacion.configure(text=orientacion)
        self.instrucciones.configure(text=instrucciones)
        if self.camara is not None:
            self.estado = "lista"
        self.mostrar_estado("gris", "Lee las instrucciones y pulsa Listo.")
        self.sincronizar_botones()

    # Carga MediaPipe, inicia la cámara y programa el procesamiento periódico de imágenes
    def abrir_camara(self):
        if self.camara is not None:
            return
        # El archivo .task contiene el modelo de MediaPipe necesario para detectar el cuerpo
        if not self.args.pose.is_file():
            self.detener_camara()
            self.mostrar_estado("rojo", "No se encuentra el modelo de pose.")
            messagebox.showerror("Falta MediaPipe", f"No encuentro el modelo de pose:\n{self.args.pose}")
            return

        self.camara_fallida = False
        self.sincronizar_botones()
        self.mostrar_estado("gris", "Iniciando la cámara…")
        try:
            import mediapipe as mp
            # Se configura el detector en modo vídeo para procesar fotogramas con marcas de tiempo
            opciones = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.args.pose)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
            )
            self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(opciones)
            self.mp = mp
            self.camara = cv.VideoCapture(self.args.camara)
            if not self.camara.isOpened():
                raise RuntimeError(f"No se pudo abrir la cámara {self.args.camara}.")
            self.camara.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            self.camara.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, cv.error) as error:
            self.detener_camara()
            self.mostrar_estado("rojo", "No se pudo iniciar la cámara.")
            messagebox.showerror("Cámara o detector de pose", str(error))
            return

        self.estado = "seleccion"
        self.ventana.focus_set()
        self.ultimo_timestamp = -1
        self.fallos = 0
        self.mostrar_estado("gris", "Espejo de movilidad")
        self.sincronizar_botones()
        self.programado = self.ventana.after(10, self.actualizar_video)

    # La barra espaciadora o el botón permiten empezar o acabar la repetición
    def conmutar_repeticion(self, evento=None):
        if evento is not None and evento.widget.winfo_class() in ("TCombobox", "Button"):
            return None
        if self.estado == "repeticion":
            self.terminar_repeticion()
        elif self.estado == "lista":
            self.iniciar_repeticion(time.monotonic())
        return "break"

    # Reinicia la evaluación del ejercicio y pasa al estado de ejecución del ejercicio
    def iniciar_repeticion(self, _ahora):
        self.directo.iniciar(self.codigo())
        self.vista_incorrecta_desde = None
        self.vista_incorrecta_confirmada = False
        self.estado = "repeticion"
        self.ultima_respuesta = {}
        self.fase.set(0)
        mensaje = {
            "m05": "Quédate de pie y de perfil hasta que aparezca «BAJA».",
            "m02": "Quédate de pie y de frente hasta que aparezca «PASO LATERAL».",
            "m03": "Acércate a la silla y quédate de pie, de perfil.",
        }.get(self.codigo(), "Empieza el ejercicio.")
        self.mostrar_estado("gris", mensaje)
        self.sincronizar_botones()

    # Cierra la evaluación y muestra si el ejercicio se ha completado correctamente o no
    def terminar_repeticion(self, correcto=False):
        self.directo.terminar()
        self.estado = "correcto" if correcto else "finalizado"
        color = "verde" if correcto else "gris"
        mensaje = "¡Correcto!" if correcto else "Ejercicio finalizado"
        self.mostrar_estado(color, mensaje)
        self.fase.set(100 if correcto else 0)
        self.ultima_respuesta = {"estado": color}
        self.sincronizar_botones()

    # Evita que se reaccione si hay cambios de orientación momentáneos y confierma si el error continúa
    def evaluar_vista(self, correccion, ahora, fiable=True):
        if not correccion:
            self.vista_incorrecta_desde = None
            self.vista_incorrecta_confirmada = False
            return None

        if self.vista_incorrecta_desde is None:
            self.vista_incorrecta_desde = ahora
        confirmada = ahora - self.vista_incorrecta_desde >= .25
        if confirmada and not self.vista_incorrecta_confirmada:
            # La trayectoria posterior debe empezar con el nuevo encuadre
            self.directo.iniciar(self.codigo())
            self.vista_incorrecta_confirmada = True
        rojo = confirmada and fiable and self.codigo() not in CICLOS_FLEXION
        return {
            "estado": "rojo" if rojo else "gris",
            "mensaje": correccion if fiable else "Mantén visibles las articulaciones del ejercicio.",
            "fase": 0.,
            "zona": "tronco" if rojo else None,
            "completado": False,
        }

    # El bucle principal:
    # captura un fotograma, detecta la pose, evalúa y refresca la interfaz
    def actualizar_video(self):
        self.programado = None
        if self.camara is None:
            return
        ok, fotograma = self.camara.read()
        ahora = time.monotonic()
        # Si no llega un fotograma, se informa al evaluador de que no hay observaciones disponibles
        if not ok:
            self.video.itemconfigure(self.video_img, image="")
            self.fallos += 1
            if self.estado == "repeticion":
                self.vista_incorrecta_desde = None
                if self.codigo() in CICLOS_FLEXION:
                    self.directo.actualizar_ciclo_flexion({}, ahora)
                elif self.codigo() == "m01":
                    self.directo.actualizar_brazo_2d({}, ahora)
                elif self.codigo() == "m04":
                    self.directo.actualizar_pierna_2d({}, ahora)
                elif self.codigo() == "m06":
                    self.directo.actualizar_extension_2d({}, ahora)
                elif self.codigo() == "m07":
                    self.directo.actualizar_escapular({}, {}, ahora)
                else:
                    self.directo.actualizar_3d({}, ahora, pose_fiable=False)
                self.ultima_respuesta = {"estado": "gris"}
                self.mostrar_estado("gris", "Se ha perdido la imagen de la cámara.")
            if self.fallos >= 20:
                self.detener_camara()
                self.mostrar_estado("gris", "La cámara dejó de enviar imágenes. Vuelve a abrirla.")
                return
            self.programado = self.ventana.after(25, self.actualizar_video)
            return

        self.fallos = 0
        alto, ancho = fotograma.shape[:2]
        # OpenCV usa BGR, pero MediaPipe espera imágenes en RGB
        rgb = cv.cvtColor(fotograma, cv.COLOR_BGR2RGB)
        # MediaPipe necesita marcas de tiempo crecientes para el modeo video
        tiempo_ms = max(round(ahora * 1000), self.ultimo_timestamp + 1)
        self.ultimo_timestamp = tiempo_ms
        imagen = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        try:
            pose = self.landmarker.detect_for_video(imagen, tiempo_ms)
            pixeles, puntos = adaptar_pose(pose, ancho, alto, self.args.fov, self.usa_traslacion())
        except (RuntimeError, ValueError, cv.error) as error:
            self.detener_camara()
            self.mostrar_estado("gris", "Se ha interrumpido la detección de pose.")
            messagebox.showerror("Detección de pose", str(error))
            return

        # Durante una repetición se comprueba la orientación y se ejecuta el evaluador
        if self.estado == "repeticion":
            codigo = self.codigo()
            correccion = correccion_orientacion(pose, codigo)
            visibles, mundo = observacion_espejo(pose, ancho, alto, codigo)
            pixeles.update(visibles)
            preparando_flexion = codigo in CICLOS_FLEXION and not any(
                ciclo.reposo is not None for ciclo in self.directo.ciclos_flexion.values()
            )
            if preparando_flexion and codigo in EJERCICIOS_DE_PERFIL and not perfil_para_flexion(pose):
                self.directo.actualizar_ciclo_flexion({}, ahora)
                respuesta = {
                    "estado": "gris", "fase": 0., "completado": False,
                    "mensaje": ("Acércate a la silla y quédate de pie, de perfil."
                                if codigo == "m03" else "Ponte de perfil y quédate de pie."),
                }
            else:
                fiable = not correccion or pose_evaluable(codigo, visibles, mundo, self.directo.hibrido)
                respuesta = self.evaluar_vista(correccion, ahora, fiable)
            # Los ejercicios calibrados con DTW usan el evaluador híbrido, y el resto usa la evaluación 3D
            if codigo in ACTIVOS_DTW:
                if respuesta is None:
                    respuesta = actualizar_espejo(self.directo, codigo, visibles, mundo, ahora)
            elif respuesta is None:
                apto = {"pelvis", "pecho"}.issubset(puntos)
                respuesta = self.directo.actualizar_3d(puntos, ahora, pose_fiable=apto)
            self.ultima_respuesta = respuesta
            self.mostrar_estado(respuesta["estado"], respuesta["mensaje"], respuesta.get("senal_central", ""))
            self.fase.set(100 * respuesta["fase"])
            if respuesta["completado"]:
                self.terminar_repeticion(correcto=True)
        elif self.estado == "lista":
            self.mostrar_estado("gris", "Lee las instrucciones y pulsa Listo.")

        # Se refleja la imagen para que el usuario se vea como en un espejo, y se dibuja el esqueleto sobre ella
        espejo = cv.flip(fotograma, 1)
        color_esqueleto = self.ultima_respuesta.get("estado", "gris")
        if self.estado == "correcto":
            codigo = self.codigo()
            visibles, mundo = observacion_espejo(pose, ancho, alto, codigo)
            if not pose_evaluable(codigo, visibles, mundo, self.directo.hibrido, lado=self.directo.lado_aceptado):
                color_esqueleto = "gris"
        dibujar_esqueleto(espejo, pixeles, color_esqueleto, self.ultima_respuesta.get("zona"), puntos)
        self.mostrar_fotograma(espejo)
        self.programado = self.ventana.after(10, self.actualizar_video)

    # Convierte el fotograma de OpenCV a una imagen compatible con Tkinter y la ajusta al espacio
    def mostrar_fotograma(self, fotograma):
        ancho_total = self.video.winfo_width()
        ancho = max(1, ancho_total - self.ancho_panel(ancho_total) - 22)
        alto = max(1, self.video.winfo_height())
        imagen = Image.fromarray(cv.cvtColor(fotograma, cv.COLOR_BGR2RGB))
        # Encaja el fotograma entero en la zona de cámara, con su proporción
        imagen = ImageOps.contain(imagen, (ancho, alto), method=Image.Resampling.BILINEAR)
        self.foto = ImageTk.PhotoImage(imagen)
        self.video.itemconfigure(self.video_img, image=self.foto)

    # Alterna entre pantalla completa y ventana normal (F11)
    def conmutar_pantalla_completa(self, _evento=None):
        self.pantalla_completa = not self.pantalla_completa
        self.ventana.attributes("-fullscreen", self.pantalla_completa)
        return "break"

    # Sale de pantalla completa al pulsar Escape
    def salir_pantalla_completa(self, _evento=None):
        if self.pantalla_completa:
            self.pantalla_completa = False
            self.ventana.attributes("-fullscreen", False)
            return "break"
        return None

    # Cancela tareas pendientes y libera los recursos de la cámara y de MediaPipe
    def detener_camara(self):
        if self.programado is not None:
            self.ventana.after_cancel(self.programado)
            self.programado = None
        if self.estado == "repeticion":
            self.directo.terminar()
        if self.camara is not None:
            self.camara.release()
            self.camara = None
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
        self.estado = "apagada"
        self.camara_fallida = True
        self.fase.set(0)
        self.ultima_respuesta = {}
        self.video.itemconfigure(self.video_img, image="")
        self.video.itemconfigure(self.video_reloj, text="")
        self.video.itemconfigure(self.sombra_reloj, text="")
        self.foto = None
        self.sincronizar_botones()

    # Libera los recursos antes de cerrar la ventana principal
    def cerrar(self):
        self.detener_camara()
        self.ventana.destroy()


# Punto de entrada del programa: procesa argumentos, valida rutas y arranca el bucle de Tkinter
def main():
    # Parámetros opcionales para elegir cámara, modelos y campo de visión
    parser = argparse.ArgumentParser(description="Interfaz local del asistente de movilidad.")
    parser.add_argument("--camara", type=int, default=0, help="Índice de cámara. Normalmente 0 o 1.")
    parser.add_argument("--modelo", type=Path, default=MODELO_PROYECTO, help="JSON generado por el notebook de ajuste.")
    parser.add_argument("--pose", type=Path, default=MODELO_POSE, help="Archivo .task de MediaPipe Pose Landmarker.")
    parser.add_argument("--fov", type=float, default=60, help="Campo horizontal de la webcam en grados.")
    args = parser.parse_args()
    if not 20 <= args.fov <= 140:
        parser.error("--fov debe estar entre 20 y 140 grados.")
    if not args.modelo.is_file():
        parser.error(f"No existe {args.modelo}. Ejecuta primero el notebook de ajuste.")

    raiz = tk.Tk()
    try:
        espejo = Espejo(raiz, args)
    except (OSError, ValueError, KeyError) as error:
        raiz.destroy()
        parser.exit(1, f"No se ha podido cargar el modelo del proyecto: {error}\n")
    raiz.after_idle(espejo.abrir_camara)
    raiz.mainloop()


if __name__ == "__main__":
    main()

"""Interfaz local del espejo. Ejecuta python interfaz_espejo.py --help."""

import argparse
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from asistente_movilidad import AsistenteMovilidad, EvaluadorDirecto

RAIZ = Path(__file__).resolve().parent
MODELO_PROYECTO = RAIZ / "datos_procesados" / "modelo_movilidad" / "modelo_movilidad.json"
MODELO_POSE = RAIZ / "pose_landmarker_lite.task"

EJERCICIOS = {
    "m01": "Sentadilla profunda",
    "m02": "Paso sobre un obstáculo",
    "m03": "Zancada en línea",
    "m04": "Zancada lateral",
    "m05": "Sentarse y levantarse",
    "m06": "Elevación de pierna recta de pie",
    "m07": "Elevación lateral del brazo",
    "m08": "Extensión de hombro de pie",
    "m09": "Rotación interna y externa del hombro",
    "m10": "Elevación del brazo en el plano escapular",
}

INSTRUCCIONES = {
    "m01": "De pie, flexiona las rodillas y baja como en una sentadilla. Mantén el tronco estable y la postura final un instante.",
    "m02": "De pie, eleva un pie como si pasaras por encima de un obstáculo. Mantén el equilibrio y la postura un instante.",
    "m03": "Coloca un pie delante del otro y flexiona las rodillas. Mantén el tronco erguido y la zancada un instante.",
    "m04": "Da un paso lateral y flexiona la rodilla de apoyo. Mantén la postura un instante.",
    "m05": "Empieza de pie delante de una silla estable. Siéntate lentamente, mantén la postura un instante y vuelve a levantarte.",
    "m06": "De pie, eleva una pierna hacia delante manteniendo la rodilla extendida. Mantén la postura un instante.",
    "m07": "De frente a la cámara, eleva un brazo hacia el lado, con el codo extendido y sin inclinar el tronco. Mantén el brazo elevado un instante.",
    "m08": "De pie, lleva un brazo hacia atrás con el codo extendido, sin inclinar el tronco. Mantén la postura un instante.",
    "m09": "Flexiona el codo y gira el antebrazo sin inclinar el tronco. Mantén la posición final un instante.",
    "m10": "De pie, eleva un brazo en diagonal hacia delante, con el codo extendido. Mantén la postura un instante.",
}


ARTICULACIONES_MP = {
    11: "hombro_izq", 12: "hombro_der", 13: "codo_izq", 14: "codo_der",
    15: "mano_izq", 16: "mano_der", 23: "cadera_izq", 24: "cadera_der",
    25: "rodilla_izq", 26: "rodilla_der", 27: "tobillo_izq", 28: "tobillo_der",
}
TRONCO = ((11, 12), (11, 23), (12, 24), (23, 24))
BRAZOS = {11: ((11, 13), (13, 15)), 12: ((12, 14), (14, 16))}
PIERNAS = {27: ((23, 25), (25, 27)), 28: ((24, 26), (26, 28))}
ENLACES = TRONCO + BRAZOS[11] + BRAZOS[12] + PIERNAS[27] + PIERNAS[28]

COLORES = {"gris": "#b2bfd2", "verde": "#72e0ab", "rojo": "#ff8294"}
COLOR_VIDEO = {estado: tuple(bytes.fromhex(color[1:])[::-1]) for estado, color in COLORES.items()}
FONDO = "#111625"
PANEL = "#1b2234"
TEXTO = "#f3f5fa"
SUAVE = "#bec8db"
ACENTO = "#cbb5f7"
UMBRAL_VISIBILIDAD = .55
FUENTE = "Segoe UI"


def visible(punto, comprobar_limites=False):
    confianza = getattr(punto, "visibility", None)
    if confianza is None or confianza < UMBRAL_VISIBILIDAD:
        return False
    if not np.isfinite((punto.x, punto.y, punto.z)).all():
        return False
    return not comprobar_limites or (0 <= punto.x <= 1 and 0 <= punto.y <= 1)


def matriz_camara(ancho, alto, fov):
    focal = ancho / (2 * np.tan(np.deg2rad(fov / 2)))
    return np.array([[focal, 0, (ancho - 1) / 2], [0, focal, (alto - 1) / 2], [0, 0, 1]])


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

    # Solo se usan articulaciones que encajan con la proyección en la imagen.
    return {ids[j]: en_camara[j] for j in validos.ravel()}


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
    if usa_traslacion:
        crudos = situar_en_camara(crudos, imagen, ancho, alto, fov)
        if crudos is None:
            return pixeles, {}

    # La pantalla se refleja al dibujar, pero el motor conserva los lados anatómicos.
    puntos = {ARTICULACIONES_MP[i]: v * (1., -1., -1.) for i, v in crudos.items()}
    for centro, izq, der in (
        ("pecho", "hombro_izq", "hombro_der"), ("pelvis", "cadera_izq", "cadera_der"),
    ):
        if izq in puntos and der in puntos:
            puntos[centro] = (puntos[izq] + puntos[der]) / 2

    return pixeles, puntos


def zona_visible(zona, puntos):
    if zona == "tronco":
        return TRONCO
    if zona == "rodillas":
        return PIERNAS[27] + PIERNAS[28]
    if zona == "rodilla_elevada":
        lados = [i for i in PIERNAS if ARTICULACIONES_MP[i] in puntos]
        return PIERNAS[max(lados, key=lambda i: puntos[ARTICULACIONES_MP[i]][1])] if lados else ()
    if zona == "codo_elevado":
        lados = [
            i for i in BRAZOS if all(ARTICULACIONES_MP[j] in puntos for j in BRAZOS[i][0])
        ]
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


def dibujar_esqueleto(fotograma, pixeles, estado, zona, puntos):
    destacados = zona_visible(zona, puntos) if estado == "rojo" else ()
    color = COLOR_VIDEO[estado]
    for a, b in ENLACES:
        if a in pixeles and b in pixeles:
            cv.line(fotograma, pixeles[a], pixeles[b], color, 3, cv.LINE_AA)
    for xy in pixeles.values():
        cv.circle(fotograma, xy, 4, color, -1, cv.LINE_AA)
    for a, b in destacados:
        if a in pixeles and b in pixeles:
            cv.line(fotograma, pixeles[a], pixeles[b], COLOR_VIDEO["rojo"], 6, cv.LINE_AA)
    return fotograma


class Espejo:
    def __init__(self, ventana, argumentos):
        self.ventana = ventana
        self.args = argumentos
        self.asistente = AsistenteMovilidad.desde_json(argumentos.modelo)
        self.directo = EvaluadorDirecto(self.asistente.modelos)
        self.opciones = [f"{i.upper()} · {nombre}" for i, nombre in EJERCICIOS.items() if i in self.asistente.modelos]
        if not self.opciones:
            raise ValueError("El modelo de movilidad no contiene ejercicios compatibles.")

        self.camara = None
        self.landmarker = None
        self.programado = None
        self.estado = "apagada"
        self.instante_inicio = None
        self.limite = None
        self.ultimo_timestamp = -1
        self.fallos = 0
        self.ultima_respuesta = {}
        self.foto = None

        self.ventana.title("Espejo de movilidad")
        self.ventana.configure(background=FONDO)
        self.ventana.geometry("1120x700")
        self.ventana.minsize(890, 590)
        self.ventana.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.ventana.bind("<space>", self.conmutar_repeticion)
        self.crear_interfaz()
        self.sincronizar_botones()

    def crear_interfaz(self):
        estilo = ttk.Style(self.ventana)
        estilo.theme_use("clam")
        estilo.configure("Espejo.TCombobox", fieldbackground=FONDO, foreground=TEXTO,
                         background=FONDO, darkcolor=FONDO, lightcolor=FONDO, padding=8)
        estilo.map("Espejo.TCombobox", fieldbackground=[("readonly", FONDO)], foreground=[("readonly", TEXTO)])

        contenedor = tk.Frame(self.ventana, bg=FONDO, padx=24, pady=20)
        contenedor.pack(fill="both", expand=True)
        self.texto(contenedor, "Espejo de movilidad", 25, TEXTO, FONDO, negrita=True).pack(anchor="w", pady=(0, 16))
        cuerpo = tk.Frame(contenedor, bg=FONDO)
        cuerpo.pack(fill="both", expand=True)
        cuerpo.grid_columnconfigure(0, weight=1)
        cuerpo.grid_rowconfigure(0, weight=1)

        self.video = tk.Canvas(cuerpo, bg="#0a0e17", highlightthickness=0, width=480, height=400)
        self.video.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.video.bind("<Configure>", self.centrar_video)
        self.video_img = self.video.create_image(0, 0, anchor="center")
        self.video_texto = self.video.create_text(0, 0, text="Cámara apagada", fill=SUAVE, font=(FUENTE, 17))
        self.video_reloj = self.video.create_text(0, 0, text="", fill="#ffffff", font=(FUENTE, 48, "bold"))

        lateral = tk.Frame(cuerpo, bg=PANEL, padx=17, pady=16, width=338)
        lateral.grid(row=0, column=1, sticky="ns")
        tk.Label(lateral, text="Ejercicio", font=(FUENTE, 12, "bold"), fg=TEXTO, bg=PANEL).pack(anchor="w")
        self.ejercicio = ttk.Combobox(lateral, width=37, values=self.opciones, state="readonly",
                                     style="Espejo.TCombobox", font=(FUENTE, 10))
        self.ejercicio.set(next((o for o in self.opciones if o.startswith("M07")), self.opciones[0]))
        self.ejercicio.pack(fill="x", pady=(7, 13))
        self.ejercicio.bind("<<ComboboxSelected>>", self.cambiar_ejercicio)

        self.boton_camara = self.boton(lateral, "Abrir cámara", self.conmutar_camara)
        self.boton_camara.pack(fill="x", pady=(0, 5))
        self.boton_repeticion = self.boton(lateral, "Listo", self.conmutar_repeticion, principal=True)
        self.boton_repeticion.pack(fill="x")

        self.instrucciones = self.texto(lateral, INSTRUCCIONES[self.codigo()], 12, TEXTO, PANEL, ancho=292)
        self.instrucciones.pack(fill="x", pady=(12, 6))
        self.texto(lateral, "Lee las instrucciones y pulsa Listo.", 10, SUAVE, PANEL, ancho=292).pack(anchor="w")

        ttk.Separator(lateral).pack(fill="x", pady=15)
        self.indicador = self.texto(lateral, "En espera", 13, COLORES["gris"], PANEL, negrita=True)
        self.indicador.pack(anchor="w")
        self.aviso = self.texto(lateral, "Abre la cámara para empezar.", 13, TEXTO, PANEL, ancho=292)
        self.aviso.pack(fill="x", pady=(6, 8))
        self.fase = tk.DoubleVar(value=0)
        ttk.Progressbar(lateral, variable=self.fase, maximum=100, length=290).pack(fill="x")
        ttk.Separator(lateral).pack(fill="x", pady=15)
        self.texto(lateral, "Resultado del ejercicio", 12, TEXTO, PANEL, negrita=True).pack(anchor="w")
        self.resultado = self.texto(lateral, "—", 13, SUAVE, PANEL, ancho=292)
        self.resultado.pack(fill="x", pady=(6, 0))

    @staticmethod
    def texto(padre, texto, tamano, color, fondo, ancho=0, negrita=False):
        return tk.Label(padre, text=texto, font=(FUENTE, tamano, "bold" if negrita else "normal"),
                        fg=color, bg=fondo, justify="left", anchor="w", wraplength=ancho)

    @staticmethod
    def boton(padre, texto, accion, principal=False):
        return tk.Button(padre, text=texto, command=accion, font=(FUENTE, 11, "bold"),
                         bg=ACENTO if principal else "#303b55", fg=FONDO if principal else TEXTO,
                         activebackground="#e2d5fe" if principal else "#43516e",
                         activeforeground=FONDO if principal else TEXTO, relief="flat", pady=7, cursor="hand2")

    def centrar_video(self, evento):
        for elemento in (self.video_img, self.video_texto, self.video_reloj):
            self.video.coords(elemento, evento.width / 2, evento.height / 2)

    def mostrar_estado(self, estado, mensaje):
        gris = "Ejercicio en curso" if self.estado == "repeticion" else "En espera"
        etiqueta = {"gris": gris, "rojo": "Ajustar postura", "verde": "¡Correcto!"}[estado]
        self.indicador.configure(text=etiqueta, fg=COLORES[estado])
        self.aviso.configure(text=mensaje, fg=COLORES[estado])

    def sincronizar_botones(self):
        ocupado = self.estado in ("cuenta", "repeticion")
        textos = {"repeticion": "Finalizar ejercicio"}
        self.ejercicio.configure(state="disabled" if ocupado else "readonly")
        self.boton_camara.configure(text="Cerrar cámara" if self.camara is not None else "Abrir cámara")
        self.boton_repeticion.configure(
            text=textos.get(self.estado, "Listo"),
            state="disabled" if self.estado == "apagada" else "normal",
        )

    def codigo(self):
        return self.ejercicio.get().split(" · ", 1)[0].lower()

    def usa_traslacion(self):
        return self.codigo() in ("m01", "m03", "m04", "m05")

    def cambiar_ejercicio(self, _evento):
        self.fase.set(0)
        self.ultima_respuesta = {}
        self.instrucciones.configure(text=INSTRUCCIONES[self.codigo()])
        self.resultado.configure(text="—", fg=SUAVE)
        if self.camara is not None:
            self.estado = "lista"
        self.mostrar_estado("gris", "Lee las instrucciones y pulsa Listo.")
        self.sincronizar_botones()

    def conmutar_camara(self):
        if self.camara is not None:
            self.detener_camara()
            self.mostrar_estado("gris", "Cámara cerrada.")
        else:
            self.abrir_camara()

    def abrir_camara(self):
        if self.camara is not None:
            return

        if not self.args.pose.is_file():
            messagebox.showerror("Falta MediaPipe", f"No encuentro el modelo de pose:\n{self.args.pose}")
            return

        try:
            import mediapipe as mp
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
            messagebox.showerror("Cámara o detector de pose", str(error))
            return

        self.estado = "lista"
        self.ventana.focus_set()
        self.ultimo_timestamp = -1
        self.fallos = 0
        self.video.itemconfigure(self.video_texto, text="")
        self.mostrar_estado("gris", "Colócate delante de la cámara.")
        self.sincronizar_botones()
        self.programado = self.ventana.after(10, self.actualizar_video)

    def conmutar_repeticion(self, evento=None):
        if evento is not None and evento.widget.winfo_class() in ("TCombobox", "Button"):
            return None
        if self.estado == "repeticion":
            self.terminar_repeticion()
        elif self.estado in ("lista", "correcto", "finalizado"):
            self.iniciar_repeticion(time.monotonic())
        return "break"

    def iniciar_repeticion(self, ahora):
        self.directo.iniciar(self.codigo())
        self.estado = "repeticion"
        self.ultima_respuesta = {}
        self.resultado.configure(text="—", fg=SUAVE)
        self.fase.set(0)
        self.mostrar_estado("gris", "Empieza el ejercicio.")
        self.sincronizar_botones()

    def terminar_repeticion(self, correcto=False):
        self.directo.terminar()
        self.estado = "correcto" if correcto else "finalizado"
        color = "verde" if correcto else "gris"
        mensaje = "Ejercicio realizado correctamente" if correcto else "Ejercicio finalizado sin completar"
        self.resultado.configure(text=mensaje, fg=COLORES[color], font=(FUENTE, 15, "bold"))
        self.mostrar_estado(color, mensaje)
        self.fase.set(100 if correcto else 0)
        self.ultima_respuesta = {"estado": color}
        self.sincronizar_botones()

    def actualizar_video(self):
        self.programado = None
        if self.camara is None:
            return
        ok, fotograma = self.camara.read()
        ahora = time.monotonic()
        if not ok:
            self.fallos += 1
            if self.estado == "repeticion":
                self.directo.actualizar_brazo_2d({}, ahora) if self.codigo() == "m07" else self.directo.actualizar_3d({}, ahora, pose_fiable=False)
                self.ultima_respuesta = {"estado": "rojo"}
                self.mostrar_estado("rojo", "Se ha perdido la imagen de la cámara.")
            if self.fallos >= 20:
                self.detener_camara()
                self.mostrar_estado("gris", "La cámara dejó de enviar imágenes. Vuelve a abrirla.")
                return
            self.programado = self.ventana.after(25, self.actualizar_video)
            return

        self.fallos = 0
        alto, ancho = fotograma.shape[:2]
        rgb = cv.cvtColor(fotograma, cv.COLOR_BGR2RGB)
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

        apto = {"pelvis", "pecho"}.issubset(puntos)
        cuenta = ""
        if self.estado == "repeticion":
            if self.codigo() == "m07":
                # Usamos las coordenadas 2D aunque no se detecten las caderas o el mundo 3D.
                visibles = {}
                if pose.pose_landmarks:
                    for i in (11, 12, 13, 14, 15, 16, 23, 24):
                        p = pose.pose_landmarks[0][i]
                        if p.visibility >= .35 and np.isfinite([p.x, p.y]).all() and 0 <= p.x <= 1 and 0 <= p.y <= 1:
                            visibles[i] = (round((1-p.x)*(ancho-1)), round(p.y*(alto-1)))
                pixeles.update(visibles)
                respuesta = self.directo.actualizar_brazo_2d(visibles, ahora)
            else:
                respuesta = self.directo.actualizar_3d(puntos, ahora, pose_fiable=apto)
            self.ultima_respuesta = respuesta
            self.mostrar_estado(respuesta["estado"], respuesta["mensaje"])
            self.fase.set(100 * respuesta["fase"])
            if respuesta["completado"]:
                self.terminar_repeticion(correcto=True)
        elif self.estado == "lista":
            self.mostrar_estado("gris", "Lee las instrucciones y pulsa Listo.")

        espejo = cv.flip(fotograma, 1)
        dibujar_esqueleto(espejo, pixeles, self.ultima_respuesta.get("estado", "gris"),
                         self.ultima_respuesta.get("zona"), puntos)
        self.mostrar_fotograma(espejo)
        self.video.itemconfigure(self.video_reloj, text=cuenta)
        self.programado = self.ventana.after(10, self.actualizar_video)

    def mostrar_fotograma(self, fotograma):
        ancho = max(1, self.video.winfo_width())
        alto = max(1, self.video.winfo_height())
        imagen = Image.fromarray(cv.cvtColor(fotograma, cv.COLOR_BGR2RGB))
        imagen.thumbnail((ancho, alto), Image.Resampling.BILINEAR)
        self.foto = ImageTk.PhotoImage(imagen)
        self.video.itemconfigure(self.video_img, image=self.foto)

    def detener_camara(self):
        if self.programado is not None:
            self.ventana.after_cancel(self.programado)
            self.programado = None
        if self.estado == "repeticion":
            self.directo.terminar()
            self.resultado.configure(text="Sin evaluar · captura interrumpida", fg=SUAVE)
        if self.camara is not None:
            self.camara.release()
            self.camara = None
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
        self.estado = "apagada"
        self.fase.set(0)
        self.ultima_respuesta = {}
        self.video.itemconfigure(self.video_img, image="")
        self.video.itemconfigure(self.video_texto, text="Cámara apagada")
        self.video.itemconfigure(self.video_reloj, text="")
        self.foto = None
        self.sincronizar_botones()

    def cerrar(self):
        self.detener_camara()
        self.ventana.destroy()


def main():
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

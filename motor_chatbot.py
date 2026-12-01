
# motor_chatbot.py - Integrante 4
# Clasificacion de preguntas, memoria de contexto
# y motor del chatbot UPQ.

import os
from collections import deque

import joblib 
import numpy as np

from respuestas import (
    MENSAJE_FALLBACK,
    obtener_respuesta,
    normalizar_texto
)


# ==========================================
# CONFIGURACION DEL MODELO
# ==========================================

BASE = os.path.dirname(os.path.abspath(__file__))

RUTA_MODELO = os.path.join(
    BASE,
    "modelos",
    "modelo_svm.joblib"
)

UMBRAL_CONFIANZA = 0.25
UMBRAL_CONTEXTO = 0.1

MAX_PALABRAS_SEGUIMIENTO = 5
MAX_HISTORIAL = 5


# ==========================================
# CARGAR MODELO ENTRENADO
# ==========================================

if not os.path.isfile(RUTA_MODELO):

    raise FileNotFoundError(
        "No se encontro modelo_svm.joblib. "
        "Ejecuta primero python modelo_svm.py"
    )

_modelo = joblib.load(RUTA_MODELO)

VOCABULARIO = set(
    _modelo.named_steps["tfidf"].vocabulary_
)


# ==========================================
# SALUDOS
# ==========================================

SALUDOS = {
    "hola",
    "oye",
    "una duda",
    "buenos dias",
    "buenas tardes",
    "buenas noches",
    "buenas",
    "que tal",
    "hey",
    "holi",
    "hola buenas",
    "hola buenos dias",
    "hola buenas tardes",
    "hola buenas noches",
    "hola que tal",
    "hola como estas"
}


# ==========================================
# DESPEDIDAS
# ==========================================

DESPEDIDAS = {
    "adios",
    "hasta luego",
    "nos vemos",
    "hasta pronto",
    "bye",
    "chao",
    "hasta mañana",
    "hasta la proxima"
}


# ==========================================
# AGRADECIMIENTOS
# ==========================================

AGRADECIMIENTOS = {
    "gracias",
    "muchas gracias",
    "te lo agradezco",
    "gracias por la ayuda",
    "muchas gracias por la informacion",
    "gracias por responder",
    "ok gracias",
    "muy amable"
}


# ==========================================
# PALABRAS VACIAS
# ==========================================

VACIAS = {
    "de", "la", "el", "los", "las",
    "en", "y", "a", "un", "una",
    "del", "al", "hay", "es", "se",
    "me", "mi", "tu", "su", "por",
    "para", "con", "que", "lo"
}


# ==========================================
# MEMORIA DE CONTEXTO
# ==========================================

def crear_contexto():

    return {
        "historial": deque(maxlen=MAX_HISTORIAL),
        "ultima_intencion": None,
        "ultima_pregunta": None
    }


_contexto = crear_contexto()


# ==========================================
# LIMPIAR CONTEXTO
# ==========================================

def limpiar_contexto(contexto=None):

    if contexto is None:
        contexto = _contexto

    contexto["historial"].clear()

    contexto["ultima_intencion"] = None
    contexto["ultima_pregunta"] = None


# ==========================================
# CONSULTAR HISTORIAL
# ==========================================

def obtener_historial(contexto=None):

    if contexto is None:
        contexto = _contexto

    return list(contexto["historial"])


# ==========================================
# CLASIFICACION DE INTENCIONES
# ==========================================

def clasificar(pregunta):

    """Devuelve la intencion y el puntaje del modelo."""

    texto = [normalizar_texto(pregunta)]

    if hasattr(_modelo, "decision_function"):

        # Clasificacion mediante SVM
        puntajes = _modelo.decision_function(texto)[0]

    else:

        # Compatibilidad con Naive Bayes
        puntajes = _modelo.predict_proba(texto)[0]

    i = int(np.argmax(puntajes))

    intencion = _modelo.classes_[i]

    confianza = float(puntajes[i])

    return intencion, confianza


# ==========================================
# DETECTAR PREGUNTAS DE SEGUIMIENTO
# ==========================================

def es_seguimiento(pregunta):

    palabras = normalizar_texto(pregunta).split()

    if not palabras:

        return False

    if len(palabras) > MAX_PALABRAS_SEGUIMIENTO:

        return False

    # Evitar utilizar contexto para entradas
    # compuestas solamente por palabras vacias.
    relevantes = [
        palabra
        for palabra in palabras
        if palabra not in VACIAS
    ]

    if not relevantes:

        return False

    # Buscar palabras desconocidas por el modelo
    desconocidas = [
        palabra
        for palabra in relevantes
        if palabra not in VOCABULARIO
    ]

    return not desconocidas


# ==========================================
# GENERAR RESPUESTA FALLBACK
# ==========================================

def generar_fallback(confianza=0.0):

    return {
        "intencion": None,
        "confianza": confianza,
        "respuesta": MENSAJE_FALLBACK,
        "contexto": False,
        "fallback": True
    }


# ==========================================
# MOTOR PRINCIPAL DEL CHATBOT
# ==========================================

def responder(
    pregunta,
    umbral=UMBRAL_CONFIANZA,
    contexto=None
):

    """
    Devuelve intencion, confianza, respuesta,
    uso del contexto y fallback.
    """

    if contexto is None:

        contexto = _contexto

    # 1. Validar preguntas vacias
    if not pregunta or not pregunta.strip():

        return {
            "intencion": None,
            "confianza": 0.0,
            "respuesta": (
                "Escribe una pregunta para poder ayudarte."
            ),
            "contexto": False,
            "fallback": True
        }

    # 2. Normalizar la pregunta
    texto_usuario = normalizar_texto(pregunta)

    # 3. Validar que exista al menos una letra
    if not any(c.isalpha() for c in texto_usuario):

        return generar_fallback()

    # 4. Reconocer saludos
    if texto_usuario in SALUDOS:

        return {
            "intencion": "saludo",
            "confianza": 1.0,
            "respuesta": (
                "Hola, soy el asistente virtual de la UPQ, "
                "creado por el grupo TIID 212. "
                "¿En qué puedo ayudarte?"
            ),
            "contexto": False,
            "fallback": False
        }

    # 5. Reconocer despedidas
    if texto_usuario in DESPEDIDAS:

        limpiar_contexto(contexto)

        return {
            "intencion": "despedida",
            "confianza": 1.0,
            "respuesta": (
                "Hasta luego. Gracias por utilizar "
                "el asistente virtual de la UPQ."
            ),
            "contexto": False,
            "fallback": False
        }

    # 6. Reconocer agradecimientos
    if texto_usuario in AGRADECIMIENTOS:

        return {
            "intencion": "agradecimiento",
            "confianza": 1.0,
            "respuesta": (
                "De nada. Si tienes otra pregunta sobre "
                "la UPQ, estoy para ayudarte."
            ),
            "contexto": False,
            "fallback": False
        }

    # 7. Clasificar mediante el modelo SVM
    intencion, confianza = clasificar(
        texto_usuario
    )

    usa_contexto = False

    # 8. Recuperar memoria de la conversacion
    ultima_intencion = contexto["ultima_intencion"]

    ultima_pregunta = contexto["ultima_pregunta"]

    # 9. Detectar preguntas de seguimiento
    if (
        ultima_intencion
        and ultima_pregunta
        and es_seguimiento(texto_usuario)
        and confianza < UMBRAL_CONTEXTO
    ):

        usa_contexto = True

        intencion = ultima_intencion

    # 10. Comprobar umbral de confianza
    elif confianza < umbral:

        contexto["historial"].append(
            (pregunta, None)
        )

        return generar_fallback(confianza)

    # 11. Construir consulta con contexto
    if usa_contexto:

        consulta = (
            f"{ultima_pregunta} "
            f"{texto_usuario}"
        )

    else:

        consulta = texto_usuario

    # 12. Recuperar respuesta mediante similitud coseno
    respuesta = obtener_respuesta(
        intencion,
        consulta
        
    )

  
    

    # 13. Validar que exista una respuesta adecuada
    if not respuesta or respuesta == MENSAJE_FALLBACK:

        contexto["historial"].append(
            (pregunta, None)
        )

        return generar_fallback(confianza)

    # 14. Actualizar memoria de contexto
    contexto["ultima_intencion"] = intencion

    if not usa_contexto:

        contexto["ultima_pregunta"] = texto_usuario

    # 15. Guardar pregunta en el historial
    contexto["historial"].append(
        (pregunta, intencion)
    )

    # 16. Devolver respuesta final
    return {
        "intencion": intencion,
        "confianza": confianza,
        "respuesta": respuesta,
        "contexto": usa_contexto,
        "fallback": False
    }


# ==========================================
# PRUEBAS DESDE LA TERMINAL
# ==========================================

if __name__ == "__main__":

    print("======================================")
    print("       ASISTENTE VIRTUAL UPQ")
    print("======================================")
    print("Escribe 'salir' para terminar.")
    print("Escribe 'limpiar' para borrar el contexto.")
    print("Escribe 'historial' para consultar la memoria.")

    try:

        while True:

            q = input("\nTú: ").strip()

            if q.lower() == "salir":

                print("Bot: Hasta luego.")
                break

            if q.lower() == "limpiar":

                limpiar_contexto()

                print(
                    "Bot: Contexto de la conversacion eliminado."
                )

                continue

            if q.lower() == "historial":

                historial = obtener_historial()

                if not historial:

                    print("No hay preguntas en el historial.")

                else:

                    print("\n===== HISTORIAL =====")

                    for i, registro in enumerate(
                        historial, start=1
                    ):

                        pregunta, intencion = registro

                        print(
                            f"{i}. {pregunta} | {intencion}"
                        )

                continue

            r = responder(q)

            print(
                f"[{r['intencion']} | confianza "
                f"{r['confianza']:.2f} | "
                f"contexto={r['contexto']} | "
                f"fallback={r['fallback']}]"
            )

            print("Bot:", r["respuesta"])

    except (KeyboardInterrupt, EOFError):

        print("\nBot: Hasta luego.")

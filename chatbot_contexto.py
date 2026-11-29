
import re
import unicodedata
from collections import deque

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modelo_svm import COL_ETIQUETA, COL_TEXTO, RUTA_MODELO, leer_dataset


UMBRAL = 0.0           
UMBRAL_CONTEXTO = 0.1   
MAX_PALABRAS_SEGUIMIENTO = 5  
MAX_HISTORIAL = 5       
MOSTRAR_DEBUG = True    

MENSAJE_FALLBACK = ("Lo siento, no estoy seguro de haber entendido tu pregunta. "
                    "Intenta reformularla o consulta www.upq.mx / (442) 101 9000.")

SALUDOS = {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "hey"}
AGRADECIMIENTOS = {"gracias", "muchas gracias", "ok gracias", "muy amable"}
DESPEDIDAS = {"adios", "hasta luego", "bye", "chao", "nos vemos"}


VACIAS = {"de", "la", "el", "los", "las", "en", "y", "a", "un", "una", "del", "al",
          "hay", "es", "se", "me", "mi", "tu", "su", "por", "para", "con", "que", "lo"}


def normalizar(texto):

    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^\w\s]", " ", texto).strip()


class ChatbotUPQ:
    def __init__(self, ruta_modelo=RUTA_MODELO, umbral=UMBRAL):
        self.modelo = joblib.load(ruta_modelo)
        self.umbral = umbral
        self.vocabulario = set(self.modelo.named_steps["tfidf"].vocabulary_)


        df = leer_dataset().dropna(subset=[COL_TEXTO, COL_ETIQUETA])
        self.indices = {}
        for intencion, grupo in df.groupby(COL_ETIQUETA):
            textos = [self._sin_vacias(normalizar(t)) for t in grupo[COL_TEXTO]]
            vec = TfidfVectorizer(ngram_range=(1, 2))
            matriz = vec.fit_transform(textos)
            self.indices[intencion] = (vec, matriz, grupo["respuesta"].tolist())


        self.historial = deque(maxlen=MAX_HISTORIAL)
        self.ultima_intencion = None
        self.ultima_pregunta = None


    @staticmethod
    def _sin_vacias(texto):
        palabras = [p for p in texto.split() if p not in VACIAS]
        return " ".join(palabras) if palabras else texto

    def clasificar(self, texto):
        puntajes = self.modelo.decision_function([texto.lower().strip()])[0]
        i = puntajes.argmax()
        return self.modelo.classes_[i], float(puntajes[i])

    def mejor_respuesta(self, texto, intencion):
        vec, matriz, respuestas = self.indices[intencion]
        consulta = vec.transform([self._sin_vacias(normalizar(texto))])
        similitud = cosine_similarity(consulta, matriz)[0]
        return respuestas[similitud.argmax()]

    def es_seguimiento(self, texto):

        palabras = normalizar(texto).split()
        if not palabras or len(palabras) > MAX_PALABRAS_SEGUIMIENTO:
            return False
        desconocidas = [p for p in palabras if p not in self.vocabulario and p not in VACIAS]
        return not desconocidas

    def responder(self, texto):

        limpio = normalizar(texto)

        if limpio in SALUDOS:
            return "¡Hola! Soy el asistente de la UPQ. ¿En qué te puedo ayudar?", {"tipo": "saludo"}
        if limpio in AGRADECIMIENTOS:
            return "¡Con gusto! ¿Necesitas algo más?", {"tipo": "agradecimiento"}
        if limpio in DESPEDIDAS:
            return "¡Hasta luego! Que tengas un excelente día.", {"tipo": "despedida"}

        intencion, puntaje = self.clasificar(texto)
        usa_contexto = False

        # Pregunta corta y poco clara + ya había un tema -> seguimos con ese tema
        if (self.ultima_intencion and self.es_seguimiento(texto)
                and puntaje < UMBRAL_CONTEXTO):
            usa_contexto = intencion != self.ultima_intencion or puntaje < self.umbral
            intencion = self.ultima_intencion
        elif puntaje < self.umbral:
            intencion = None

        if intencion is None:
            respuesta = MENSAJE_FALLBACK
        else:
            # En un seguimiento se une la pregunta anterior para buscar mejor la respuesta
            consulta = f"{self.ultima_pregunta} {texto}" if usa_contexto else texto
            respuesta = self.mejor_respuesta(consulta, intencion)
            self.ultima_intencion = intencion
            self.ultima_pregunta = texto if not usa_contexto else self.ultima_pregunta

        self.historial.append((texto, intencion))
        info = {"intencion": intencion, "confianza": puntaje,
                "contexto": usa_contexto, "fallback": intencion is None}
        return respuesta, info


def main():
    bot = ChatbotUPQ()
    print("Chatbot UPQ (escribe 'salir' para terminar)\n")
    while True:
        texto = input("Tú: ").strip()
        if not texto:
            continue
        if texto.lower() == "salir":
            break
        respuesta, info = bot.responder(texto)
        if MOSTRAR_DEBUG and "intencion" in info:
            print(f"[{info['intencion']} | confianza {info['confianza']:.2f} | "
                  f"contexto={info['contexto']} | fallback={info['fallback']}]")
        print(f"Bot: {respuesta}\n")


if __name__ == "__main__":
    main()

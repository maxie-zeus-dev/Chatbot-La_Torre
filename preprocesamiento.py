
import re
import unicodedata
import nltk

from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

try:
    stopwords.words("spanish")
except LookupError:
    nltk.download("stopwords", quiet=True)

class TextPreprocessor:

    def __init__(self):
        # Inicializar herramientas NLP en español
        self.stopwords = set(stopwords.words("spanish"))
        self.stemmer = SnowballStemmer("spanish")

        # Conservar negaciones importantes
        self.protegidas = {"no", "sin", "ni"}
        self.stopwords -= self.protegidas

    def normalizar(self, texto):
        # Convertir a minúsculas
        texto = texto.lower()

        # Eliminar acentos
        texto = "".join(
            caracter for caracter in
            unicodedata.normalize("NFD", texto)
            if unicodedata.category(caracter) != "Mn"
        )

        # Eliminar signos y caracteres especiales
        texto = re.sub(r"[^a-z0-9\s]", " ", texto)

        # Eliminar espacios adicionales
        texto = re.sub(r"\s+", " ", texto).strip()

        return texto

    def tokenizar(self, texto):
        # Separar palabras
        return texto.split()

    def eliminar_stopwords(self, tokens):
        return [
            token for token in tokens
            if token not in self.stopwords
        ]

    def aplicar_stemming(self, tokens):
        return [
            self.stemmer.stem(token)
            for token in tokens
        ]

    def procesar(self, texto):
        # Pipeline completo
        texto_normalizado = self.normalizar(texto)
        tokens = self.tokenizar(texto_normalizado)
        tokens_filtrados = self.eliminar_stopwords(tokens)
        tokens_stem = self.aplicar_stemming(tokens_filtrados)

        return " ".join(tokens_stem)

preprocesador = TextPreprocessor()


def preprocesar_consultas(textos):
    return [preprocesador.procesar(texto) for texto in textos]

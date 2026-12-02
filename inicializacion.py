
import json
import joblib
import nltk

from pathlib import Path

from componentes import (
    VisualClassifier,
    GestorConversacionalIntegrado,
    CondominiumAssistantIntegrado,
    IntelligentAgentIntegrado
)


def inicializar_sistema(ruta_proyecto=None):

    if ruta_proyecto is None:
        ruta_proyecto = Path(__file__).resolve().parent

    ruta_proyecto = Path(ruta_proyecto)

    # Preparar recursos lingüísticos
    for recurso in ["punkt", "punkt_tab", "stopwords"]:
        nltk.download(recurso, quiet=True)

    # Cargar modelo NLP
    modelo_nlp = joblib.load(
        ruta_proyecto /
        "clasificador_intenciones_final.pkl"
    )

    # Cargar configuración
    with open(
        ruta_proyecto / "configuracion_agente.json",
        encoding="utf-8"
    ) as archivo:

        configuracion = json.load(archivo)

    # Cargar modelo visual
    clasificador_visual = VisualClassifier(
        ruta_proyecto /
        "efficientnet_condominio_final.keras",
        ruta_proyecto /
        "metadata_visual_final.json"
    )

    # Inicializar componentes conversacionales
    gestor = GestorConversacionalIntegrado()

    asistente = CondominiumAssistantIntegrado(
        modelo_nlp=modelo_nlp,
        clasificador_visual=clasificador_visual,
        gestor_conversacional=gestor,
        configuracion=configuracion
    )

    agente = IntelligentAgentIntegrado(
        asistente=asistente,
        configuracion=configuracion
    )

    return agente

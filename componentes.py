
import json
import re
import unicodedata
import numpy as np
import tensorflow as tf
import nltk

from pathlib import Path
from PIL import Image
from nltk.tokenize import word_tokenize

from CondominiumAssistant import CondominiumAssistant

def normalizar_texto(mensaje):

    # Convertir a minúsculas
    mensaje = mensaje.lower()

    # Eliminar acentos
    mensaje = ''.join(
        caracter for caracter in unicodedata.normalize("NFD", mensaje)
        if unicodedata.category(caracter) != "Mn")

    # Sustituir signos de puntuación por espacios
    mensaje = re.sub(r"[^\w\s]", " ", mensaje)

    # Separar el mensaje en tokens
    tokens = word_tokenize(mensaje, language="spanish")

    # Conservar únicamente palabras y números
    tokens = [
        token for token in tokens
        if token.isalnum()
    ]

    return tokens

class DetectIntent:

    def __init__(self):

        # Diccionario de intenciones y patrones asociados
        self.intenciones = {
            "consultar_horarios": [
                ["horario", "alberca"],
                ["horario", "terraza"],
                ["horario"],
                ["hora", "abre"],
                ["hora", "cierra"],
                ["lunes", "alberca"]
            ],

            "consultar_uso_areas": [
                ["invitados", "alberca"],
                ["usar", "alberca"],
                ["usar", "terraza"],
                ["asadores"],
                ["asador"]
            ],

            "consultar_reservaciones": [
                ["reservar"],
                ["reservacion"],
                ["apartar"],
                ["rentar", "terraza"],
                ["tener", "evento"],
                ["fiesta"],
                ["evento"],
                ["celebracion"],
                ["carne", "asada"]
            ],

            "consultar_cuotas": [
                ["cuotas"],
                ["mantenimiento", "pagar"],
                ["pago", "mantenimiento"],
                ["adeudo"]
            ],

            "consultar_construccion": [
                ["construir"],
                ["construccion"],
                ["obra"],
                ["albaniles"],
                ["remodelacion"],
                ["horario", "construir"],
                ["horario", "construccion"],
                ["hora", "albaniles"]
            ],

            "consultar_mascotas": [
                ["mascotas"],
                ["perro"],
                ["gato"]
            ],

            "consultar_vialidad": [
                ["estacionamiento"],
                ["estacionarme"],
                ["velocidad"],
                ["vialidad"],
                ["tag"]
            ],

            "reportar_incidencia": [
                ["reportar"],
                ["queja"],
                ["denunciar"],
                ["ruido", "vecino"],
                ["incidencia"]
            ]
        }

    def detectar_intencion(self, mensaje):

        tokens = normalizar_texto(mensaje)
        conjunto_tokens = set(tokens)

        mejor_intencion = "intencion_desconocida"
        mejor_puntuacion = 0

        for intencion, patrones in self.intenciones.items():

            for patron in patrones:

                # Verificar si todas las palabras del patrón aparecen
                if all(palabra in conjunto_tokens for palabra in patron):

                    puntuacion = len(patron)

                    if puntuacion > mejor_puntuacion:
                        mejor_puntuacion = puntuacion
                        mejor_intencion = intencion

        return mejor_intencion

class KnowledgeBase:

    def __init__(self):

        # Base de conocimiento organizada por intención y tema
        self.conocimiento = {

            "consultar_horarios": {

                "alberca": {
                    "respuesta": (
                        "El horario de la alberca es de 08:00 a 21:00 horas. "
                        "No está permitido utilizarla los lunes ni durante "
                        "los periodos de mantenimiento."
                    ),
                    "fuente": (
                        "Reglamento de Áreas Comunes de La Torre, "
                        "artículos 22 y 31."
                    )
                },

                "terraza": {
                    "respuesta": (
                        "El horario de la terraza es de 09:00 a 21:00 horas."
                    ),
                    "fuente": (
                        "Reglamento de Áreas Comunes de La Torre, "
                        "artículo 10."
                    )
                }
            },

            "consultar_uso_areas": {

                "invitados_alberca": {
                    "respuesta": (
                        "Se permite un máximo de seis invitados por lote "
                        "para el uso de la alberca."
                    ),
                    "fuente": (
                        "Reglamento de Áreas Comunes de La Torre, "
                        "artículo 34."
                    )
                }
            },

            "consultar_reservaciones": {

                "terraza": {
                    "respuesta": (
                        "Para reservar la terraza debes estar al corriente "
                        "en tus cuotas y solicitarla con al menos una "
                        "semana de anticipación. La disponibilidad debe "
                        "confirmarse con la persona encargada de la agenda."
                    ),
                    "fuente": (
                        "Reglamento de Áreas Comunes de La Torre, "
                        "artículos 14, 15 y 16."
                    )
                }
            },

            "consultar_mascotas": {

                "terraza": {
                    "respuesta": (
                        "No está permitido introducir mascotas al área "
                        "techada de la terraza."
                    ),
                    "fuente": (
                        "Reglamento de Áreas Comunes de La Torre, "
                        "artículo 18."
                    )
                }
            },

            "consultar_cuotas": {

              "mantenimiento": {
                  "respuesta": (
                      "La responsabilidad del pago de las cuotas de "
                      "mantenimiento corresponde al propietario del inmueble, "
                      "independientemente de que esté rentado o desocupado."
                  ),
                  "fuente": (
                      "Reglamento General de Casa Fuerte, artículo 36."
                  )
                }
            },

            "consultar_construccion": {

              "horarios_obra": {
                  "respuesta": (
                      "Los trabajos de construcción están permitidos de "
                      "lunes a viernes de 08:00 a 18:00 horas y los "
                      "sábados de 08:00 a 13:00 horas. "
                      "Existen restricciones adicionales para días festivos."
                  ),
                  "fuente": (
                      "Reglamento de Construcción de Casa Fuerte, "
                      "apartado 3.9."
                  )
              }
            },

          "consultar_vialidad": {

            "velocidad": {
                "respuesta": (
                    "La velocidad máxima permitida es de 20 km/h "
                    "en las vialidades internas de los cotos y "
                    "40 km/h en la avenida principal."
                ),
                "fuente": (
                    "Reglamento General de Casa Fuerte, artículo 91."
                )
              },

            "estacionamiento_visitas": {
                "respuesta": (
                    "Los espacios de estacionamiento para visitantes "
                    "están destinados exclusivamente a ese propósito."
                ),
                "fuente": (
                    "Reglamento de Áreas Comunes de La Torre, artículo 38."
                )
              }
          },

          "reportar_incidencia": {

              "queja": {
                  "respuesta": (
                      "Puedes presentar una queja por escrito ante la "
                      "administración o el consejo correspondiente para "
                      "su revisión. Este asistente no determina "
                      "infracciones ni aplica sanciones."
                  ),
                  "fuente": (
                      "Reglamento General de Casa Fuerte, "
                      "artículos 25 y 35."
                  )
              }
          }
    }

    def obtener_respuesta(self, intencion, tema):

        # Buscar la intención en la base de conocimiento
        informacion_intencion = self.conocimiento.get(intencion)

        if informacion_intencion is None:
            return None

        # Buscar el tema dentro de la intención
        informacion_tema = informacion_intencion.get(tema)

        if informacion_tema is None:
            return None

        return informacion_tema

class EntityExtractor:

    def __init__(self):

        self.areas = [
            "alberca",
            "terraza",
            "jardin",
            "asador"
        ]

        self.dias = [
            "lunes", "martes", "miercoles",
            "jueves", "viernes", "sabado", "domingo"
        ]

    def extraer_entidades(self, mensaje):

        tokens = normalizar_texto(mensaje)
        palabras = set(tokens)
        entidades = {
            "area": None,
            "dia": None,
            "cantidad": None
        }

        # Identificar el área común
        for area in self.areas:
            if area in palabras:
                entidades["area"] = area
                break

        # Identificar el día de la semana
        for dia in self.dias:
            if dia in palabras:
                entidades["dia"] = dia
                break

        # Identificar cantidades numéricas
        for token in tokens:
            if token.isdigit():
                entidades["cantidad"] = int(token)
                break

        return entidades

class ConversationManager:

    def __init__(self):

        # Crear los componentes necesarios
        self.detector = DetectIntent()
        self.base = KnowledgeBase()
        self.extractor = EntityExtractor()
        self.estado = None

    def identificar_tema(self, intencion, mensaje):

        tokens = normalizar_texto(mensaje)
        palabras = set(tokens)

        if intencion == "consultar_horarios":

            if "alberca" in palabras:
                return "alberca"

            elif "terraza" in palabras:
                return "terraza"

        elif intencion == "consultar_uso_areas":

            if "alberca" in palabras and "invitados" in palabras:
                return "invitados_alberca"

        elif intencion == "consultar_reservaciones":
            return "terraza"

        elif intencion == "consultar_cuotas":
            # Identificar preguntas sobre fechas de pago
            if any(palabra in palabras for palabra in
                  ["cuando", "fecha", "vence", "vencimiento"]):
                  return "fecha_pago"

            # Identificar preguntas sobre responsabilidad de pago
            elif any(palabra in palabras for palabra in
                  ["quien", "responsable", "obligacion"]):
                  return "mantenimiento"

            return None

        elif intencion == "consultar_construccion":
            return "horarios_obra"

        elif intencion == "consultar_mascotas":

            if "terraza" in palabras:
                return "terraza"

        elif intencion == "consultar_vialidad":

            if "velocidad" in palabras:
                return "velocidad"

            elif (
                "estacionamiento" in palabras
                or "estacionarme" in palabras
            ):
                return "estacionamiento_visitas"

        elif intencion == "reportar_incidencia":
            return "queja"

        return None

    def evaluar_restricciones(self, intencion, mensaje):

        entidades = self.extractor.extraer_entidades(mensaje)
        palabras = set(normalizar_texto(mensaje))

        restricciones = []

        # Reglas específicas de la alberca
        if entidades["area"] == "alberca":

            if entidades["dia"] == "lunes":
                restricciones.append(
                    "La alberca no puede utilizarse los lunes "
                    "(artículo 31 del Reglamento de La Torre)."
                )

            # Evaluar cantidad solamente cuando se habla de invitados
            if "invitados" in palabras or "invitado" in palabras:

                cantidad = entidades["cantidad"]

                if cantidad is not None and cantidad > 6:
                    restricciones.append(
                        "Se supera el máximo permitido de seis "
                        "invitados por lote (artículo 34 del "
                        "Reglamento de La Torre)."
                    )

        return restricciones

    def manejar_aclaracion(self, mensaje):

            palabras = set(normalizar_texto(mensaje))

            if self.estado == "esperando_ubicacion_evento":

                if "terraza" in palabras:
                    resultado = self.base.obtener_respuesta(
                      "consultar_reservaciones",
                      "terraza"
                    )
                    self.estado = None
                    if resultado is None:
                      return "No encontre informacion sobre reservaciones."
                    return (
                        resultado["respuesta"]
                        + "\nFuente: "
                        + resultado["fuente"]
                    )

                elif "casa" in palabras or "vivienda" in palabras:
                    self.estado = None
                return (
                    "Para eventos dentro de una vivienda particular "
                    "debes respetar las disposiciones del reglamento "
                    "general. Si necesitas conocer restricciones "
                    "específicas, consulta con la administración."
                  )
            else:
                return (
                    "¿El evento será en la terraza del coto "
                    "o dentro de tu vivienda?"
                )
            return None

    def responder(self, mensaje):

        # Paso 1: Comprobar si existe una aclaración pendiente
        if self.estado is not None:

            respuesta_aclaracion = self.manejar_aclaracion(mensaje)
            if respuesta_aclaracion is not None:
              return respuesta_aclaracion


        # Paso 2: identificar la intención
        intencion = self.detector.detectar_intencion(mensaje)

        if intencion == "intencion_desconocida":
            return (
                "Lo siento, no pude identificar tu consulta. "
                "Puedo ayudarte con reglamentos, horarios, "
                "áreas comunes, reservaciones, cuotas, "
                "construcción, mascotas y vialidades."
            )

        # Paso 3: Identificar consultas sobre eventos sin ubicación
        palabras = set(normalizar_texto(mensaje))

        if (
            any(palabra in palabras for palabra in
                ["fiesta", "evento", "celebracion"])
            and "terraza" not in palabras
            and "casa" not in palabras
            and "vivienda" not in palabras
        ):

            self.estado = "esperando_ubicacion_evento"

            return (
                "¿El evento será en la terraza del coto "
                "o dentro de tu vivienda?"
            )

        # Paso 4: Evaluar restricciones específicas
        restricciones = self.evaluar_restricciones(intencion, mensaje)

        if restricciones:
            return (
                "De acuerdo con el reglamento, existen "
                "las siguientes restricciones:\n"
                + "\n".join("- " + regla for regla in restricciones)
            )


        # Paso 5: identificar el tema
        tema = self.identificar_tema(intencion, mensaje)

        if tema is None:
            return (
                "Comprendo el tema de tu consulta, pero necesito "
                "más información para responder correctamente."
            )

        # Paso 6: recuperar información
        resultado = self.base.obtener_respuesta(intencion, tema)

        if resultado is None:
            return (
                "No cuento con información documentada "
                "para responder esta consulta."
            )

        # Paso 6: construir respuesta con su fuente
        return (
            resultado["respuesta"]
            + "\nFuente: "
            + resultado["fuente"]
        )

class IntelligentAgent:

    def __init__(self, asistente, configuracion):
        # Componentes existentes
        self.asistente = asistente
        self.modelo_nlp = asistente.modelo_nlp
        # Configuración del agente
        self.configuracion = configuracion
        # Umbrales de decisión
        self.umbral_nlp = configuracion["nlp"]["umbral_margen_decision"]
        self.umbral_visual = configuracion["vision"]["umbral_puntuacion"]

    def percibir_texto(self, texto):
        # Validar entrada
        if not isinstance(texto, str):
            raise ValueError("La consulta debe ser de tipo texto.")

        if not texto.strip():
            raise ValueError("La consulta no puede estar vacía.")

        # Recuperar componentes del pipeline existente
        preprocesamiento = self.modelo_nlp.named_steps["preprocesamiento"]
        vectorizador = self.modelo_nlp.named_steps["tfidf"]
        clasificador = self.modelo_nlp.named_steps["clasificador"]

        # Procesamiento del texto
        texto_procesado = preprocesamiento.transform([texto])
        vector = vectorizador.transform(texto_procesado)

        # Obtener puntuaciones del clasificador SVM
        puntuaciones = clasificador.decision_function(vector)[0]
        clases = clasificador.classes_

        # Ordenar intenciones de mayor a menor puntuación
        indices = np.argsort(puntuaciones)[::-1]
        indice_principal = indices[0]
        indice_secundario = indices[1]
        puntuacion_principal = float(puntuaciones[indice_principal])
        puntuacion_secundaria = float(puntuaciones[indice_secundario])
        margen_decision = (puntuacion_principal - puntuacion_secundaria)

        # Identificar características activas
        caracteristicas_activas = int(vector.nnz)

        # Construir percepción del agente
        percepcion = {

            "consulta": texto,
            "texto_procesado":
                texto_procesado[0],
            "intencion_principal":
                str(clases[indice_principal]),
            "segunda_intencion":
                str(clases[indice_secundario]),
            "puntuacion_principal":
                puntuacion_principal,
            "puntuacion_secundaria":
                puntuacion_secundaria,
            "margen_decision":
                margen_decision,
            "caracteristicas_activas":
                caracteristicas_activas,
            "vector_vacio":
                caracteristicas_activas == 0
        }

        return percepcion

    def decidir_texto(self, percepcion):

        # Recuperar parámetros de configuración
        configuracion_nlp = self.configuracion["nlp"]

        # Regla R01: vector vacío
        if (
            configuracion_nlp["detectar_vector_vacio"]
            and percepcion["vector_vacio"]
        ):

            return {
                "regla": "R01",
                "decision": "solicitar_reformulacion",
                "intencion_aceptada": False,
                "motivo": (
                    "La consulta no contiene características "
                    "reconocidas por el modelo NLP."
                )
            }

        # Regla R02: margen de decisión insuficiente
        if ( percepcion["margen_decision"] < self.umbral_nlp):

            if configuracion_nlp["solicitar_aclaracion"]:
                decision = "solicitar_aclaracion"
            else:
                decision = "solicitar_revision_manual"

            return {
                "regla": "R02",
                "decision": decision,
                "intencion_aceptada": False,
                "motivo": (
                    "El margen entre las intenciones "
                    "principales es inferior al umbral "
                    "establecido."
                )
            }

        # Regla R03: aceptar intención
        return {
            "regla": "R03",
            "decision": "aceptar_intencion",
            "intencion_aceptada": True,
            "motivo": (
                "La consulta supera las reglas "
                "de validación NLP."
            )
        }

    def describir_intencion(self, intencion):

        descripciones = {
            "consultar_construccion":
                "construcción o remodelaciones",

            "consultar_cuotas":
                "cuotas y mantenimiento",

            "consultar_horarios":
                "horarios de las instalaciones",

            "consultar_mascotas":
                "reglas sobre mascotas",

            "consultar_reservaciones":
                "reservación de espacios",

            "consultar_uso_areas":
                "uso de áreas comunes",

            "consultar_vialidad":
                "vialidad y estacionamiento",

            "reportar_incidencia":
                "reporte de incidencias"
        }

        return descripciones.get(
            intencion,
            intencion
        )

    def ejecutar_accion(self, percepcion, decision):

        accion = decision["decision"]

        resultado = {
            "consulta": percepcion["consulta"],
            "intencion": None,
            "clasificacion_visual": None,
            "respuesta": "",
            "requiere_validacion_humana": False
        }

        # R01: solicitar reformulación
        if accion == "solicitar_reformulacion":

            resultado["respuesta"] = (
                "No pude identificar el tema de tu consulta. "
                "Puedo ayudarte con horarios, construcción, "
                "cuotas, mascotas, reservaciones, áreas "
                "comunes, vialidad y reportes de incidencias. "
                "¿Podrías reformular tu pregunta?"
            )

        # R02: solicitar aclaración
        elif accion == "solicitar_aclaracion":

            opcion_principal = self.describir_intencion(percepcion["intencion_principal"])
            opcion_secundaria = self.describir_intencion(percepcion["segunda_intencion"])

            resultado["respuesta"] = (
                "Necesito un poco más de información. "
                f"¿Tu consulta está relacionada con "
                f"{opcion_principal} o con "
                f"{opcion_secundaria}? "
                "Por favor, proporciona más detalles."
            )

        # Alternativa de revisión manual
        elif accion == "solicitar_revision_manual":

            resultado["respuesta"] = (
                "No pude interpretar tu consulta con "
                "suficiente certeza. Te recomiendo "
                "consultar directamente a la administración."
            )

            resultado["requiere_validacion_humana"] = True

        # R03: delegar al asistente existente
        elif accion == "aceptar_intencion":

            resultado_asistente = (self.asistente.procesar_consulta(percepcion["consulta"])
            )

            resultado.update(resultado_asistente)

            # Las incidencias requieren revisión humana
            if resultado["intencion"] == "reportar_incidencia":
                resultado["requiere_validacion_humana"] = True
                resultado["respuesta"] = (
                    "Se identificó una posible solicitud "
                    "de reporte de incidencia. "
                    "La información deberá ser revisada "
                    "por la administración. "
                    "No se ha registrado un reporte oficial."
                )
        else:
            raise ValueError(f"Acción no reconocida: {accion}")

        return resultado


    def procesar_consulta(self, texto):

        # Etapa 1: percepción
        percepcion = self.percibir_texto(texto)

        # Etapa 2: decisión
        decision = self.decidir_texto(percepcion)

        # Etapa 3: ejecución
        resultado = self.ejecutar_accion(percepcion,decision)

        # Incorporar trazabilidad
        resultado["agente"] = {
            "version": self.configuracion["version"],
            "regla": decision["regla"],
            "decision": decision["decision"],
            "motivo": decision["motivo"],
            "intencion_aceptada":
                decision["intencion_aceptada"],
            "percepcion": percepcion
        }

        return resultado

class VisualClassifier:

    def __init__(self, ruta_modelo, ruta_metadata):

        self.modelo = tf.keras.models.load_model(
            ruta_modelo,
            compile=False
        )

        with open(ruta_metadata, encoding="utf-8") as archivo:
            self.metadata = json.load(archivo)

        self.clases = self.metadata["categorias"]

        self.tamano_imagen = (
            self.metadata["entrada"]["ancho"],
            self.metadata["entrada"]["alto"]
        )

        if self.modelo.output_shape[-1] != len(self.clases):
            raise ValueError("Inconsistencia en categorías visuales.")

    def preparar_imagen(self, ruta_imagen):

        with Image.open(ruta_imagen) as imagen:
            imagen = imagen.convert("RGB")
            imagen = imagen.resize(self.tamano_imagen)
            imagen_array = np.array(imagen, dtype=np.float32)

        return np.expand_dims(imagen_array, axis=0)

    def clasificar(self, ruta_imagen):

        imagen = self.preparar_imagen(ruta_imagen)

        predicciones = self.modelo.predict(
            imagen,
            verbose=0
        )

        indice = int(np.argmax(predicciones[0]))

        return {
            "categoria": self.clases[indice],
            "puntuacion": float(predicciones[0][indice])
        }

class GestorConversacionalIntegrado(ConversationManager):

    def responder_intencion(self, mensaje, intencion):

        palabras = set(normalizar_texto(mensaje))

        # Evitar asumir que un evento será en la terraza
        if intencion == "consultar_reservaciones":

            if "casa" in palabras or "vivienda" in palabras:
                return {
                    "respuesta": (
                        "Consulta con la administración las "
                        "restricciones aplicables a eventos "
                        "en viviendas particulares."
                    ),
                    "fuente": None
                }

            if "terraza" not in palabras:
                return {
                    "respuesta": (
                        "¿Te refieres a una reservación "
                        "de la terraza del coto?"
                    ),
                    "fuente": None
                }

        # Reutilizar las restricciones reglamentarias
        if intencion in [
            "consultar_horarios",
            "consultar_uso_areas"
        ]:

            restricciones = self.evaluar_restricciones(
                intencion,
                mensaje
            )

            if restricciones:
                return {
                    "respuesta": "\n".join(restricciones),
                    "fuente": (
                        "Reglamento de Áreas Comunes "
                        "de La Torre, referencias indicadas."
                    )
                }

        # Evitar responder sobre horarios ante cualquier
        # consulta relacionada con construcción
        if intencion == "consultar_construccion":

            terminos_horario = {
                "horario", "horarios", "hora", "horas",
                "cuando", "lunes", "martes", "miercoles",
                "jueves", "viernes", "sabado", "domingo",
                "festivo", "festivos", "temprano", "tarde"
            }

            if not palabras.intersection(terminos_horario):
                return {
                    "respuesta": (
                        "¿Necesitas información sobre los "
                        "horarios permitidos para construcción?"
                    ),
                    "fuente": None
                }

        # Reutilizar identificación de temas existente
        tema = self.identificar_tema(intencion, mensaje)

        if tema is None:
            return {
                "respuesta": (
                    "Necesito más detalles para identificar "
                    "la información que estás solicitando."
                ),
                "fuente": None
            }

        # Recuperar respuesta documentada
        informacion = self.base.obtener_respuesta(
            intencion,
            tema
        )

        if informacion is None:
            return {
                "respuesta": (
                    "No cuento con información documentada "
                    "para responder esta consulta. "
                    "Te recomiendo consultar a la administración."
                ),
                "fuente": None
            }

        return {
            "respuesta": informacion["respuesta"],
            "fuente": informacion["fuente"]
        }

class CondominiumAssistantIntegrado(CondominiumAssistant):

    def __init__(
        self,
        modelo_nlp,
        clasificador_visual,
        gestor_conversacional,
        configuracion
    ):

        super().__init__(
            modelo_nlp,
            clasificador_visual
        )

        self.gestor_conversacional = gestor_conversacional

        self.umbral_visual = configuracion["vision"][
            "umbral_puntuacion"
        ]

    def procesar_consulta(
        self,
        texto,
        imagen=None,
        intencion=None
    ):

        # Reutilizar la intención aceptada por el agente
        if intencion is None:
            intencion = self.procesar_texto(texto)

        resultado = {
            "consulta": texto,
            "intencion": intencion,
            "clasificacion_visual": None,
            "respuesta": "",
            "fuente": None,
            "requiere_validacion_humana": False
        }

        # Recuperar respuesta conversacional
        informacion = (
            self.gestor_conversacional.responder_intencion(
                texto,
                intencion
            )
        )

        resultado.update(informacion)

        # Procesamiento de incidencias
        if intencion == "reportar_incidencia":

            resultado["requiere_validacion_humana"] = True

            if imagen is not None:

                texto_normalizado = " ".join(
                    normalizar_texto(texto)
                )

                if self.requiere_analisis_visual(
                    texto_normalizado,
                    intencion
                ):

                    prediccion = (
                        self.clasificador_visual.clasificar(imagen)
                    )

                    resultado["clasificacion_visual"] = prediccion

                    categoria = prediccion["categoria"]
                    puntuacion = prediccion["puntuacion"]

                    if puntuacion >= self.umbral_visual:

                        resultado["respuesta"] += (
                            f"\nPosible daño: {categoria}. "
                            f"Puntuación del modelo: {puntuacion:.2%}."
                        )

                    else:

                        resultado["respuesta"] += (
                            "\nLa clasificación visual presenta "
                            "una puntuación inferior al umbral "
                            "establecido."
                        )

                    resultado["respuesta"] += (
                        "\nEl modelo solamente reconoce cuatro "
                        "tipos de daños en pavimento y no puede "
                        "confirmar su existencia ni gravedad."
                    )

                else:

                    resultado["respuesta"] += (
                        "\nLa fotografía no fue analizada porque "
                        "la consulta no identifica una incidencia "
                        "relacionada con pavimento."
                    )

            resultado["respuesta"] += (
                "\nSe requiere validación humana. "
                "No se ha registrado un reporte oficial."
            )

        elif imagen is not None:

            resultado["respuesta"] += (
                "\nLa fotografía no fue analizada porque "
                "la consulta no corresponde a una incidencia."
            )

        return resultado

class IntelligentAgentIntegrado(IntelligentAgent):

    def ejecutar_accion(
        self,
        percepcion,
        decision,
        imagen=None
    ):

        # Reutilizar acciones R01 y R02 previamente validadas
        if decision["decision"] != "aceptar_intencion":

            resultado = super().ejecutar_accion(
                percepcion,
                decision
            )

            resultado["fuente"] = None

            if imagen is not None:
                resultado["respuesta"] += (
                    "\nLa fotografía no fue analizada. "
                    "Primero es necesario aclarar la consulta."
                )

            return resultado

        # R03: ejecutar utilizando la intención aceptada
        return self.asistente.procesar_consulta(
            texto=percepcion["consulta"],
            imagen=imagen,
            intencion=percepcion["intencion_principal"]
        )

    def procesar_consulta(self, texto, imagen=None):

        percepcion = self.percibir_texto(texto)

        decision = self.decidir_texto(percepcion)

        resultado = self.ejecutar_accion(
            percepcion,
            decision,
            imagen
        )

        resultado["agente"] = {
            "version": self.configuracion["version"],
            "regla": decision["regla"],
            "decision": decision["decision"],
            "motivo": decision["motivo"],
            "intencion_aceptada": decision["intencion_aceptada"],
            "percepcion": percepcion
        }

        return resultado


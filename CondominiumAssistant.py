class CondominiumAssistant:

    def __init__(self, modelo_nlp, clasificador_visual):

        # Componentes existentes
        self.modelo_nlp = modelo_nlp
        self.clasificador_visual = clasificador_visual
        # Intenciones que pueden requerir análisis visual
        self.intenciones_visuales = ["reportar_incidencia"]
        # Palabras relacionadas con daños en pavimento
        self.terminos_pavimento = [
            "calle", "pavimento", "bache","socavon",
            "grieta", "asfalto", "carretera","hundimiento"
        ]

    def procesar_texto(self, texto):
        # Clasificar intención del mensaje
        intencion = self.modelo_nlp.predict([texto])[0]
        return str(intencion)

    def requiere_analisis_visual(self, texto, intencion):
        # Comprobar intención
        if intencion not in self.intenciones_visuales:
            return False
        # Comprobar si el mensaje habla de pavimento
        texto_normalizado = texto.lower()
        return any(
            termino in texto_normalizado
            for termino in self.terminos_pavimento
        )

    def procesar_consulta(self, texto, imagen=None):
        # Primera operación: NLP
        intencion = self.procesar_texto(texto)
        resultado = {
            "consulta": texto,
            "intencion": intencion,
            "clasificacion_visual": None,
            "respuesta": ""
        }

        # Segunda operación: clasificación visual
        if imagen is not None:
            if self.requiere_analisis_visual(texto, intencion):
                prediccion = self.clasificador_visual.clasificar(
                    imagen
                )
                resultado["clasificacion_visual"] = prediccion
                categoria = prediccion["categoria"]
                puntuacion = prediccion["puntuacion"]

                # Tercera operación: interpretación
                if puntuacion >= 0.60:
                    resultado["respuesta"] = (
                        f"Se identificó una posible incidencia "
                        f"de tipo {categoria}, con una puntuación "
                        f"de {puntuacion:.2%}. "
                        f"El reporte requiere validación."
                    )
                else:
                    resultado["respuesta"] = (
                        "Se recibió la fotografía, pero el modelo "
                        "no pudo identificar el tipo de daño "
                        "con suficiente confianza. "
                        "Se recomienda revisión manual."
                    )
            else:
                resultado["respuesta"] = (
                    "Se recibió la consulta y la fotografía. "
                    "El clasificador visual disponible solamente "
                    "reconoce daños en pavimento."
                )
        else:
            resultado["respuesta"] = (
                f"Se identificó la intención: {intencion}. "
                "La consulta puede continuar mediante "
                "el componente conversacional."
            )
        return resultado


import os
import hmac
import logging
import tempfile
import time
import threading

from pathlib import Path

from flask import Flask, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from PIL import Image, UnidentifiedImageError

from inicializacion import inicializar_sistema


# ============================================================
# Configuración de la aplicación
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("chatbot_la_torre")


def crear_app(agente=None):

    app = Flask(__name__)

    # Limitar el tamaño total de la solicitud
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

    if agente is None:
        agente = inicializar_sistema()


    bloqueo_inferencia = threading.Lock()

    token_api = os.environ.get("API_TOKEN", "")

    if not token_api:
        raise RuntimeError(
            "API_TOKEN no configurado."
        )

    @app.before_request
    def verificar_autorizacion():

        token_recibido = request.headers.get(
            "Authorization", ""
        )

        autorizado = hmac.compare_digest(
            token_recibido.encode("utf-8"),
            ("Bearer " + token_api).encode("utf-8")
        )

        if not autorizado:

            return jsonify({
                "error": "Solicitud no autorizada."
            }), 401



    # ========================================================
    # Endpoint de disponibilidad
    # ========================================================

    @app.route("/health", methods=["GET"])
    def health():

        return jsonify({
            "estado": "operativo",
            "servicio": "Chatbot La Torre",
            "version": "1.0",
            "componentes": {
                "nlp": True,
                "vision": True,
                "agente": True
            }
        }), 200


    # ========================================================
    # Endpoint de procesamiento de consultas
    # ========================================================

    @app.route("/consulta", methods=["POST"])
    def consulta():

        inicio = time.perf_counter()
        ruta_temporal = None

        try:

            imagen = None

            # Consultas enviadas como JSON
            if request.is_json:

                datos = request.get_json(silent=True)

                if not isinstance(datos, dict):
                    return jsonify({
                        "error": "JSON inválido."
                    }), 400

                texto = datos.get("texto", "")

            # Consultas enviadas como formulario
            else:

                texto = request.form.get("texto", "")
                imagen = request.files.get("imagen")

            # Validación del texto
            if not isinstance(texto, str) or not texto.strip():

                return jsonify({
                    "error": "Debes proporcionar una consulta."
                }), 400

            texto = texto.strip()

            if len(texto) > 2000:

                return jsonify({
                    "error": "La consulta supera los 2000 caracteres."
                }), 400

            # Validación y almacenamiento temporal de imagen
            if imagen is not None and imagen.filename:

                try:

                    with Image.open(imagen.stream) as foto:

                        if foto.format not in ["JPEG", "PNG", "WEBP"]:

                            return jsonify({
                                "error": "Formato de imagen no permitido."
                            }), 400

                        if foto.width * foto.height > 25000000:

                            return jsonify({
                                "error": "La resolución de imagen es excesiva."
                            }), 400

                        foto.verify()

                    imagen.stream.seek(0)

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError,
                    Image.DecompressionBombError
                ):

                    return jsonify({
                        "error": "La imagen proporcionada no es válida."
                    }), 400

                with tempfile.NamedTemporaryFile(
                    suffix=".img",
                    delete=False
                ) as archivo:

                    ruta_temporal = Path(archivo.name)

                imagen.save(str(ruta_temporal))

            # Procesamiento mediante el agente existente
            with bloqueo_inferencia:

                resultado = agente.procesar_consulta(
                    texto=texto,
                    imagen=ruta_temporal
                )

            tiempo_ms = (
                time.perf_counter() - inicio
            ) * 1000

            resultado["tiempo_respuesta_ms"] = round(
                tiempo_ms, 2
            )

            logger.info(
                "Consulta procesada | regla=%s | visual=%s | tiempo=%.2f ms",
                resultado["agente"]["regla"],
                resultado["clasificacion_visual"] is not None,
                tiempo_ms
            )

            return jsonify(resultado), 200

        except RequestEntityTooLarge:

            raise

        except Exception:

            logger.exception("Error interno de procesamiento")

            return jsonify({
                "error": "Ocurrió un error al procesar la consulta."
            }), 500

        finally:

            # Eliminar fotografías temporales
            if ruta_temporal is not None:

                ruta_temporal.unlink(missing_ok=True)


    # ========================================================
    # Manejo de solicitudes demasiado grandes
    # ========================================================

    @app.errorhandler(413)
    def archivo_demasiado_grande(error):

        return jsonify({
            "error": "La solicitud supera el límite de 10 MB."
        }), 413


    return app


# ============================================================
# Inicio del servidor
# ============================================================

if __name__ == "__main__":

    app = crear_app()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )

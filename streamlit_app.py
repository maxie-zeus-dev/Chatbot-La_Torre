
import os
import requests
import streamlit as st


# ============================================================
# 1. Configuración de la aplicación
# ============================================================

st.set_page_config(
    page_title="Asistente Condominal La Torre",
    page_icon="🏘️",
    layout="centered"
)

# Configuración local o mediante secretos de Streamlit Cloud
url_api = os.getenv(
    "API_URL",
    "http://127.0.0.1:5000"
)
try:
    url_api = st.secrets.get("API_URL", url_api)
except FileNotFoundError:
    pass

url_api = url_api.rstrip("/")

token_api = os.getenv("API_TOKEN", "")

try:
    token_api = st.secrets.get(
        "API_TOKEN", token_api
    )
except FileNotFoundError:
    pass

cabeceras_api = {
    "Authorization": "Bearer " + token_api
}



# ============================================================
# 2. Comunicación con la API REST
# ============================================================

def verificar_servicio():
    try:
        respuesta = requests.get(
            f"{url_api}/health",
            headers=cabeceras_api,
            timeout=5
        )
        respuesta.raise_for_status()
        return respuesta.json().get("estado") == "operativo"
    except (requests.RequestException, ValueError):
        return False


def enviar_consulta(texto, imagen=None):
    try:
        if imagen is None:
            respuesta = requests.post(
                f"{url_api}/consulta",
                headers=cabeceras_api,
                json={"texto": texto},
                timeout=60
            )
        else:
            respuesta = requests.post(
                f"{url_api}/consulta",
                headers=cabeceras_api,
                data={"texto": texto},
                files={
                    "imagen": (
                        imagen.name,
                        imagen.getvalue(),
                        imagen.type
                    )
                },
                timeout=60
            )
        try:
            datos = respuesta.json()
        except ValueError:
            return {
                "error": (
                    "El servicio devolvió una respuesta "
                    "que no pudo interpretarse."
                )
            }
        if not isinstance(datos, dict):
            return {
                "error": "Formato de respuesta inesperado."
            }
        if not respuesta.ok:
            return {
                "error": datos.get(
                    "error",
                    "No fue posible procesar la consulta."
                )
            }
        if not isinstance(datos.get("respuesta"), str):
            return {
                "error": "La respuesta del servicio está incompleta."
            }
        return datos
    except requests.Timeout:
        return {
            "error": (
                "El servicio tardó demasiado en responder. "
                "Intenta nuevamente."
            )
        }
    except requests.ConnectionError:
        return {
            "error": (
                "No fue posible conectar con el asistente. "
                "Intenta nuevamente más tarde."
            )
        }
    except requests.RequestException:
        return {
            "error": (
                "Ocurrió un problema de comunicación "
                "con el servicio."
            )
        }


# ============================================================
# 3. Presentación de respuestas
# ============================================================

def mostrar_respuesta(datos):
    if "error" in datos:
        st.error(datos["error"])
        return
    st.markdown(datos["respuesta"])
    fuente = datos.get("fuente")
    if fuente:
        st.caption(f"Fuente: {fuente}")
    clasificacion = datos.get("clasificacion_visual")
    if clasificacion:
        st.markdown("**Resultado del análisis visual**")
        categoria = clasificacion.get(
            "categoria",
            "No determinada"
        )
        if categoria is None:
            categoria = "No determinada"
        puntuacion = clasificacion.get("puntuacion")
        st.write(
            "Posible daño:",
            categoria.replace("_", " ")
        )
        if isinstance(puntuacion, (int, float)):
            st.write(
                f"Puntuación del modelo: {puntuacion:.2%}"
            )
        st.caption(
            "La puntuación del modelo no garantiza "
            "la existencia ni la gravedad del daño."
        )
    if datos.get("requiere_validacion_humana"):
        st.warning(
            "Se requiere revisión humana. "
            "No se ha registrado un reporte oficial."
        )

    # Información técnica para monitoreo y demostración
    with st.expander("Detalles del procesamiento"):
        intencion = datos.get("intencion")
        agente = datos.get("agente") or {}
        st.write(
            "Intención:",
            intencion or "No determinada"
        )
        st.write(
            "Regla del agente:",
            agente.get("regla", "No disponible")
        )
        st.write(
            "Decisión:",
            agente.get("decision", "No disponible")
        )
        tiempo = datos.get("tiempo_respuesta_ms")
        if tiempo is not None:
            st.write(
                f"Tiempo de procesamiento API: {tiempo} ms"
            )


# ============================================================
# 4. Encabezado y disponibilidad
# ============================================================

st.title("🏘️ Asistente Condominal La Torre")
st.caption(
    "Consultas reglamentarias y orientación sobre incidencias"
)

servicio_disponible = verificar_servicio()
if servicio_disponible:
    st.success("Servicio disponible")
else:
    st.error(
        "El servicio no está disponible en este momento."
    )
    st.button("Reintentar conexión")


# ============================================================
# 5. Historial de conversación
# ============================================================

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

if "version_imagen" not in st.session_state:
    st.session_state.version_imagen = 0

with st.sidebar:
    st.header("Acerca del asistente")
    st.write(
        "Consulta horarios, reglamentos, cuotas, "
        "reservaciones, mascotas, construcción "
        "y vialidad."
    )
    st.info(
        "Para analizar una fotografía, describe "
        "una incidencia relacionada con el pavimento."
    )
    if st.button("Nueva conversación"):
        st.session_state.mensajes = []
        st.session_state.version_imagen += 1
        st.rerun()
    st.caption(
        "Prototipo académico desarrollado para "
        "la Maestría en Inteligencia Artificial."
    )
    st.warning(
        "No incluyas datos personales ni fotografías "
        "que permitan identificar a residentes."
    )


# Mensaje inicial
with st.chat_message("assistant"):
    st.markdown(
        "¡Bienvenido! Soy el asistente de La Torre. "
        "¿En qué puedo ayudarte?"
    )


# Recuperar el historial de la sesión
for mensaje in st.session_state.mensajes:

    with st.chat_message(mensaje["rol"]):
        if mensaje["rol"] == "user":
            st.markdown(mensaje["texto"])
            if mensaje.get("imagen"):
                st.caption(
                    "Fotografía adjunta: "
                    + mensaje["imagen"]
                )
        else:
            mostrar_respuesta(mensaje["datos"])


# ============================================================
# 6. Entrada de texto y fotografía
# ============================================================

imagen = st.file_uploader(
    "Adjuntar fotografía (opcional)",
    type=["jpg", "jpeg", "png", "webp"],
    key=f"imagen_{st.session_state.version_imagen}",
    disabled=not servicio_disponible,
    help="Utiliza imágenes de pavimento de hasta 9 MB."
)
imagen_valida = True

if imagen is not None:
    if imagen.size > 9 * 1024 * 1024:
        st.error(
            "La fotografía supera el tamaño permitido."
        )
        imagen_valida = False
    else:
        try:
            st.image(
                imagen,
                caption="Fotografía seleccionada",
                width=240
            )
        except Exception:
            st.error("No fue posible visualizar la imagen.")
            imagen_valida = False

texto = st.chat_input(
    "Escribe tu consulta...",
    max_chars=2000,
    disabled=(
        not servicio_disponible
        or not imagen_valida
    )
)

# ============================================================
# 7. Procesamiento de la consulta
# ============================================================

if texto:
    texto = texto.strip()
    if not texto:
        st.warning("Debes escribir una consulta.")
    else:
        st.session_state.mensajes.append({
            "rol": "user",
            "texto": texto,
            "imagen": imagen.name if imagen else None
        })
        with st.chat_message("user"):
            st.markdown(texto)
            if imagen:
                st.caption(
                    f"Fotografía adjunta: {imagen.name}"
                )
        with st.chat_message("assistant"):
            with st.spinner("Procesando tu consulta..."):
                resultado = enviar_consulta(
                    texto,
                    imagen
                )
            mostrar_respuesta(resultado)
        st.session_state.mensajes.append({
            "rol": "assistant",
            "datos": resultado
        })

        # Evitar reutilizar accidentalmente la fotografía
        st.session_state.version_imagen += 1
        st.rerun()


st.divider()
st.caption(
    "Este asistente proporciona orientación informativa. "
    "No sustituye a la administración ni registra "
    "incidencias oficiales."
)


import os
import requests
import streamlit as st
import time

st.title("Diagnóstico temporal de conexión")

url_api = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "")
).strip().rstrip("/")

token_api = st.secrets.get(
    "API_TOKEN",
    os.getenv("API_TOKEN", "")
)

st.write("URL configurada:", url_api)
st.write("Token configurado:", bool(token_api))
st.write("Longitud del token:", len(token_api))

if st.button("Verificar conexión"):

    inicio = time.perf_counter()

    try:
        respuesta = requests.get(
            f"{url_api}/health",
            headers={
                "Authorization": "Bearer " + token_api
            },
            timeout=30
        )

        st.write("Código HTTP:", respuesta.status_code)
        st.write(
            "Tiempo de respuesta:",
            round(time.perf_counter() - inicio, 2),
            "segundos"
        )

        if respuesta.status_code == 200:
            st.json(respuesta.json())
        else:
            st.error(
                f"Respuesta HTTP {respuesta.status_code}"
            )

    except requests.exceptions.SSLError:
        st.error("Error de certificado SSL")

    except requests.exceptions.Timeout:
        st.error("Tiempo de conexión agotado")

    except requests.exceptions.ConnectionError:
        st.error("Error de conexión con el servidor")

    except Exception as error:
        st.error(type(error).__name__)

# Asistente Condominal La Torre

Proyecto final de la Maestría en Inteligencia Artificial.

## Descripción

Aplicación web inteligente para consultas reglamentarias
y orientación sobre incidencias condominales.

## Arquitectura

- Interfaz web: Streamlit.
- Servicios de inferencia: API REST Flask.
- NLP: TF-IDF y LinearSVC.
- Visión por computadora: EfficientNetB0.
- Coordinación: agente inteligente reactivo basado en reglas.

## Despliegue

La interfaz se aloja en Streamlit Community Cloud.

La API REST y los modelos se ejecutan en Google Colab,
con comunicación mediante Cloudflare Tunnel.

## Limitaciones

Prototipo académico de orientación informativa.

No sustituye a la administración del condominio,
no registra incidencias oficiales y requiere revisión
humana de las clasificaciones visuales.

No se deben proporcionar datos personales ni imágenes
que permitan identificar residentes.

## Estado

Aplicación validada funcionalmente en Google Colab.
Despliegue en Streamlit Community Cloud en preparación.

Las instrucciones definitivas de instalación y recuperación
se incorporarán al concluir la validación del despliegue.

# VoxBridge AI

**Tu voz, sin fronteras.**

VoxBridge AI es una aplicación de traducción de voz del inglés al español mediante modelos de inteligencia artificial de Hugging Face y una interfaz desarrollada con Gradio.

## Funcionalidades

- Grabación y subida de archivos de audio.
- Transcripción automática de voz en inglés.
- Traducción de texto al español.
- Generación de voz en español.
- Análisis de sentimientos.
- Comparación entre modelos de reconocimiento de voz.
- Medición de tiempos de inferencia.
- Procesamiento local con aceleración mediante CUDA.

## Modelos utilizados

| Tarea | Modelo |
|---|---|
| Reconocimiento de voz | openai/whisper-large-v3-turbo |
| Reconocimiento de voz | openai/whisper-small |
| Traducción | Helsinki-NLP/opus-mt-en-es |
| Síntesis de voz | facebook/mms-tts-spa |
| Análisis de sentimientos | pysentimiento/robertuito-sentiment-analysis |

## Flujo de procesamiento

Audio en inglés → Transcripción → Traducción al español → Síntesis de voz y análisis de sentimientos.

## Tecnologías

- Python
- Gradio
- Hugging Face Transformers
- PyTorch
- CUDA
- HTML y CSS

## Instalación

Instalar las dependencias:

`pip install -U pip`
`pip install -r requisitos.txt`

## Activar el entorno en VSCode:

`Ctrl + Shift + P`
`Python: Select Interpreter`
`base`
`conda activate`

## Contexto académico

Proyecto desarrollado para la Práctica II: Hugging Face, del módulo de Programación de Inteligencia Artificial del Curso de Especialización en Inteligencia Artificial y Big Data.
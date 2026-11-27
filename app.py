
import gradio as gr
import torch
import time

from asr import transcribirAudio
from traductor import traducirTexto
from tts import generarAudio
from sentimientos import analizarSentimiento

def medirTiempo(funcion, *argumentos):

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    inicio = time.perf_counter()

    resultado = funcion(*argumentos)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    duracion = time.perf_counter() - inicio

    return resultado, duracion

def procesarAudio(audio, modelo, analizar):

    if audio is None:
        raise gr.Error("Introduce un audio en inglés.")

    ingles, tiempoASR = medirTiempo(
        transcribirAudio, audio, modelo
    )

    if not ingles.strip():
        raise gr.Error("No se ha reconocido ningún texto.")

    espanol, tiempoTR = medirTiempo(
        traducirTexto, ingles
    )

    voz, tiempoTTS = medirTiempo(
        generarAudio, espanol
    )

    sentimientos = {}
    tiempoSENT = 0

    if analizar:
        sentimientos, tiempoSENT = medirTiempo(
            analizarSentimiento, espanol
        )

    total = tiempoASR + tiempoTR + tiempoTTS + tiempoSENT

    tiempos = f"""
### Rendimiento

- Transcripción: {tiempoASR:.3f} s
- Traducción: {tiempoTR:.3f} s
- Síntesis de voz: {tiempoTTS:.3f} s
- Sentimientos: {tiempoSENT:.3f} s

**Tiempo total: {total:.3f} segundos**
"""
    
    return ingles, espanol, voz, sentimientos, tiempos

with open("estilos.css", "r", encoding="utf-8") as archivo:
    css = archivo.read()

tema = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate"
).set(
    body_background_fill="#0b1120",
    body_background_fill_dark="#0b1120",
    body_text_color="#f1f5f9",
    body_text_color_dark="#f1f5f9",
    block_background_fill="#111c30",
    block_background_fill_dark="#111c30",
    block_label_text_color="#cbd5e1",
    block_label_text_color_dark="#cbd5e1",
    input_background_fill="#1e293b",
    input_background_fill_dark="#1e293b",
    input_border_color="#334155",
    input_border_color_dark="#334155"
)

with gr.Blocks(title="VoxBridge AI") as demo:

    gr.HTML("""
        <div class="cabecera">

            <h1>Vox<span>Bridge</span> AI</h1>

            <p>Tu voz, sin fronteras.</p>

            <div class="idiomas">
                <div class="idioma">🇬🇧 English</div>
                <div class="flecha">→</div>
                <div class="idioma">🇪🇸 Español</div>
            </div>

            <div class="privacidad">
                Procesamiento local y privado
            </div>

        </div>
    """)

    with gr.Row():

        with gr.Column(elem_classes=["panel"]):

            gr.HTML("""
                <div class="titulo-panel">
                    Audio original
                </div>
            """)

            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Graba o sube un audio en inglés"
            )

            modelo = gr.Dropdown(
                choices=[
                    "Whisper Large V3 Turbo",
                    "Whisper Small"
                ],
                value="Whisper Large V3 Turbo",
                label="Modelo de reconocimiento"
            )

            analizar = gr.Checkbox(
                label="Analizar sentimientos",
                value=True
            )

            with gr.Row():

                limpiar = gr.Button(
                    "Limpiar",
                    elem_id="btn-limpiar"
                )

                enviar = gr.Button(
                    "Traducir audio",
                    variant="primary",
                    elem_id="btn-traducir"
                )

            tiempos = gr.Markdown(
                value="### Rendimiento\nLos tiempos aparecerán aquí.",
                elem_id="rendimiento"
            )

        with gr.Column(elem_classes=["panel"]):

            gr.HTML("""
                <div class="titulo-panel">
                    Resultados
                </div>
            """)

            ingles = gr.Textbox(
                label="Transcripción en inglés",
                lines=4,
                interactive=False
            )

            espanol = gr.Textbox(
                label="Traducción al español",
                lines=4,
                interactive=False
            )

            voz = gr.Audio(
                label="Audio traducido",
                interactive=False
            )

            sentimientos = gr.Label(
                label="Análisis de sentimientos",
                num_top_classes=3
            )

    enviar.click(
        fn=procesarAudio,
        inputs=[audio, modelo, analizar],
        outputs=[
            ingles,
            espanol,
            voz,
            sentimientos,
            tiempos
        ]
    )

    limpiar.click(
        fn=lambda: (
            None, "", "", None, {},
            "### Rendimiento\nLos tiempos aparecerán aquí."
        ),
        inputs=[],
        outputs=[
            audio,
            ingles,
            espanol,
            voz,
            sentimientos,
            tiempos
        ]
    )

    gr.HTML("""
        <div class="pie">

            <strong>VoxBridge AI</strong>

            <p>Hugging Face · Gradio · PyTorch</p>

            <p>
                Proyecto académico |
                Inteligencia Artificial y Big Data
            </p>

        </div>
    """)

demo.launch(
    theme=tema,
    css=css
)
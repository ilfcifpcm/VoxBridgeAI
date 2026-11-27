import torch
from transformers import pipeline

dispositivo = 0 if torch.cuda.is_available() else -1

reconocedorTurbo = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3-turbo",
    device=dispositivo,
    dtype=torch.float16 if dispositivo == 0 else torch.float32,
    chunk_length_s=30
)

reconocedorSmall = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    device=dispositivo,
    dtype=torch.float16 if dispositivo == 0 else torch.float32,
    chunk_length_s=30
)

def transcribirAudio(audio, modelo):

    if modelo == "Whisper Large V3 Turbo":
        reconocedor = reconocedorTurbo
    else:
        reconocedor = reconocedorSmall

    resultado = reconocedor(
        audio,
        generate_kwargs={
            "language": "en",
            "task": "transcribe"
        }
    )

    return resultado["text"].strip()
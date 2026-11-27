import torch
from transformers import pipeline

dispositivo = 0 if torch.cuda.is_available() else -1

generadorVoz = pipeline(
    "text-to-speech",
    model="facebook/mms-tts-spa",
    device=dispositivo
)

def generarAudio(texto):

    if not texto.strip():
        return None

    resultado = generadorVoz(texto)

    return (
        resultado["sampling_rate"],
        resultado["audio"].squeeze()
    )
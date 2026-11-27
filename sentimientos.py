import torch
from transformers import pipeline

dispositivo = 0 if torch.cuda.is_available() else -1

analizador = pipeline(
    "sentiment-analysis",
    model="pysentimiento/robertuito-sentiment-analysis",
    device=dispositivo
)

def analizarSentimiento(texto):

    if not texto.strip():
        return {}

    resultados = analizador(
        texto,
        top_k=None,
        truncation=True
    )

    etiquetas = {
        "POS": "Positivo",
        "NEG": "Negativo",
        "NEU": "Neutro"
    }

    sentimientos = {}

    for resultado in resultados:
        etiqueta = etiquetas[resultado["label"]]
        sentimientos[etiqueta] = resultado["score"]

    return sentimientos
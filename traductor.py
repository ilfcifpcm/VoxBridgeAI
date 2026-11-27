import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

nombreModelo = "Helsinki-NLP/opus-mt-en-es"

tokenizador = AutoTokenizer.from_pretrained(nombreModelo)

traductor = AutoModelForSeq2SeqLM.from_pretrained(
    nombreModelo
).to(dispositivo)

traductor.eval()

def traducirTexto(texto):

    if not texto.strip():
        return ""

    entrada = tokenizador(
        texto,
        return_tensors="pt"
    ).to(dispositivo)

    with torch.inference_mode():
        resultado = traductor.generate(
            **entrada,
            max_new_tokens=512
        )

    traduccion = tokenizador.decode(
        resultado[0],
        skip_special_tokens=True
    )

    return traduccion
#!/usr/bin/env python3
"""
fine_tune_mistral_api.py
Fine-tune un modelo Mistral usando la API de Mistral.
"""

import requests
import json

API_KEY = "kdCMboOMBRoS6jhzVsy1NmX3y8mrb0eR"
BASE_MODEL = "mistralai/mistral-7b-instruct"
DATASET_FILE = "train.jsonl"
EPOCHS = 3
LEARNING_RATE = 0.0002

# Subir dataset
with open(DATASET_FILE, "rb") as f:
    files = {"file": f}
    headers = {"Authorization": f"Bearer {API_KEY}"}
    r = requests.post("https://api.mistral.ai/v1/fine-tunes/datasets", headers=headers, files=files)
    r.raise_for_status()
    dataset_id = r.json()["id"]
    print("Dataset subido:", dataset_id)

# Iniciar fine-tune
data = {
    "model": BASE_MODEL,
    "dataset_id": dataset_id,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE
}
r = requests.post("https://api.mistral.ai/v1/fine-tunes", headers={"Authorization": f"Bearer {API_KEY}"}, json=data)
r.raise_for_status()
fine_tune_id = r.json()["id"]
print("Fine-tune iniciado:", fine_tune_id)

# Revisar estado del fine-tune
r = requests.get(f"https://api.mistral.ai/v1/fine-tunes/{fine_tune_id}", headers={"Authorization": f"Bearer {API_KEY}"})
r.raise_for_status()
print("Estado actual del fine-tune:", r.json())

# Usar el modelo fine-tuneado
prompt = "Traduce 'hello' al español."
r = requests.post(f"https://api.mistral.ai/v1/fine-tunes/{fine_tune_id}/completions",
                  headers={"Authorization": f"Bearer {API_KEY}"},
                  json={"prompt": prompt, "max_tokens": 50})
r.raise_for_status()
print("Respuesta del modelo:", r.json()["text"])

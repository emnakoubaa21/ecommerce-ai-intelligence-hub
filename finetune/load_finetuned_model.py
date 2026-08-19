"""
Charge le modèle de base Mistral-7B + l'adaptateur LoRA fine-tuné, pour tester
ou utiliser le modèle spécialisé e-commerce.

ATTENTION : nécessite un GPU avec plusieurs Go de VRAM (même en 4-bit). Ne
tournera pas de façon fluide sur un ordinateur portable sans carte graphique
dédiée. Pensé pour être exécuté sur Kaggle/Colab ou une machine avec GPU.

Usage: python load_finetuned_model.py "Ta question ici"
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER_DIR = "mistral-ecommerce-lora-final"  # dossier décompressé, directement dans finetune/

SYSTEM_PROMPT = (
    "Tu es un assistant e-commerce. Réponds aux questions des clients de façon "
    "claire et précise, en te basant uniquement sur les informations du produit."
)


def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},
    )

    # Applique l'adaptateur LoRA par-dessus le modèle de base -- c'est ça qui
    # transforme le Mistral générique en version spécialisée e-commerce.
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    return model, tokenizer


def ask(model, tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(inputs, max_new_tokens=150, temperature=0.7, do_sample=True)

    return tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Quel est le prix d'un smartphone Samsung avec 8 Go de RAM ?"

    print("Chargement du modèle (peut prendre 1-2 minutes)...")
    model, tokenizer = load_model()

    print(f"\nQuestion : {question}")
    print(f"Réponse : {ask(model, tokenizer, question)}")

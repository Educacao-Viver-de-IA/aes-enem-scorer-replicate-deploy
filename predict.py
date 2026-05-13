"""
AES ENEM Scorer — Replicate predictor.

Carrega 5 modelos BERTimbau-large fine-tunados para classificação ordinal das
5 competências da redação ENEM (kamel-usp/aes_enem_models-sourceB-ordinal-large-{C1..C5}).
Cada modelo retorna logits sobre 6 classes (0/40/80/120/160/200).

Input: texto da redação (português).
Output: notas por competência + nota total (0 a 1000).
"""
import json
import os
import time

# CRITICAL: setar offline ANTES de importar transformers — evita lookup na HF Hub durante setup.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from cog import BasePredictor, Input
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Os 5 modelos do kamel-usp não incluem tokenizer/vocab — usam o tokenizer do BERTimbau base.
TOKENIZER_PATH = "/src/weights/bert-large-portuguese-cased"

COMPETENCIES = {
    "C1": "/src/weights/aes_enem_models-sourceB-ordinal-large-C1",
    "C2": "/src/weights/aes_enem_models-sourceB-ordinal-large-C2",
    "C3": "/src/weights/aes_enem_models-sourceB-ordinal-large-C3",
    "C4": "/src/weights/aes_enem_models-sourceB-ordinal-large-C4",
    "C5": "/src/weights/aes_enem_models-sourceB-ordinal-large-C5",
}

# Modelo emite 6 classes; mapping pra notas reais do ENEM.
SCORES = [0, 40, 80, 120, 160, 200]

# Descrição oficial de cada competência (pro output ser auto-explicativo).
COMPETENCY_DESCRIPTIONS = {
    "C1": "Demonstrar domínio da norma culta da língua escrita",
    "C2": "Compreender a proposta e aplicar conceitos das várias áreas de conhecimento",
    "C3": "Selecionar, relacionar, organizar e interpretar informações em defesa de um ponto de vista",
    "C4": "Demonstrar conhecimento dos mecanismos linguísticos para construção da argumentação",
    "C5": "Elaborar proposta de intervenção respeitando os direitos humanos",
}


class Predictor(BasePredictor):
    def setup(self):
        t0 = time.time()
        print(f"[setup] cuda: {torch.cuda.is_available()} | devices: {torch.cuda.device_count()}", flush=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            print(f"[setup] TOKENIZER_PATH={TOKENIZER_PATH}", flush=True)
            print(f"[setup] tokenizer dir: {sorted(os.listdir(TOKENIZER_PATH))[:15]}", flush=True)
        except Exception as e:
            print(f"[setup] cannot list tokenizer dir: {e}", flush=True)

        print(f"[setup] loading tokenizer... (t={time.time()-t0:.1f}s)", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_PATH, local_files_only=True
        )

        self.models = {}
        for comp, path in COMPETENCIES.items():
            print(f"[setup] loading {comp} from {path}... (t={time.time()-t0:.1f}s)", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True, torch_dtype=torch.float32
            )
            model.eval()
            model.to(self.device)
            self.models[comp] = model
        print(f"[setup] DONE (t={time.time()-t0:.1f}s) | 5 modelos carregados", flush=True)

    def predict(
        self,
        text: str = Input(
            description="Texto da redação ENEM (português). Será truncado em 512 tokens (≈ 2000-3000 chars).",
        ),
        return_probs: bool = Input(
            description="Se true, inclui distribuição de probabilidade por classe pra cada competência.",
            default=False,
        ),
    ) -> str:
        if not text or not text.strip():
            return json.dumps({"error": "Texto vazio. Forneça a redação."})

        t0 = time.time()
        # Tokeniza UMA vez — todos os 5 modelos compartilham o tokenizer
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=512,
            padding=False,
            return_tensors="pt",
        ).to(self.device)

        per_competency = {}
        probs_per_competency = {}

        with torch.inference_mode():
            for comp, model in self.models.items():
                logits = model(**encoded).logits[0]  # shape [6]
                probs = torch.softmax(logits, dim=-1)
                pred_class = int(probs.argmax().item())
                pred_score = SCORES[pred_class]

                per_competency[comp] = {
                    "score": pred_score,
                    "score_class_idx": pred_class,
                    "description": COMPETENCY_DESCRIPTIONS[comp],
                }
                if return_probs:
                    probs_per_competency[comp] = [round(p, 6) for p in probs.tolist()]

        total = sum(per_competency[c]["score"] for c in COMPETENCIES.keys())
        result = {
            "scores": {c: per_competency[c]["score"] for c in COMPETENCIES.keys()},
            "total_0_a_1000": total,
            "scale": {
                "per_competency": "0 / 40 / 80 / 120 / 160 / 200",
                "total": "0 a 1000 (soma das 5 competências)",
            },
            "details": per_competency,
            "input_stats": {
                "chars": len(text),
                "tokens_used": int(encoded["input_ids"].shape[1]),
                "tokens_truncated": int(encoded["input_ids"].shape[1]) >= 512,
            },
            "predict_time_s": round(time.time() - t0, 3),
        }
        if return_probs:
            result["probabilities"] = probs_per_competency

        return json.dumps(result, ensure_ascii=False)

# AES ENEM Scorer

Avaliador automático das **5 competências da redação do ENEM** usando 5 modelos BERTimbau-large fine-tunados (kamel-usp/aes_enem_models-sourceB-ordinal-large-{C1..C5}), agrupados em um único endpoint no Replicate.

## Modelo no Replicate

`csviverdeia/aes-enem-scorer` — uma chamada retorna as 5 notas + total.

## Input/Output

### Input
```json
{
  "text": "Texto integral da redação ENEM (português, até 512 tokens ≈ 2000-3000 chars)",
  "return_probs": false
}
```

### Output (sucesso)
```json
{
  "scores": { "C1": 160, "C2": 200, "C3": 120, "C4": 160, "C5": 80 },
  "total_0_a_1000": 720,
  "scale": {
    "per_competency": "0 / 40 / 80 / 120 / 160 / 200",
    "total": "0 a 1000 (soma das 5 competências)"
  },
  "details": {
    "C1": { "score": 160, "score_class_idx": 4, "description": "Demonstrar domínio da norma culta..." },
    ...
  },
  "input_stats": {
    "chars": 2347,
    "tokens_used": 503,
    "tokens_truncated": false
  },
  "predict_time_s": 0.42
}
```

## Competências (do INEP/MEC)

| | Competência |
|---|---|
| **C1** | Demonstrar domínio da norma culta da língua escrita |
| **C2** | Compreender a proposta de redação e aplicar conceitos das várias áreas de conhecimento |
| **C3** | Selecionar, relacionar, organizar e interpretar informações em defesa de um ponto de vista |
| **C4** | Demonstrar conhecimento dos mecanismos linguísticos para construção da argumentação |
| **C5** | Elaborar proposta de intervenção respeitando os direitos humanos |

## Uso via API (Replicate)

```python
import replicate

output = replicate.run(
    "csviverdeia/aes-enem-scorer:<VERSION_ID>",
    input={
        "text": "...sua redação aqui...",
        "return_probs": False,
    }
)
print(output)  # JSON string
```

## Arquitetura técnica

- **Base**: `neuralmind/bert-large-portuguese-cased` (BERTimbau-large, 335M params)
- **Fine-tune**: kamel-usp ordinal classification, 6 classes por competência (notas 0/40/80/120/160/200)
- **5 modelos**: ~1.3 GB cada (safetensors)
- **Tokenizer**: compartilhado entre os 5
- **Hardware Replicate**: T4 16GB (cabe os 5 modelos ~7GB de VRAM)
- **Cold start**: ~3-5 min (pull image + load 5 BERTs)
- **Inferência**: ~0.3-0.5s (5 forward passes em sequência, batch=1)

## Custo

- Modelo no T4 ≈ $0.0002/s. Cada predição ~0.5s + cold start amortizado.
- Por chamada: ~$0.01 quando warm, ~$0.50 quando cold.

## Limitações

- **Treinado em redações ENEM brasileiras** — não generalize pra outros tipos de redação
- **Texto trunca em 512 tokens** (~2-3 mil chars). Redações maiores perdem contexto final
- **Modelo ordinal**: pode haver erro de classificação em casos limite (e.g., 160 vs 200)

## Manutenção

1. Edite `cog.yaml` ou `predict.py`
2. Commit → push (workflow dispara automático)
3. Monitor em https://github.com/Educacao-Viver-de-IA/aes-enem-scorer-replicate-deploy/actions

## Créditos

- Modelos: [kamel-usp](https://huggingface.co/kamel-usp) (Kamel et al., USP)
- Tokenizer base: [neuralmind/bert-large-portuguese-cased](https://huggingface.co/neuralmind/bert-large-portuguese-cased)
- Plataforma: [Replicate](https://replicate.com)

"""
MiniGPT-Teresina API (FastAPI).

Cada resposta vem do Transformer treinado (minigpt_teresina.pt): o roteiro é sorteado pelo
softmax, e as probabilidades do campo "top5" são as probabilidades reais do modelo naquele passo.

Rodar:   uvicorn api:app --host 0.0.0.0 --port 8000
Docs:    http://localhost:8000/docs
"""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from inferencia import (
    interpretar_prompt, gerar_roteiro_completo, descrever, validar_roteiro,
    carregar_modelo, n_parametros, nome_token, MIN_PARADAS, MAX_PARADAS,
)
from roteiros_teresina_pipeline import VOCAB_SIZE

app = FastAPI(title="MiniGPT-Teresina API", version="2.0")
PASTA = os.path.dirname(os.path.abspath(__file__))


class PedidoRoteiro(BaseModel):
    prompt: str = Field(min_length=3, max_length=500, description="Descrição do passeio em texto livre")
    temperatura: float = Field(0.6, ge=0.1, le=2.0, description="Temperatura τ do softmax")
    semente: int | None = Field(None, description="Semente opcional para resultado reprodutível")


@app.get("/health")
def health():
    modelo = carregar_modelo()
    return {"status": "ok", "modelo": "MiniGPT-Teresina", "parametros": n_parametros(modelo),
            "vocab_size": VOCAB_SIZE, "paradas_min_max": [MIN_PARADAS, MAX_PARADAS]}


@app.get("/")
def home():
    pagina = os.path.join(PASTA, "static", "index.html")
    if os.path.exists(pagina):
        return FileResponse(pagina)
    return {"mensagem": "MiniGPT-Teresina API. Veja /docs e use POST /gerar."}


@app.post("/gerar")
def gerar(pedido: PedidoRoteiro):
    ctx = interpretar_prompt(pedido.prompt)
    res = gerar_roteiro_completo(ctx, pedido.temperatura, semente=pedido.semente)
    if res is None:
        raise HTTPException(
            status_code=422,
            detail="O catálogo não tem roteiro possível para essas condições. "
                   "Aumente o orçamento ou mude a região ou o turno.")

    paradas = descrever(res["ids"])
    custo = float(sum(p["custo"] for p in paradas))
    passos = [{"passo": i + 1, "escolhido": nome_token(p["escolhido"]),
               "prob": round(100 * p["prob_escolhido"], 1),
               "top5": [{"nome": nome_token(t), "prob": round(100 * pr, 1)} for t, pr in p["top5"]]}
              for i, p in enumerate(res["passos"])]
    return {
        "paradas": paradas,
        "custo_total": custo,
        "custo_total_reais": custo,
        "orcamento_max": ctx["orcamento_valor"],
        "contexto": {k: ctx[k] for k in ("regiao", "orc_tok", "turno", "pref")},
        "suposicoes": ctx["suposto"] + ctx["avisos"],
        "tokens": res["tokens"],
        "top5": passos[0]["top5"] if passos else [],
        "passos": passos,
        "regras": validar_roteiro(ctx, res["ids"]),
        "completo": res["completo"],
        "tentativas": res["tentativas"],
        "tempo_ms": res["tempo_ms"],
    }


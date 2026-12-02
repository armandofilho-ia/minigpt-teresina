"""
Núcleo de inferência do MiniGPT-Teresina, compartilhado pela API (FastAPI) e pelo app (Streamlit).

Tudo o que a API e o app mostram vem DESTE modelo treinado: os logits, as probabilidades do
softmax, o roteiro sorteado. Nada é escrito à mão.

Garantias de regra (hard constraints) aplicadas ANTES do softmax, no nível do token:
    logit(lugar inválido) = -infinito   ->   exp(-infinito) = 0   ->   probabilidade zero
Um lugar é inválido quando: já foi escolhido, está fora da região, não combina com o turno
ou custa mais do que o orçamento que sobra. Por isso o custo total NUNCA passa do orçamento
informado (100% por construção, e não por poda no final).
"""
import os
import time

import torch
import torch.nn.functional as F

from roteiros_teresina_pipeline import (
    MiniGPT_Teresina, VOCAB_SIZE, token_to_idx, idx_to_token, catalogo,
    turno_compativel, bucket_orcamento, EOS_IDX,
)
from interpretador import interpretar

PASTA = os.path.dirname(os.path.abspath(__file__))
CAMINHO_MODELO = os.environ.get("MODELO_PATH", os.path.join(PASTA, "minigpt_teresina.pt"))
MIN_PARADAS, MAX_PARADAS = 3, 5

_modelo = None


def carregar_modelo(caminho=None):
    """Carrega o checkpoint uma única vez. A arquitetura é lida do próprio arquivo de pesos."""
    global _modelo
    if _modelo is None:
        estado = torch.load(caminho or CAMINHO_MODELO, map_location="cpu", weights_only=True)
        d_model = estado["token_embedding.weight"].shape[1]
        n_layers = len({k.split(".")[1] for k in estado if k.startswith("blocks.")})
        d_ff = estado["blocks.0.ffn.0.weight"].shape[0]
        modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=d_model, n_heads=4,
                                  n_layers=n_layers, d_ff=d_ff, max_len=12)
        modelo.load_state_dict(estado)
        modelo.eval()
        _modelo = modelo
    return _modelo


def n_parametros(modelo=None):
    return sum(p.numel() for p in (modelo or carregar_modelo()).parameters())


# -----------------------------------------------------------------------------
# Texto livre -> contexto (região, orçamento, turno, preferência)
# -----------------------------------------------------------------------------
def interpretar_prompt(texto: str) -> dict:
    """Interpretador de palavras-chave (NÃO é a rede neural). Devolve também as suposições feitas."""
    c = interpretar(texto, catalogo)
    orc_tok, _ = bucket_orcamento(c["orcamento"])
    return {"regiao": c["regiao"], "orcamento_valor": float(c["orcamento"]), "orc_tok": orc_tok,
            "turno": c["turno"], "pref": c["pref"], "suposto": c["suposto"], "avisos": c["avisos"]}


def montar_contexto(regiao, orcamento_valor, turno, pref) -> dict:
    orc_tok, _ = bucket_orcamento(float(orcamento_valor))
    return {"regiao": regiao, "orcamento_valor": float(orcamento_valor), "orc_tok": orc_tok,
            "turno": turno, "pref": pref, "suposto": [], "avisos": []}


# -----------------------------------------------------------------------------
# Geração
# -----------------------------------------------------------------------------
def nome_token(token: str) -> str:
    return catalogo[int(token[5:8])]["NOME"] if token.startswith("<LOC_") else token


@torch.no_grad()
def _gerar_uma_vez(ctx, temperatura, modelo, gerador):
    prompt = ["<BOS>", f"<REG_{ctx['regiao']}>", ctx["orc_tok"], f"<TURNO_{ctx['turno']}>", f"<PREF_{ctx['pref']}>"]
    idx = [token_to_idx[t] for t in prompt]
    ids, restante, passos = [], float(ctx["orcamento_valor"]), []
    for _ in range(MAX_PARADAS + 1):
        x = torch.tensor([idx[-modelo.max_len:]], dtype=torch.long)
        logits, _ = modelo(x)
        z = logits[0, -1] / temperatura                       # logits escalonados pela temperatura

        valido = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
        if len(ids) < MAX_PARADAS:
            for lid, p in catalogo.items():
                if (lid in ids or p["REGIÃO"] != ctx["regiao"] or p["CUSTO_REAIS"] > restante + 1e-9
                        or not turno_compativel(p["TURNO"], ctx["turno"])):
                    continue
                valido[token_to_idx[f"<LOC_{lid:03d}>"]] = True
        # só pode terminar com 3+ paradas (ou antes, se não houver mais nenhuma opção válida)
        valido[EOS_IDX] = len(ids) >= MIN_PARADAS or len(ids) >= MAX_PARADAS or (len(ids) >= 1 and not valido.any())
        if not valido.any():
            return None
        z = z.masked_fill(~valido, float("-inf"))              # máscara ANTES do softmax
        probs = F.softmax(z, dim=-1)
        prox = int(torch.multinomial(probs, 1, generator=gerador))
        k = min(5, int((probs > 0).sum()))
        top = torch.topk(probs, k)
        passos.append({"escolhido": idx_to_token[prox], "prob_escolhido": float(probs[prox]),
                       "n_validos": int(valido.sum()),
                       "top5": [(idx_to_token[int(i)], float(p)) for p, i in zip(top.values, top.indices)]})
        idx.append(prox)
        if prox == EOS_IDX:
            break
        lid = int(idx_to_token[prox][5:8])
        ids.append(lid)
        restante -= catalogo[lid]["CUSTO_REAIS"]
    if not ids:
        return None
    return {"ids": ids, "tokens": [idx_to_token[i] for i in idx], "passos": passos}


def gerar_roteiro_completo(ctx: dict, temperatura: float = 0.6, tentativas: int = 12, semente=None):
    """Gera um roteiro; repete se vier curto. Devolve None se o catálogo não permitir nenhum."""
    modelo = carregar_modelo()
    gerador = torch.Generator().manual_seed(semente) if semente is not None else None
    t0 = time.perf_counter()
    melhor, usadas = None, 0
    for usadas in range(1, tentativas + 1):
        r = _gerar_uma_vez(ctx, max(temperatura, 0.1), modelo, gerador)
        if r is not None and (melhor is None or len(r["ids"]) > len(melhor["ids"])):
            melhor = r
        if melhor is not None and len(melhor["ids"]) >= MIN_PARADAS:
            break
    if melhor is None:
        return None
    melhor["tentativas"] = usadas
    melhor["completo"] = len(melhor["ids"]) >= MIN_PARADAS
    melhor["tempo_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    return melhor


def descrever(ids):
    return [{"nome": catalogo[i]["NOME"], "custo": float(catalogo[i]["CUSTO_REAIS"]),
             "duracao_min": int(catalogo[i]["DURACAO_MIN"]), "regiao": catalogo[i]["REGIÃO"],
             "categoria": catalogo[i]["CATEGORIA"]} for i in ids]


def validar_roteiro(ctx: dict, ids) -> dict:
    """Confere as regras de forma independente da geração."""
    ps = [catalogo[i] for i in ids]
    r = {
        "3 a 5 paradas": MIN_PARADAS <= len(ids) <= MAX_PARADAS,
        "sem lugar repetido": len(set(ids)) == len(ids),
        "dentro do orçamento": sum(p["CUSTO_REAIS"] for p in ps) <= ctx["orcamento_valor"] + 1e-9,
        "região respeitada": all(p["REGIÃO"] == ctx["regiao"] for p in ps),
        "compatível com o turno": all(turno_compativel(p["TURNO"], ctx["turno"]) for p in ps),
    }
    r["ok"] = all(r.values())
    return r


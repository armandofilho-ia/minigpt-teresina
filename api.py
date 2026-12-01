import os
import re
import unicodedata
from typing import Optional
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from roteiros_teresina_pipeline import (
    MiniGPT_Teresina, VOCAB_SIZE, catalogo, formatar_token
)

app = FastAPI(
    title="MiniGPT-Teresina API",
    description="API de inferência generativa para roteiros turísticos personalizados em Teresina (PI).",
    version="1.1.0"
)

MODEL_PATH = "minigpt_teresina.pt"
model: Optional[MiniGPT_Teresina] = None


def carregar_modelo() -> MiniGPT_Teresina:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Checkpoint '{MODEL_PATH}' não encontrado.")
    m = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=12)
    m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    m.eval()
    return m


@app.on_event("startup")
def startup_event():
    global model
    if os.path.exists(MODEL_PATH):
        model = carregar_modelo()


def normalizar_texto(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def extrair_orcamento(txt: str) -> float:
    if re.search(r"\b(sem gastar|gratuito|gratuita|de graca|gratis|0 reais|zero reais|nao quero gastar)\b", txt):
        return 0.0
    padroes_monetarios = [
        r"r\$\s*(\d+(?:[.,]\d+)?)",
        r"(\d+(?:[.,]\d+)?)\s*(?:reais|real|conto|contos|pilas|pila)\b",
        r"\b(?:gastar|orcamento|disponivel|tenho|limite|verba|teto|ate)\s*(?:de\s*|uns\s*|umas\s*|r\$\s*)?(\d+(?:[.,]\d+)?)(?!\s*(?:pessoa|pessoas|hora|horas|min|minuto|minutos|parada|paradas|local|locais|º|o\b|dp\b))"
    ]
    for padrao in padroes_monetarios:
        m = re.search(padrao, txt)
        if m:
            return float(m.group(1).replace(",", "."))
    if re.search(r"\b(barato|economico|pouco dinheiro|popular|simples)\b", txt):
        return 30.0
    if re.search(r"\b(caro|luxo|sofisticado|sem limite|alto padrao|chique)\b", txt):
        return 180.0
    return 60.0


def interpretar_prompt(texto_livre: str) -> dict:
    txt = normalizar_texto(texto_livre)
    regiao = "LESTE"
    if any(p in txt for p in ["sudeste", "dirceu", "renascenca", "itarare"]):
        regiao = "SUDESTE"
    elif any(p in txt for p in ["norte", "poti velho", "mocambinho", "aeroporto", "encontro dos rios"]):
        regiao = "NORTE"
    elif any(p in txt for p in ["sul", "sacy", "cristo rei", "picarra", "promorar"]):
        regiao = "SUL"
    elif any(p in txt for p in ["centro", "frei serafim", "pedro ii", "bandeira"]):
        regiao = "CENTRO"

    orc_val = extrair_orcamento(txt)
    if orc_val == 0:
        orc_tok = "<ORC_GRATUITO>"
    elif orc_val <= 30:
        orc_tok = "<ORC_ATE_30>"
    elif orc_val <= 60:
        orc_tok = "<ORC_ATE_60>"
    elif orc_val <= 100:
        orc_tok = "<ORC_ATE_100>"
    else:
        orc_tok = "<ORC_ACIMA_100>"

    turno = "TARDE"
    if any(p in txt for p in ["manha", "cedo", "cafe da manha", "matinal"]):
        turno = "MANHA"
    elif any(p in txt for p in ["noite", "jantar", "noturno", "madrugada", "chopp"]) or re.search(r"\b(bar|pub)\b", txt):
        turno = "NOITE"

    tem_gastro = any(p in txt for p in ["comer", "comida", "restaurante", "lanche", "almocar", "jantar", "pizzaria", "churrasco", "sorvete", "acai", "hamburguer", "gastronomia", "cafe"])
    tem_cultura = any(p in txt for p in ["parque", "cultura", "historia", "museu", "igreja", "teatro", "passear", "caminhar", "natureza", "ar livre", "esporte", "shopping", "artesanato"])

    if tem_gastro and not tem_cultura:
        pref = "GASTRONOMIA"
    elif tem_cultura and not tem_gastro:
        pref = "CULTURA_PARQUE"
    else:
        pref = "MISTO"

    return {"regiao": regiao, "orcamento_valor": orc_val, "orc_tok": orc_tok, "turno": turno, "pref": pref}


def aplicar_garantia_orcamento(seq: list[str], ctx: dict) -> tuple[list[str], bool]:
    """Garante 100% de conformidade financeira (hard constraint) após a amostragem neural."""
    orc_teto = ctx["orcamento_valor"]
    locs = [int(t[5:8]) for t in seq if t.startswith("<LOC_")]
    locs_originais = list(locs)

    if orc_teto == 0:
        locs = [lid for lid in locs if catalogo[lid]["CUSTO_REAIS"] == 0]
        if not locs:
            gratuitos = [
                lid for lid, info in catalogo.items()
                if info["CUSTO_REAIS"] == 0 and info["REGIÃO"] == ctx["regiao"]
            ]
            if not gratuitos:
                gratuitos = [lid for lid, info in catalogo.items() if info["CUSTO_REAIS"] == 0]
            locs = gratuitos[:2]
    else:
        while len(locs) > 1 and sum(catalogo[lid]["CUSTO_REAIS"] for lid in locs) > orc_teto:
            mais_caro = max(locs, key=lambda lid: catalogo[lid]["CUSTO_REAIS"])
            locs.remove(mais_caro)
        if sum(catalogo[lid]["CUSTO_REAIS"] for lid in locs) > orc_teto:
            viaveis = [
                lid for lid, info in catalogo.items()
                if info["CUSTO_REAIS"] <= orc_teto and info["REGIÃO"] == ctx["regiao"]
            ]
            if not viaveis:
                viaveis = [lid for lid, info in catalogo.items() if info["CUSTO_REAIS"] <= orc_teto]
            locs = viaveis[:1]

    prefixo = [t for t in seq if not t.startswith("<LOC_") and t != "<EOS>"]
    seq_final = prefixo + [f"<LOC_{lid:03d}>" for lid in locs] + ["<EOS>"]
    houve_poda = locs != locs_originais
    return seq_final, houve_poda


class GerarRequest(BaseModel):
    prompt: str = Field(..., min_length=3, examples=["Quero passear à tarde na zona leste e comer algo gastando até 100 reais"])
    temperatura: float = Field(0.6, ge=0.1, le=1.5)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "modelo_carregado": model is not None,
        "vocab_size": VOCAB_SIZE,
        "total_locais_catalogo": len(catalogo)
    }


@app.post("/gerar")
def gerar_roteiro_endpoint(req: GerarRequest):
    global model
    if model is None:
        try:
            model = carregar_modelo()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

    ctx = interpretar_prompt(req.prompt)
    orc_teto = ctx["orcamento_valor"]
    melhor_seq = None

    for _ in range(12):
        seq, _ = model.gerar_roteiro(
            regiao=ctx["regiao"],
            orcamento_tok=ctx["orc_tok"],
            turno=ctx["turno"],
            pref=ctx["pref"],
            temperatura=req.temperatura
        )
        locs = [int(t[5:8]) for t in seq if t.startswith("<LOC_")]
        if not locs:
            continue
        custo = sum(catalogo[lid]["CUSTO_REAIS"] for lid in locs)
        melhor_seq = seq
        if orc_teto == 0 and custo == 0:
            break
        if orc_teto > 0 and 0 < custo <= orc_teto:
            break

    if not melhor_seq:
        raise HTTPException(status_code=422, detail="Não foi possível amostrar um roteiro válido.")

    melhor_seq, ajustado_por_hard_constraint = aplicar_garantia_orcamento(melhor_seq, ctx)

    paradas = []
    custo_total, duracao_total = 0.0, 0
    for tok in melhor_seq:
        if tok.startswith("<LOC_"):
            lid = int(tok[5:8])
            info = catalogo[lid]
            custo_total += float(info["CUSTO_REAIS"])
            duracao_total += int(info["DURACAO_MIN"])
            paradas.append({
                "id": lid,
                "nome": info["NOME"],
                "regiao": info["REGIÃO"],
                "categoria": info["CATEGORIA"],
                "custo_reais": float(info["CUSTO_REAIS"]),
                "duracao_min": int(info["DURACAO_MIN"])
            })

    return {
        "contexto_extraido": ctx,
        "sequencia_tokens": melhor_seq,
        "ajustado_por_hard_constraint": ajustado_por_hard_constraint,
        "custo_total_reais": custo_total,
        "duracao_total_min": duracao_total,
        "paradas": paradas
    }
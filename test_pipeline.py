import os
import json

import pytest
import torch
from fastapi.testclient import TestClient

from roteiros_teresina_pipeline import (
    MiniGPT_Teresina, VOCAB_SIZE, token_to_idx, df, catalogo, turno_compativel,
)
from inferencia import (
    interpretar_prompt, montar_contexto, gerar_roteiro_completo, validar_roteiro, n_parametros,
)
from api import app

client = TestClient(app)
REGIOES = sorted(df["REGIÃO"].unique())


# ----------------------------------------------------------------------------- dados
def test_integridade_catalogo():
    assert len(df) == 136
    assert df["ID"].nunique() == 136
    assert df.isna().sum().sum() == 0
    assert (df["CUSTO_REAIS"] >= 0).all() and (df["DURACAO_MIN"] > 0).all()


def test_vocabulario_tem_155_tokens():
    assert VOCAB_SIZE == 155
    assert len(token_to_idx) == 155


@pytest.mark.skipif(not os.path.exists("data/curated/manifest.json"), reason="rode executar_rubrica_completa.py antes")
def test_camadas_e_anti_leakage():
    manifesto = json.load(open("data/curated/manifest.json", encoding="utf-8"))
    assert manifesto["camadas"]["curated"]["intersecao_treino_teste"] == 0
    assert manifesto["camadas"]["curated"]["vocab_size"] == VOCAB_SIZE
    splits = torch.load("data/curated/dataset_splits.pt", weights_only=True)
    conjuntos = {k: {tuple(s) for s in splits[k]} for k in ("train", "val", "test")}
    assert not conjuntos["train"] & conjuntos["val"]
    assert not conjuntos["train"] & conjuntos["test"]
    assert not conjuntos["val"] & conjuntos["test"]


# ----------------------------------------------------------------------------- modelo
def test_forward_e_mascara_causal():
    modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=12)
    modelo.eval()
    x = torch.randint(1, VOCAB_SIZE, (2, 8))
    logits, loss = modelo(x, x)
    assert logits.shape == (2, 8, VOCAB_SIZE)
    assert loss.item() > 0
    # causalidade: mudar um token FUTURO não pode alterar os logits das posições anteriores
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] % (VOCAB_SIZE - 1)) + 1
    logits2, _ = modelo(x2)
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)


def test_checkpoint_carrega_e_tem_parametros():
    assert n_parametros() > 50_000


# ----------------------------------------------------------------------------- interpretador
def test_parser_semantico_blindado():
    ctx1 = interpretar_prompt("Quero um passeio barato à tarde na zona leste")
    assert ctx1["turno"] == "TARDE"
    assert ctx1["orc_tok"] == "<ORC_ATE_30>"

    ctx2 = interpretar_prompt("Passeio no centro com 3 amigos sem gastar nada")
    assert ctx2["regiao"] == "CENTRO"
    assert ctx2["orc_tok"] == "<ORC_GRATUITO>"


def test_parser_nao_confunde_palavras():
    assert interpretar_prompt("passeio barato à tarde")["turno"] == "TARDE"          # "bar" dentro de "barato"
    assert interpretar_prompt("passear com 3 amigos")["orcamento_valor"] == 60.0     # 3 não é dinheiro (usa padrão)
    assert "sul" not in interpretar_prompt("depois da consulta, o resultado do exame")["regiao"].lower()


def test_parser_declara_suposicoes():
    ctx = interpretar_prompt("Quero comer algo")
    assert len(ctx["suposto"]) >= 2


# ----------------------------------------------------------------------------- garantias do roteiro
CASOS = [(r, o, t, p) for r in REGIOES for o in (0, 20, 50, 100, 150)
         for t in ("MANHA", "TARDE", "NOITE") for p in ("MISTO",)]


def test_garantia_de_orcamento_e_regras_em_muitos_contextos():
    verificados, sem_roteiro = 0, 0
    for i, (reg, orc, turno, pref) in enumerate(CASOS):
        ctx = montar_contexto(reg, orc, turno, pref)
        res = gerar_roteiro_completo(ctx, 0.6, semente=i)
        if res is None:                      # o catálogo pode não ter roteiro (ex.: R$ 0 em um turno)
            sem_roteiro += 1
            continue
        regras = validar_roteiro(ctx, res["ids"])
        assert regras["dentro do orçamento"], (reg, orc, turno)
        assert regras["sem lugar repetido"] and regras["região respeitada"] and regras["compatível com o turno"]
        verificados += 1
    assert verificados > len(CASOS) * 0.6


def test_roteiro_gratuito_so_tem_lugares_gratuitos():
    ctx = montar_contexto("CENTRO", 0, "MANHA", "CULTURA_PARQUE")
    res = gerar_roteiro_completo(ctx, 0.6, semente=1)
    assert res is not None
    assert all(catalogo[i]["CUSTO_REAIS"] == 0 for i in res["ids"])


def test_mesma_semente_mesmo_roteiro():
    ctx = montar_contexto("LESTE", 100, "TARDE", "MISTO")
    a = gerar_roteiro_completo(ctx, 0.6, semente=7)
    b = gerar_roteiro_completo(ctx, 0.6, semente=7)
    assert a["ids"] == b["ids"]


# ----------------------------------------------------------------------------- API
def test_api_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["vocab_size"] == 155


def test_api_gerar_usa_o_modelo_de_verdade():
    r = client.post("/gerar", json={"prompt": "Passeio à tarde na zona leste até 100 reais",
                                    "temperatura": 0.6, "semente": 3})
    assert r.status_code == 200
    d = r.json()
    assert len(d["paradas"]) >= 1
    assert d["custo_total_reais"] <= 100.0
    assert d["regras"]["ok"] or not d["completo"]
    # todos os tokens devolvidos existem no vocabulário real (o mock antigo devolvia <PREF_CULTURAL>)
    assert all(t in token_to_idx for t in d["tokens"])
    # as probabilidades do top5 são de um softmax: positivas e somam no máximo 100%
    assert all(x["prob"] >= 0 for x in d["top5"]) and sum(x["prob"] for x in d["top5"]) <= 100.5
    # a lista de paradas bate com os tokens gerados
    ids_tokens = [int(t[5:8]) for t in d["tokens"] if t.startswith("<LOC_")]
    assert [p["nome"] for p in d["paradas"]] == [catalogo[i]["NOME"] for i in ids_tokens]


def test_api_respeita_orcamento_gratis():
    r = client.post("/gerar", json={"prompt": "Roteiro gratuito pela manhã no centro", "semente": 1})
    assert r.status_code == 200
    assert r.json()["custo_total"] == 0.0


def test_api_temperatura_invalida_e_prompt_curto():
    assert client.post("/gerar", json={"prompt": "passeio no centro", "temperatura": 0.0}).status_code == 422
    assert client.post("/gerar", json={"prompt": "ab"}).status_code == 422

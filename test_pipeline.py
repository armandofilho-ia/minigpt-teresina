import os
import json
import torch
from fastapi.testclient import TestClient

from roteiros_teresina_pipeline import (
    MiniGPT_Teresina, VOCAB_SIZE, PAD_IDX, df, catalogo
)
from api import app, interpretar_prompt

client = TestClient(app)

def test_integridade_catalogo():
    assert len(df) == 136
    assert df["ID"].nunique() == 136
    assert df.isna().sum().sum() == 0

def test_camadas_e_anti_leakage():
    assert os.path.exists("data/curated/manifest.json")
    assert os.path.exists("data/curated/dataset_splits.pt")
    with open("data/curated/manifest.json", encoding="utf-8") as f:
        manifesto = json.load(f)
    assert manifesto["camadas"]["curated"]["intersecao_treino_teste"] == 0

    splits = torch.load("data/curated/dataset_splits.pt", weights_only=True)
    set_train = {tuple(s) for s in splits["train"]}
    set_val = {tuple(s) for s in splits["val"]}
    set_test = {tuple(s) for s in splits["test"]}
    assert len(set_train & set_val) == 0
    assert len(set_train & set_test) == 0
    assert len(set_val & set_test) == 0

def test_forward_e_mascara_causal():
    modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=12)
    x = torch.randint(1, VOCAB_SIZE, (2, 8))
    logits, loss = modelo(x, x)
    assert logits.shape == (2, 8, VOCAB_SIZE)
    assert loss.item() > 0

def test_parser_semantico_blindado():
    ctx1 = interpretar_prompt("Quero um passeio barato à tarde na zona leste")
    assert ctx1["turno"] == "TARDE"
    assert ctx1["orc_tok"] == "<ORC_ATE_30>"

    ctx2 = interpretar_prompt("Passeio no centro com 3 amigos sem gastar nada")
    assert ctx2["regiao"] == "CENTRO"
    assert ctx2["orc_tok"] == "<ORC_GRATUITO>"

def test_api_health_e_gerar():
    resp_h = client.get("/health")
    assert resp_h.status_code == 200
    assert resp_h.json()["status"] == "ok"

    resp_g = client.post("/gerar", json={"prompt": "Passeio à tarde na zona leste até 100 reais", "temperatura": 0.6})
    assert resp_g.status_code == 200
    dados = resp_g.json()
    assert len(dados["paradas"]) >= 1
    assert dados["custo_total_reais"] <= 100.0

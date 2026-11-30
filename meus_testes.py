import torch
from roteiros_teresina_pipeline import MiniGPT_Teresina, VOCAB_SIZE, catalogo

modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4,
                          n_layers=2, d_ff=128, max_len=12)
modelo.load_state_dict(torch.load("minigpt_teresina.pt", map_location="cpu", weights_only=True))
modelo.eval()

# EDITE AQUI: região, faixa de gasto, turno e preferência
REGIAO, ORC_TOK, TURNO, PREF = "LESTE", "<ORC_ATE_100>", "TARDE", "MISTO"

for temperatura in (0.3, 0.6, 1.0):
    seq, _ = modelo.gerar_roteiro(REGIAO, ORC_TOK, TURNO, PREF, temperatura=temperatura)
    locs = [int(t[5:8]) for t in seq if t.startswith("<LOC_")]
    custo = sum(catalogo[i]["CUSTO_REAIS"] for i in locs)
    print(f"\ntemperatura = {temperatura} | custo total R$ {custo}")
    for i in locs:
        print("  ", catalogo[i]["NOME"], "| R$", catalogo[i]["CUSTO_REAIS"])

        
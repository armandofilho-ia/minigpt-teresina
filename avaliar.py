import random, torch
from roteiros_teresina_pipeline import (MiniGPT_Teresina, VOCAB_SIZE, catalogo, df,
                                        turno_compativel)

modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4,
                          n_layers=2, d_ff=128, max_len=12)
modelo.load_state_dict(torch.load("minigpt_teresina.pt", map_location="cpu", weights_only=True))
modelo.eval()

TETO = {"<ORC_GRATUITO>": 0, "<ORC_ATE_30>": 30, "<ORC_ATE_60>": 60,
        "<ORC_ATE_100>": 100, "<ORC_ACIMA_100>": 250}
random.seed(0)
regioes = sorted(df["REGIÃO"].unique())
N = 2000
vazios = ok_reg = ok_turno = ok_orc = ok_tudo = 0
for _ in range(N):
    reg = random.choice(regioes)
    turno = random.choice(["MANHA", "TARDE", "NOITE"])
    pref = random.choice(["CULTURA_PARQUE", "GASTRONOMIA", "MISTO"])
    orc = random.choice(list(TETO))
    seq, _ = modelo.gerar_roteiro(reg, orc, turno, pref, temperatura=0.6)
    locs = [int(t[5:8]) for t in seq if t.startswith("<LOC_")]
    if not locs:
        vazios += 1
        continue
    r = all(catalogo[i]["REGIÃO"] == reg for i in locs)
    t = all(turno_compativel(catalogo[i]["TURNO"], turno) for i in locs)
    o = sum(catalogo[i]["CUSTO_REAIS"] for i in locs) <= TETO[orc]
    ok_reg += r; ok_turno += t; ok_orc += o; ok_tudo += (r and t and o)

print(f"roteiros vazios: {vazios}/{N}")
print(f"região respeitada: {ok_reg/N:.1%} | turno: {ok_turno/N:.1%} | orçamento: {ok_orc/N:.1%}")
print(f"todas as regras: {ok_tudo/N:.1%}")
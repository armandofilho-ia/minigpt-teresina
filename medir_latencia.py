"""Mede a latência real do modelo (CPU): quanto tempo leva para gerar um roteiro.
Rode:  python medir_latencia.py
"""
import random
import statistics

from inferencia import montar_contexto, gerar_roteiro_completo, carregar_modelo, n_parametros
from roteiros_teresina_pipeline import df

N = 300
modelo = carregar_modelo()
print(f"Modelo com {n_parametros(modelo):,} parâmetros. Gerando {N} roteiros em contextos sorteados...")
random.seed(0)
regioes = sorted(df["REGIÃO"].unique())
for _ in range(3):   # aquecimento: a primeira chamada ao PyTorch é mais lenta e não conta
    gerar_roteiro_completo(montar_contexto("LESTE", 100, "TARDE", "MISTO"), 0.6, semente=0)
tempos = []
for i in range(N):
    ctx = montar_contexto(random.choice(regioes), random.choice([0, 20, 30, 60, 100, 150]),
                          random.choice(["MANHA", "TARDE", "NOITE"]),
                          random.choice(["CULTURA_PARQUE", "GASTRONOMIA", "MISTO"]))
    r = gerar_roteiro_completo(ctx, 0.6, semente=i)
    if r is not None:
        tempos.append(r["tempo_ms"])
tempos.sort()
print(f"roteiros gerados: {len(tempos)}")
print(f"mediana: {statistics.median(tempos):.1f} ms | p95: {tempos[int(0.95 * len(tempos))]:.1f} ms | máximo: {tempos[-1]:.1f} ms")


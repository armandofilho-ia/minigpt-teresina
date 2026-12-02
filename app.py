import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from inferencia import (
    interpretar_prompt, montar_contexto, gerar_roteiro_completo, descrever, validar_roteiro,
    carregar_modelo, n_parametros, nome_token,
)
from roteiros_teresina_pipeline import df

st.set_page_config(page_title="MiniGPT-Teresina | IA Generativa", layout="wide")

try:
    modelo = carregar_modelo()
except Exception as e:
    st.error(f"Não foi possível carregar 'minigpt_teresina.pt': {e}. "
             "Treine o modelo antes (python executar_rubrica_completa.py ou roteiros_teresina_pipeline.py).")
    st.stop()

REGIOES = sorted(df["REGIÃO"].unique())

st.title("MiniGPT-Teresina: IA generativa de roteiros turísticos")
st.markdown(
    f"Transformer *decoder-only* com **{n_parametros(modelo):,} parâmetros**. "
    "Você descreve o passeio; um interpretador de palavras-chave extrai 4 tokens de controle "
    "(região, faixa de gasto, turno e preferência) e o Transformer gera o roteiro **um lugar de cada vez**, "
    "sorteando o próximo lugar pela distribuição softmax.")
st.caption("A leitura do texto é feita por regras de palavras-chave, não pela rede neural. "
           "A rede só recebe os 4 tokens de controle.")

st.sidebar.header("Amostragem")
temperatura = st.sidebar.slider(
    "Temperatura do softmax (τ)", 0.1, 1.5, 0.6, 0.1,
    help="Divide os logits antes do softmax: τ baixo = roteiros previsíveis; τ alto = mais variados.")
st.sidebar.markdown("**Exemplos para testar:**")
st.sidebar.caption("• *Quero passear à tarde na zona leste, ver parques e comer algo gastando até 100 reais.*")
st.sidebar.caption("• *Roteiro gratuito pela manhã no centro para conhecer cultura e história.*")
st.sidebar.caption("• *Sair à noite na zona norte para jantar e lanchar com orçamento de 60 reais.*")
st.sidebar.markdown("---")
st.sidebar.caption("O custo total nunca passa do orçamento: lugares que estourariam o valor restante "
                   "recebem logit −∞ antes do softmax, e a probabilidade deles vira zero.")


def mostrar_df(tabela):
    try:
        st.dataframe(tabela, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(tabela, use_container_width=True, hide_index=True)


def exibir(ctx):
    st.info(f"**Contexto enviado ao modelo:** `<REG_{ctx['regiao']}>` · `{ctx['orc_tok']}` "
            f"(orçamento real: R$ {ctx['orcamento_valor']:.2f}) · `<TURNO_{ctx['turno']}>` · `<PREF_{ctx['pref']}>`")
    for s in ctx.get("suposto", []):
        st.warning(f"Suposição: {s}")
    for a in ctx.get("avisos", []):
        st.warning(a)

    res = gerar_roteiro_completo(ctx, temperatura)
    if res is None:
        st.error("O catálogo não tem roteiro possível para essas condições. "
                 "Aumente o orçamento ou mude a região ou o turno.")
        return
    if not res["completo"]:
        st.warning("Só foi possível montar um roteiro curto (menos de 3 paradas): não há mais lugares "
                   "que caibam no orçamento, na região e no turno pedidos.")

    paradas = descrever(res["ids"])
    if ctx["pref"] == "GASTRONOMIA" and not any(p["categoria"] == "GASTRONOMIA" for p in paradas):
        st.warning("Você pediu comida, mas nenhum lugar de gastronomia cabe no orçamento, na região "
                   "e no turno pedidos. O roteiro tem só atrações. Aumente o orçamento para incluir comida.")
    custo = sum(p["custo"] for p in paradas)
    tempo = sum(p["duracao_min"] for p in paradas)
    esq, dir_ = st.columns([1.25, 1])
    with esq:
        st.subheader("Roteiro gerado")
        tabela = pd.DataFrame([{"Ordem": f"{i + 1}ª parada", "Local": p["nome"], "Região": p["regiao"],
                                "Categoria": p["categoria"], "Custo (R$)": p["custo"],
                                "Duração (min)": p["duracao_min"]} for i, p in enumerate(paradas)])
        mostrar_df(tabela)
        c1, c2, c3 = st.columns(3)
        c1.metric("Custo total", f"R$ {custo:.2f}", delta=f"saldo R$ {ctx['orcamento_valor'] - custo:.2f}")
        c2.metric("Duração total", f"{tempo} min", delta=f"{tempo / 60:.1f} h", delta_color="off")
        c3.metric("Latência", f"{res['tempo_ms']} ms")

        regras = validar_roteiro(ctx, res["ids"])
        with st.expander("Conferência das regras", expanded=not regras["ok"]):
            for regra, ok in regras.items():
                if regra != "ok":
                    st.markdown(f"{'✅' if ok else '❌'} {regra}")
        with st.expander("Sequência completa de tokens (entrada + saída autorregressiva)"):
            st.code(" → ".join(res["tokens"]))

    with dir_:
        st.subheader("Inspeção matemática: softmax")
        passos = res["passos"]
        i = st.selectbox("Passo de geração:", range(len(passos)),
                         format_func=lambda k: f"t={k + 1}: {nome_token(passos[k]['escolhido'])[:30]} "
                                               f"({passos[k]['prob_escolhido'] * 100:.1f}%)")
        d = passos[i]
        nomes = [nome_token(t)[:28] for t, _ in d["top5"]][::-1]
        probs = [100 * p for _, p in d["top5"]][::-1]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        barras = ax.barh(nomes, probs, color="#4c72b0")
        ax.set_xlabel("Probabilidade softmax (%)")
        ax.set_title(rf"Top-5 de $P(y_t \mid y_{{<t}}, c)$  ($\tau={temperatura}$)")
        ax.set_xlim(0, max(probs) * 1.25)
        for b, p in zip(barras, probs):
            ax.text(b.get_width() + .6, b.get_y() + b.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Tokens com probabilidade maior que zero neste passo: {d['n_validos']} de {155}.")

    with st.expander("A matemática por trás do modelo"):
        st.latex(r"\mathrm{Atencao}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{T}}{\sqrt{d_k}}+M\right)V")
        st.latex(r"P(y_t=i\mid y_{<t},c)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}")
        st.latex(r"\mathcal{L}(\theta)=-\frac{1}{N}\sum_{t}\log P(y_t^{\ast}\mid y_{<t},c)")


texto = st.text_area(
    "O que você gostaria de fazer em Teresina?",
    value="Quero um passeio à tarde na zona leste, com parque ou mirante e um bom restaurante, gastando até 100 reais.",
    height=100)
if st.button("Gerar roteiro", type="primary"):
    if not texto.strip():
        st.warning("Digite uma descrição do passeio desejado.")
    else:
        exibir(interpretar_prompt(texto))

with st.expander("Ou escolha os valores manualmente"):
    m1, m2, m3, m4 = st.columns(4)
    reg_m = m1.selectbox("Região", REGIOES, index=REGIOES.index("LESTE") if "LESTE" in REGIOES else 0)
    orc_m = m2.number_input("Orçamento (R$)", min_value=0.0, max_value=1000.0, value=100.0, step=10.0)
    turno_m = m3.selectbox("Turno", ["MANHA", "TARDE", "NOITE"], index=1)
    pref_m = m4.selectbox("Preferência", ["CULTURA_PARQUE", "GASTRONOMIA", "MISTO"], index=2)
    if st.button("Gerar com estes valores"):
        exibir(montar_contexto(reg_m, orc_m, turno_m, pref_m))

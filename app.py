import os
import re
import unicodedata
import torch
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from roteiros_teresina_pipeline import (
    MiniGPT_Teresina, VOCAB_SIZE, catalogo, formatar_token
)

st.set_page_config(page_title="MiniGPT-Teresina | IA Generativa", layout="wide")

st.title("MiniGPT-Teresina: IA Generativa de Roteiros Turísticos")
st.markdown(
    "Descreva em **linguagem natural** o passeio que você deseja fazer em Teresina. "
    "O sistema extrai os tokens de contexto $\\mathbf{c}$ e amostra o roteiro autoregressivamente "
    "via **Decoder-Only Transformer** (`87.168` parâmetros)."
)

@st.cache_resource
def carregar_modelo():
    modelo = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=12)
    modelo.load_state_dict(torch.load("minigpt_teresina.pt", map_location="cpu", weights_only=True))
    modelo.eval()
    return modelo

if not os.path.exists("minigpt_teresina.pt"):
    st.error("Arquivo 'minigpt_teresina.pt' não encontrado. Execute primeiro 'python roteiros_teresina_pipeline.py'.")
    st.stop()

model = carregar_modelo()

# ==============================================================================
# PARSER SEMÂNTICO CORRIGIDO (TEXTO LIVRE -> TOKENS DE CONDICIONAMENTO)
# ==============================================================================
def normalizar_texto(texto: str) -> str:
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )
    return sem_acento

def extrair_orcamento(txt: str) -> float:
    # 1. Expressões explícitas de gratuidade (usando \b para evitar falso positivo)
    if re.search(r"\b(sem gastar|gratuito|gratuita|de graca|gratis|0 reais|zero reais|nao quero gastar)\b", txt):
        return 0.0

    # 2. Padrões estritamente monetários (ignora "2 pessoas", "3 horas", "8º DP", etc.)
    padroes_monetarios = [
        r"r\$\s*(\d+(?:[.,]\d+)?)",
        r"(\d+(?:[.,]\d+)?)\s*(?:reais|real|conto|contos|pilas|pila)\b",
        r"\b(?:gastar|orcamento|disponivel|tenho|limite|verba|teto|ate)\s*(?:de\s*|uns\s*|umas\s*|r\$\s*)?(\d+(?:[.,]\d+)?)(?!\s*(?:pessoa|pessoas|hora|horas|min|minuto|minutos|parada|paradas|local|locais|º|o\b|dp\b))"
    ]
    for padrao in padroes_monetarios:
        m = re.search(padrao, txt)
        if m:
            return float(m.group(1).replace(",", "."))

    # 3. Termos qualitativos
    if re.search(r"\b(barato|economico|pouco dinheiro|popular|simples)\b", txt):
        return 30.0
    if re.search(r"\b(caro|luxo|sofisticado|sem limite|alto padrao|chique)\b", txt):
        return 180.0

    return 60.0

def interpretar_prompt_usuario(texto_livre: str) -> dict:
    txt = normalizar_texto(texto_livre)

    # 1. Região
    regiao = "LESTE"
    if any(p in txt for p in ["sudeste", "dirceu", "renascenca", "itarare"]):
        regiao = "SUDESTE"
    elif any(p in txt for p in ["norte", "poti velho", "mocambinho", "aeroporto", "encontro dos rios"]):
        regiao = "NORTE"
    elif any(p in txt for p in ["sul", "sacy", "cristo rei", "picarra", "promorar"]):
        regiao = "SUL"
    elif any(p in txt for p in ["centro", "frei serafim", "pedro ii", "bandeira"]):
        regiao = "CENTRO"
    elif any(p in txt for p in ["leste", "fatima", "joquei", "iniga", "estaiada", "raul lopes"]):
        regiao = "LESTE"

    # 2. Orçamento
    orcamento_valor = extrair_orcamento(txt)
    if orcamento_valor == 0:
        orc_tok = "<ORC_GRATUITO>"
    elif orcamento_valor <= 30:
        orc_tok = "<ORC_ATE_30>"
    elif orcamento_valor <= 60:
        orc_tok = "<ORC_ATE_60>"
    elif orcamento_valor <= 100:
        orc_tok = "<ORC_ATE_100>"
    else:
        orc_tok = "<ORC_ACIMA_100>"

    # 3. Turno
    turno = "TARDE"
    if any(p in txt for p in ["manha", "cedo", "cafe da manha", "matinal"]):
        turno = "MANHA"
    elif any(p in txt for p in ["noite", "jantar", "noturno", "madrugada", "chopp"]) or re.search(r"\b(bar|pub)\b", txt):
        turno = "NOITE" 
    elif any(p in txt for p in ["tarde", "almoco", "por do sol"]):
        turno = "TARDE"

    # 4. Perfil / Preferência
    tem_gastro = any(p in txt for p in ["comer", "comida", "restaurante", "lanche", "almocar", "jantar", "pizzaria", "churrasco", "sorvete", "acai", "hamburguer", "gastronomia", "cafe"])
    tem_cultura = any(p in txt for p in ["parque", "cultura", "historia", "museu", "igreja", "teatro", "passear", "caminhar", "natureza", "ar livre", "esporte", "shopping", "artesanato"])

    if tem_gastro and not tem_cultura:
        pref = "GASTRONOMIA"
    elif tem_cultura and not tem_gastro:
        pref = "CULTURA_PARQUE"
    else:
        pref = "MISTO"

    return {
        "regiao": regiao,
        "orcamento_valor": orcamento_valor,
        "orc_tok": orc_tok,
        "turno": turno,
        "pref": pref
    }

def gerar_com_restricao_orcamento(modelo, ctx: dict, temperatura: float):
    orc_teto = ctx["orcamento_valor"]
    melhor_seq, melhor_det = None, None

    for _ in range(12):
        seq, det = modelo.gerar_roteiro(
            regiao=ctx["regiao"],
            orcamento_tok=ctx["orc_tok"],
            turno=ctx["turno"],
            pref=ctx["pref"],
            temperatura=temperatura
        )
        locs = [int(t[5:8]) for t in seq if t.startswith("<LOC_")]
        if not locs:
            continue
        custo = sum(catalogo[lid]["CUSTO_REAIS"] for lid in locs)
        melhor_seq, melhor_det = seq, det
        if orc_teto == 0 and custo == 0:
            break
        if orc_teto > 0 and 0 < custo <= orc_teto:
            break

    # Garantia rígida (Hard Constraint): poda ou substitui caso ainda exceda o teto
    if melhor_seq:
        locs = [int(t[5:8]) for t in melhor_seq if t.startswith("<LOC_")]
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

        prefixo = [t for t in melhor_seq if not t.startswith("<LOC_") and t != "<EOS>"]
        melhor_seq = prefixo + [f"<LOC_{lid:03d}>" for lid in locs] + ["<EOS>"]

    return melhor_seq, melhor_det

# ==============================================================================
# INTERFACE COM ÁREA DE TEXTO LIVRE
# ==============================================================================
st.sidebar.header("Configuração da Amostragem")
temperatura = st.sidebar.slider(
    "Temperatura Softmax (τ)", min_value=0.1, max_value=1.5, value=0.6, step=0.1,
    help="Controla a entropia da distribuição Softmax na escolha do próximo token."
)
st.sidebar.markdown("**Exemplos prontos para testar:**")
st.sidebar.caption("• *Quero passear à tarde na zona leste, ver parques e comer algo gastando até 100 reais.*")
st.sidebar.caption("• *Roteiro gratuito pela manhã no centro para conhecer cultura e história.*")
st.sidebar.caption("• *Sair à noite na zona norte para jantar e lanchar com orçamento de 60 reais.*")

prompt_usuario = st.text_area(
    "O que você gostaria de fazer em Teresina?",
    value="Quero um passeio misto à tarde na zona leste, com parque ou mirante e um bom restaurante, gastando até 100 reais.",
    height=100
)

if st.button("Gerar Roteiro com IA Generativa", type="primary"):
    if not prompt_usuario.strip():
        st.warning("Digite uma descrição do passeio desejado.")
        st.stop()

    ctx = interpretar_prompt_usuario(prompt_usuario)

    st.info(
        f"**Contexto $\\mathbf{{c}}$ extraído do texto:** "
        f"`<REG_{ctx['regiao']}>` | `{ctx['orc_tok']}` (Teto: R$ {ctx['orcamento_valor']:.2f}) | "
        f"`<TURNO_{ctx['turno']}>` | `<PREF_{ctx['pref']}>`"
    )

    seq_gerada, detalhes = gerar_com_restricao_orcamento(model, ctx, temperatura)

    paradas = []
    custo_acum, tempo_acum = 0, 0
    for tok in (seq_gerada or []):
        if tok.startswith("<LOC_"):
            lid = int(tok.replace("<LOC_", "").replace(">", ""))
            info = catalogo[lid]
            custo_acum += info["CUSTO_REAIS"]
            tempo_acum += info["DURACAO_MIN"]
            paradas.append({
                "Ordem": f"{len(paradas)+1}ª Parada",
                "Local": info["NOME"],
                "Categoria": info["CATEGORIA"],
                "Ao Ar Livre": info["AO_AR_LIVRE"],
                "Custo (R$)": info["CUSTO_REAIS"],
                "Duração (min)": info["DURACAO_MIN"],
                "Dist. Centro (km)": info["DISTANCIA_CENTRO_KM"]
            })

    col_esq, col_dir = st.columns([1.2, 1])

    with col_esq:
        st.subheader("Roteiro Gerado pela Rede")
        if paradas:
            st.dataframe(pd.DataFrame(paradas), width="stretch", hide_index=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Custo Total", f"R$ {custo_acum:.2f}", delta=f"Saldo: R$ {ctx['orcamento_valor'] - custo_acum:.2f}")
            m2.metric("Duração Total", f"{tempo_acum} min", delta=f"{tempo_acum/60:.1f} horas")
            m3.metric("Tokens Gerados", f"{len(paradas)} locais + <EOS>")
        else:
            st.warning("Não foi possível gerar paradas válidas. Tente ajustar o texto ou a temperatura.")

        with st.expander("Sequência Completa de Tokens (Entrada + Saída Autoregressiva)"):
            st.code(" -> ".join(seq_gerada or []))

    with col_dir:
        st.subheader("Inspeção Matemática (Softmax)")
        if detalhes:
            passo_sel = st.selectbox(
                "Inspecionar passo de geração:",
                range(len(detalhes)),
                format_func=lambda i: f"Passo t={i+1}: {formatar_token(detalhes[i]['escolhido']).split(' (')[0]} ({detalhes[i]['prob_escolhido']*100:.1f}%)"
            )
            top5 = detalhes[passo_sel]["top5"]
            nomes = [formatar_token(t).split(" (")[0][:28] for t, _ in top5]
            probs = [p * 100 for _, p in top5]

            fig, ax = plt.subplots(figsize=(6, 3.2))
            bars = ax.barh(nomes[::-1], probs[::-1], color="#4c72b0")
            ax.set_xlabel("Probabilidade Softmax (%)")
            ax.set_title(f"Top-5 Candidatos P(y_t | y_<t, c) [τ={temperatura}]")
            ax.set_xlim(0, max(probs) * 1.25)
            for bar, p_val in zip(bars, probs[::-1]):
                ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height()/2, f"{p_val:.1f}%", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            
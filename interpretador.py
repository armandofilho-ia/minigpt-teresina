"""
Interpretador de texto livre -> contexto do modelo (regiao, orcamento, turno, preferencia).

IMPORTANTE (para a apresentacao): isto NAO e a rede neural entendendo linguagem natural.
E um interpretador de palavras-chave com regras. O Transformer so recebe 4 tokens de controle
(<REG_x> <ORC_x> <TURNO_x> <PREF_x>) e gera o roteiro a partir deles.

Correcoes em relacao a versao anterior:
  * palavras inteiras (\\b): "barato" nao vira "bar", "consulta" nao vira "sul";
  * "com 3 amigos" ou "ate 18h" nao viram dinheiro;
  * o que nao for encontrado e DECLARADO como suposicao (nada de padrao silencioso);
  * lugares citados (ex.: "Ponte Estaiada") definem a regiao a partir da propria planilha.
"""
import re
import unicodedata

REGIOES_PALAVRAS = ["sudeste", "leste", "norte", "sul", "centro"]
LUGARES_REFERENCIA = ["potycabana", "estaiada", "encontro dos rios", "poti velho", "pedro ii", "dirceu",
                      "teresina shopping", "riverside", "bioparque", "zoobotanico", "cidadania",
                      "raul lopes", "cristo rei", "picarra", "praca saraiva", "bandeira", "frei serafim",
                      "theatro", "karnak", "central de artesanato", "mercado central"]

PADRAO_REGIAO, PADRAO_ORCAMENTO, PADRAO_TURNO, PADRAO_PREF = "LESTE", 60.0, "TARDE", "MISTO"
ORC_BARATO, ORC_CARO = 30.0, 180.0     # valores usados para "barato" e "caro/luxo"


def normalizar(texto):
    sem = "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sem).strip()


def _numero(s):
    return float(s.replace(",", "."))


def extrair_orcamento(txt):
    """Devolve o valor em reais, ou None se nao houver nenhum indicio de dinheiro."""
    if re.search(r"\b(gratuito|gratuita|gratis|de graca|sem gastar|nao quero gastar|zero reais|0 reais)\b", txt):
        return 0.0
    m = re.search(r"r\$\s*(\d+(?:[.,]\d+)?)", txt)
    if m:
        return _numero(m.group(1))
    m = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:reais|real|conto|contos|pila|pilas)\b", txt)
    if m:
        return _numero(m.group(1))
    m = re.search(r"\b(?:gastar|gastando|gasto|orcamento|verba|limite|teto|disponivel|tenho|ate)\s*"
                  r"(?:de\s+|uns\s+|umas\s+)?(\d+(?:[.,]\d+)?)\b"
                  r"(?!\s*(?:h\b|hs\b|horas?\b|min\b|minutos?\b|pessoas?\b|amigos?\b|km\b|paradas?\b|locais\b|:))", txt)
    if m and _numero(m.group(1)) >= 5:
        return _numero(m.group(1))
    if re.search(r"\b(barato|barata|economico|economica|pouco dinheiro|popular|simples)\b", txt):
        return ORC_BARATO
    if re.search(r"\b(caro|cara|luxo|sofisticado|sofisticada|sem limite|alto padrao|chique)\b", txt):
        return ORC_CARO
    return None


def _regioes_de_lugares(catalogo, txt):
    """Regiao dos lugares citados, lida da propria planilha (so usa palavras sem ambiguidade)."""
    achadas = []
    for chave in LUGARES_REFERENCIA:
        if re.search(rf"\b{re.escape(chave)}\b", txt):
            regs = {p["REGIÃO"] for p in catalogo.values() if chave in normalizar(p["NOME"])}
            if len(regs) == 1:
                achadas.append((txt.index(chave), regs.pop()))
    return achadas


def detectar_regiao(txt, catalogo=None):
    achadas = [(m.start(), m.group(1).upper()) for m in
               re.finditer(r"\b(?:zona\s+|regiao\s+|bairro\s+)?(sudeste|leste|norte|sul|centro)\b", txt)]
    if catalogo:
        achadas += _regioes_de_lugares(catalogo, txt)
    if not achadas:
        return None, False
    achadas.sort()
    distintas = {r for _, r in achadas}
    return achadas[0][1], len(distintas) > 1


def detectar_turno(txt):
    padroes = {"MANHA": r"\b(manha|cedo|matinal|cafe da manha)\b",
               "TARDE": r"\b(tarde|almoco|almocar|por do sol)\b",
               "NOITE": r"\b(noite|noturno|jantar|jantando|bar|pub|chopp|balada|madrugada)\b"}
    achados = []
    for turno, p in padroes.items():
        m = re.search(p, txt)
        if m:
            achados.append((m.start(), turno))
    if not achados:
        return None, False
    achados.sort()
    return achados[0][1], len({t for _, t in achados}) > 1


def detectar_pref(txt):
    gastro = re.search(r"\b(comer|comida|restaurantes?|lanches?|lanchar|almocar|almoco|jantar|pizza|pizzaria|"
                       r"churrasco|sorvete|sorveteria|acai|hamburguer|gastronomia|cafe|petisco|petiscos)\b", txt)
    passeio = re.search(r"\b(parques?|cultura|historia|museus?|igrejas?|teatro|pracas?|mirante|ponte|passear|"
                        r"caminhar|natureza|ar livre|esporte|artesanato|shopping|turismo|conhecer|visitar)\b", txt)
    if gastro and not passeio:
        return "GASTRONOMIA"
    if passeio and not gastro:
        return "CULTURA_PARQUE"
    if gastro and passeio:
        return "MISTO"
    return None


def interpretar(texto, catalogo=None):
    """Devolve o contexto e a lista do que foi SUPOSTO por falta de informacao."""
    txt = normalizar(texto)
    suposto, avisos = [], []

    regiao, varias = detectar_regiao(txt, catalogo)
    if regiao is None:
        regiao = PADRAO_REGIAO
        suposto.append(f"região (não identifiquei; usei {PADRAO_REGIAO})")
    elif varias:
        avisos.append(f"mais de uma região citada; usei a primeira ({regiao})")

    valor = extrair_orcamento(txt)
    if valor is None:
        valor = PADRAO_ORCAMENTO
        suposto.append(f"orçamento (não identifiquei; usei R$ {PADRAO_ORCAMENTO:.0f})")

    turno, varios = detectar_turno(txt)
    if turno is None:
        turno = PADRAO_TURNO
        suposto.append(f"turno (não identifiquei; usei {PADRAO_TURNO.lower()})")
    elif varios:
        avisos.append(f"mais de um turno citado; usei o primeiro ({turno.lower()})")

    pref = detectar_pref(txt)
    if pref is None:
        pref = PADRAO_PREF
        suposto.append(f"preferência (não identifiquei; usei {PADRAO_PREF.lower()})")

    return {"regiao": regiao, "orcamento": valor, "turno": turno, "pref": pref,
            "suposto": suposto, "avisos": avisos}


import os
import json
import math
import time
import shutil
import random
import hashlib
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import mlflow

# ==============================================================================
# 0. CONFIGURAÇÃO E REPRODUTIBILIDADE
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ARQUIVO_ORIGEM = 'BASE DE DADOS IA_2.xlsx' if os.path.exists('BASE DE DADOS IA_2.xlsx') else 'BASE DE DADOS IA.xlsx'

def sha256_arquivo(caminho: str) -> str:
    h = hashlib.sha256()
    with open(caminho, 'rb') as f:
        for bloco in iter(lambda: f.read(8192), b''):
            h.update(bloco)
    return h.hexdigest()

# ==============================================================================
# 1. PIPELINE DE DADOS EM CAMADAS (RAW -> PROCESSED -> CURATED + MANIFEST)
# ==============================================================================
def preparar_camadas_dados(n_amostras_brutas: int = 8000, max_len: int = 11):
    for pasta in ['data/raw', 'data/processed', 'data/curated']:
        os.makedirs(pasta, exist_ok=True)

    # --- CAMADA RAW ---
    raw_path = os.path.join('data/raw', os.path.basename(ARQUIVO_ORIGEM))
    shutil.copy2(ARQUIVO_ORIGEM, raw_path)

    # --- CAMADA PROCESSED (Limpeza e Validação de Esquema) ---
    df = pd.read_excel(raw_path, sheet_name='Planilha1')
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].astype(str).str.strip()

    colunas_esperadas = [
        'ID', 'NOME', 'REGIÃO', 'CATEGORIA', 'AO_AR_LIVRE',
        'CUSTO_REAIS', 'DURACAO_MIN', 'TURNO', 'TIPO_REFEICAO',
        'PADRAO_REFEICAO', 'DISTANCIA_CENTRO_KM'
    ]
    assert list(df.columns) == colunas_esperadas, f"Esquema inválido: {list(df.columns)}"
    assert df['ID'].nunique() == len(df) == 136, "Falha de unicidade de ID!"
    assert df.isna().sum().sum() == 0, "Falha: valores nulos encontrados!"
    assert (df['CUSTO_REAIS'] >= 0).all() and (df['DURACAO_MIN'] > 0).all(), "Valores numéricos fora do domínio!"

    processed_csv = 'data/processed/catalogo_teresina.csv'
    processed_parquet = 'data/processed/catalogo_teresina.parquet'
    df.to_csv(processed_csv, index=False, encoding='utf-8')
    df.to_parquet(processed_parquet, index=False)

    catalogo = df.set_index('ID').to_dict(orient='index')

    # --- VOCABULÁRIO ---
    tokens_especiais = ['<PAD>', '<BOS>', '<EOS>']
    tokens_regiao = [f'<REG_{r}>' for r in sorted(df['REGIÃO'].unique())]
    tokens_orcamento = ['<ORC_GRATUITO>', '<ORC_ATE_30>', '<ORC_ATE_60>', '<ORC_ATE_100>', '<ORC_ACIMA_100>']
    tokens_turno = ['<TURNO_MANHA>', '<TURNO_TARDE>', '<TURNO_NOITE>']
    tokens_pref = ['<PREF_CULTURA_PARQUE>', '<PREF_GASTRONOMIA>', '<PREF_MISTO>']
    tokens_locais = [f'<LOC_{i:03d}>' for i in df['ID'].tolist()]

    vocab = tokens_especiais + tokens_regiao + tokens_orcamento + tokens_turno + tokens_pref + tokens_locais
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    idx_to_token = {idx: tok for tok, idx in token_to_idx.items()}

    def turno_compativel(turno_local: str, turno_desejado: str) -> bool:
        if turno_local == 'INTEGRAL':
            return True
        if turno_desejado == 'MANHA':
            return turno_local in ['MANHÃ', 'MANHÃ/TARDE']
        if turno_desejado == 'TARDE':
            return turno_local in ['MANHÃ/TARDE', 'TARDE/NOITE']
        if turno_desejado == 'NOITE':
            return turno_local in ['TARDE/NOITE', 'NOITE']
        return False

    def bucket_orcamento(valor: float) -> tuple[str, int]:
        if valor == 0:
            return '<ORC_GRATUITO>', 0
        elif valor <= 30:
            return '<ORC_ATE_30>', 30
        elif valor <= 60:
            return '<ORC_ATE_60>', 60
        elif valor <= 100:
            return '<ORC_ATE_100>', 100
        return '<ORC_ACIMA_100>', 250

    # --- GERAÇÃO E DEDUPLICAÇÃO ESTRITA ANTES DO SPLIT (SEM DATA LEAKAGE) ---
    regioes = sorted(df['REGIÃO'].unique())
    turnos = ['MANHA', 'TARDE', 'NOITE']
    prefs = ['CULTURA_PARQUE', 'GASTRONOMIA', 'MISTO']
    orcamentos_alvo = [0, 30, 60, 100, 180]

    sequencias_unicas = set()
    tentativas = 0
    while len(sequencias_unicas) < n_amostras_brutas and tentativas < n_amostras_brutas * 30:
        tentativas += 1
        reg = random.choice(regioes)
        turno = random.choice(turnos)
        pref = random.choice(prefs)
        orc_val = random.choice(orcamentos_alvo)
        _, teto_gasto = bucket_orcamento(orc_val)

        cand_df = df[
            (df['REGIÃO'] == reg) &
            (df['TURNO'].apply(lambda t: turno_compativel(t, turno))) &
            (df['CUSTO_REAIS'] <= teto_gasto)
        ]
        if len(cand_df) < 3:
            continue

        nao_gastro = cand_df[cand_df['CATEGORIA'] != 'GASTRONOMIA']['ID'].tolist()
        gastro = cand_df[cand_df['CATEGORIA'] == 'GASTRONOMIA']['ID'].tolist()

        n_paradas = random.randint(3, 5)
        escolhidos, gasto_acum, tempo_acum = [], 0, 0

        for passo in range(n_paradas):
            if pref == 'CULTURA_PARQUE':
                pool = nao_gastro if (nao_gastro and passo < n_paradas - 1) else (nao_gastro + gastro)
            elif pref == 'GASTRONOMIA':
                pool = gastro if (gastro and passo >= 1) else (nao_gastro + gastro)
            else:
                if passo % 2 == 0 and nao_gastro:
                    pool = nao_gastro
                elif gastro:
                    pool = gastro
                else:
                    pool = nao_gastro + gastro

            validos = [
                lid for lid in pool
                if lid not in escolhidos
                and (gasto_acum + catalogo[lid]['CUSTO_REAIS'] <= teto_gasto)
                and (tempo_acum + catalogo[lid]['DURACAO_MIN'] <= 260)
            ]
            if not validos:
                break

            if escolhidos:
                dist_ant = catalogo[escolhidos[-1]]['DISTANCIA_CENTRO_KM']
                pesos = [1.0 / (1.0 + abs(catalogo[lid]['DISTANCIA_CENTRO_KM'] - dist_ant)) for lid in validos]
                proximo = random.choices(validos, weights=pesos, k=1)[0]
            else:
                proximo = random.choice(validos)

            escolhidos.append(proximo)
            gasto_acum += catalogo[proximo]['CUSTO_REAIS']
            tempo_acum += catalogo[proximo]['DURACAO_MIN']

        if len(escolhidos) < 2:
            continue

        orc_tok_real, _ = bucket_orcamento(gasto_acum)
        seq_tokens = (
            '<BOS>', f'<REG_{reg}>', orc_tok_real, f'<TURNO_{turno}>', f'<PREF_{pref}>',
            *[f'<LOC_{lid:03d}>' for lid in escolhidos], '<EOS>'
        )
        sequencias_unicas.add(seq_tokens)

    lista_unicas = sorted(list(sequencias_unicas))
    random.shuffle(lista_unicas)

    pad_idx = token_to_idx['<PAD>']
    seqs_ids = []
    for seq_tok in lista_unicas:
        ids = [token_to_idx[t] for t in seq_tok]
        ids = ids[:max_len] + [pad_idx] * max(0, max_len - len(ids))
        seqs_ids.append(ids)

    # Divisão estrita 80% Treino / 10% Validação / 10% Teste Reservado
    n_total = len(seqs_ids)
    n_train = int(0.80 * n_total)
    n_val = int(0.10 * n_total)

    train_seqs = seqs_ids[:n_train]
    val_seqs = seqs_ids[n_train:n_train + n_val]
    test_seqs = seqs_ids[n_train + n_val:]

    # Garantia formal de interseção zero (Anti-Leakage)
    set_train = {tuple(s) for s in train_seqs}
    set_val = {tuple(s) for s in val_seqs}
    set_test = {tuple(s) for s in test_seqs}
    assert len(set_train & set_val) == 0, "Vazamento Treino-Validação!"
    assert len(set_train & set_test) == 0, "Vazamento Treino-Teste!"
    assert len(set_val & set_test) == 0, "Vazamento Validação-Teste!"

    # --- CAMADA CURATED ---
    torch.save({
        'train': train_seqs, 'val': val_seqs, 'test': test_seqs,
        'vocab': vocab, 'token_to_idx': token_to_idx, 'idx_to_token': idx_to_token
    }, 'data/curated/dataset_splits.pt')

    manifesto = {
        'projeto': 'MiniGPT-Teresina',
        'gerado_em': datetime.now().isoformat(),
        'seed': SEED,
        'camadas': {
            'raw': {'arquivo': raw_path, 'sha256': sha256_arquivo(raw_path), 'registros': len(df)},
            'processed': {'arquivo': processed_parquet, 'sha256': sha256_arquivo(processed_parquet), 'registros': len(df)},
            'curated': {
                'arquivo': 'data/curated/dataset_splits.pt',
                'total_sequencias_unicas': n_total,
                'split_80_10_10': {'train': len(train_seqs), 'val': len(val_seqs), 'test': len(test_seqs)},
                'intersecao_treino_teste': 0,
                'vocab_size': len(vocab),
                'batch_size_justificativa': 'Batch=64 equilibra variância estocástica do gradiente em ~64 passos/época e eficiência L2 em CPU.'
            }
        }
    }
    with open('data/curated/manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifesto, f, indent=2, ensure_ascii=False)

    print(f"[DADOS] Camadas RAW/PROCESSED/CURATED salvas. Sequências únicas: {n_total} "
          f"(Treino={len(train_seqs)}, Val={len(val_seqs)}, Teste={len(test_seqs)} | Vazamento=0).")
    return df, catalogo, vocab, token_to_idx, idx_to_token, train_seqs, val_seqs, test_seqs

# ==============================================================================
# 2. MODELOS: BASELINE BIGRAMA + MINIGPT TRANSFORMER
# ==============================================================================
class BigramaBaseline:
    """Modelo estatístico de ordem 1 P(y_t | y_{t-1}) com suavização de Laplace."""
    def __init__(self, vocab_size: int, pad_idx: int, alpha: float = 0.1):
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.alpha = alpha
        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        self.probs = None

    def fit(self, train_seqs: list[list[int]]):
        for seq in train_seqs:
            for t in range(len(seq) - 1):
                u, v = seq[t], seq[t + 1]
                if v != self.pad_idx:
                    self.counts[u, v] += 1.0
        numerador = self.counts + self.alpha
        self.probs = numerador / numerador.sum(axis=1, keepdims=True)

    def avaliar_loss(self, test_seqs: list[list[int]]) -> tuple[float, float]:
        nll, total_tokens = 0.0, 0
        for seq in test_seqs:
            for t in range(len(seq) - 1):
                u, v = seq[t], seq[t + 1]
                if v != self.pad_idx:
                    nll -= math.log(max(self.probs[u, v], 1e-12))
                    total_tokens += 1
        loss = nll / total_tokens
        return loss, math.exp(loss)

    def gerar_roteiro(self, prompt_ids: list[int], idx_to_token: dict, max_novos: int = 6) -> list[str]:
        seq = list(prompt_ids)
        for _ in range(max_novos):
            atual = seq[-1]
            p = self.probs[atual].copy()
            for idx, tok in idx_to_token.items():
                if tok != '<EOS>' and not tok.startswith('<LOC_'):
                    p[idx] = 0.0
                if idx in seq and tok.startswith('<LOC_'):
                    p[idx] = 0.0
            if p.sum() == 0:
                break
            p /= p.sum()
            prox = int(np.random.choice(self.vocab_size, p=p))
            seq.append(prox)
            if idx_to_token[prox] == '<EOS>':
                break
        return [idx_to_token[i] for i in seq]

class RoteirosDataset(Dataset):
    def __init__(self, sequencias: list[list[int]]):
        self.data = torch.tensor(sequencias, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        return seq[:-1], seq[1:]

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len)
        self.register_buffer('causal_mask', mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class MiniGPT_Teresina(nn.Module):
    def __init__(self, vocab_size: int, pad_idx: int = 0, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 128, max_len: int = 12, dropout: float = 0.1):
        super().__init__()
        self.pad_idx = pad_idx
        self.max_len = max_len
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_len, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.token_embedding(idx) + self.pos_embedding(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=self.pad_idx)
        return logits, loss

    @torch.no_grad()
    def gerar_roteiro_ids(self, prompt_ids: list[int], idx_to_token: dict, temperatura: float = 0.6, max_novos: int = 6) -> list[str]:
        self.eval()
        idx = torch.tensor([prompt_ids], dtype=torch.long)
        vocab_size = len(idx_to_token)
        for _ in range(max_novos):
            logits, _ = self(idx[:, -self.max_len:])
            logits_ult = logits[:, -1, :] / temperatura
            for t_idx in range(vocab_size):
                tok_nome = idx_to_token[t_idx]
                if tok_nome != '<EOS>' and not tok_nome.startswith('<LOC_'):
                    logits_ult[0, t_idx] = float('-inf')
                if t_idx in idx[0].tolist() and tok_nome.startswith('<LOC_'):
                    logits_ult[0, t_idx] = float('-inf')
            probs = F.softmax(logits_ult, dim=-1)
            prox = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, prox), dim=1)
            if idx_to_token[prox.item()] == '<EOS>':
                break
        return [idx_to_token[i] for i in idx[0].tolist()]

# ==============================================================================
# 3. FUNÇÃO DE AVALIAÇÃO DE REGRAS NO CONJUNTO DE TESTE RESERVADO
# ==============================================================================
def avaliar_regras_teste(gerador_fn, test_seqs: list[list[int]], idx_to_token: dict, catalogo: dict) -> dict:
    tetos = {'<ORC_GRATUITO>': 0, '<ORC_ATE_30>': 30, '<ORC_ATE_60>': 60, '<ORC_ATE_100>': 100, '<ORC_ACIMA_100>': 250}
    total = len(test_seqs)
    ok_reg, ok_turno, ok_orc, ok_todas, vazios = 0, 0, 0, 0, 0

    for seq in test_seqs:
        prompt_ids = seq[:5]  # <BOS>, <REG>, <ORC>, <TURNO>, <PREF>
        reg_esp = idx_to_token[prompt_ids[1]].replace('<REG_', '').replace('>', '')
        orc_esp = idx_to_token[prompt_ids[2]]
        turno_esp = idx_to_token[prompt_ids[3]].replace('<TURNO_', '').replace('>', '')

        gerada = gerador_fn(prompt_ids)
        locs = [int(t[5:8]) for t in gerada if t.startswith('<LOC_')]
        if not locs:
            vazios += 1
            continue

        r_ok = all(catalogo[l]['REGIÃO'] == reg_esp for l in locs)
        c_ok = sum(catalogo[l]['CUSTO_REAIS'] for l in locs) <= tetos[orc_esp]

        def chk_t(tl, td):
            if tl == 'INTEGRAL': return True
            if td == 'MANHA': return tl in ['MANHÃ', 'MANHÃ/TARDE']
            if td == 'TARDE': return tl in ['MANHÃ/TARDE', 'TARDE/NOITE']
            return tl in ['TARDE/NOITE', 'NOITE']

        t_ok = all(chk_t(catalogo[l]['TURNO'], turno_esp) for l in locs)
        ok_reg += int(r_ok)
        ok_turno += int(t_ok)
        ok_orc += int(c_ok)
        ok_todas += int(r_ok and t_ok and c_ok)

    return {
        'vazios': vazios,
        'regiao_pct': 100.0 * ok_reg / total,
        'turno_pct': 100.0 * ok_turno / total,
        'orcamento_pct': 100.0 * ok_orc / total,
        'todas_regras_pct': 100.0 * ok_todas / total
    }

# ==============================================================================
# 4. EXECUÇÃO DO BASELINE + 3 EXPERIMENTOS COM MLFLOW
# ==============================================================================
if __name__ == '__main__':
    df, catalogo, vocab, token_to_idx, idx_to_token, train_seqs, val_seqs, test_seqs = preparar_camadas_dados()
    vocab_size = len(vocab)
    pad_idx = token_to_idx['<PAD>']

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MiniGPT_Teresina_Rubrica")

    resultados_tabela = []

    # --- RUN 0: BASELINE BIGRAMA ---
    with mlflow.start_run(run_name="00_Baseline_Bigrama_Markov"):
        t0 = time.time()
        baseline = BigramaBaseline(vocab_size=vocab_size, pad_idx=pad_idx, alpha=0.1)
        baseline.fit(train_seqs)
        test_loss, test_ppl = baseline.avaliar_loss(test_seqs)
        regras_b = avaliar_regras_teste(
            lambda p: baseline.gerar_roteiro(p, idx_to_token), test_seqs, idx_to_token, catalogo
        )
        dur = time.time() - t0
        mlflow.log_params({"modelo": "Bigrama_Markov", "suavizacao_laplace": 0.1})
        mlflow.log_metrics({
            "test_loss": test_loss, "test_perplexity": test_ppl,
            "test_todas_regras_pct": regras_b['todas_regras_pct'],
            "test_regiao_pct": regras_b['regiao_pct'],
            "test_turno_pct": regras_b['turno_pct'],
            "test_orcamento_pct": regras_b['orcamento_pct']
        })
        resultados_tabela.append({
            "Experimento": "0. Baseline (Bigrama)",
            "Params": 0,
            "Melhor Epoca": "-",
            "Val Loss": "-",
            "Test Loss": round(test_loss, 4),
            "Test PPL": round(test_ppl, 2),
            "Regiao (%)": round(regras_b['regiao_pct'], 1),
            "Turno (%)": round(regras_b['turno_pct'], 1),
            "Orcamento (%)": round(regras_b['orcamento_pct'], 1),
            "Todas Regras (%)": round(regras_b['todas_regras_pct'], 1)
        })
        print(f"[BASELINE] Test Loss: {test_loss:.4f} | PPL: {test_ppl:.2f} | Todas Regras: {regras_b['todas_regras_pct']:.1f}%")

    # --- CONFIGURAÇÃO DOS 3 EXPERIMENTOS TRANSFORMER ---
    experimentos = [
        {"nome": "EXP1_MiniGPT_d64_L2_AdamW", "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 128, "lr": 3e-3, "wd": 0.0, "clip": 0.0, "epochs": 30},
        {"nome": "EXP2_MiniGPT_d64_L3_AdamW", "d_model": 64, "n_heads": 4, "n_layers": 3, "d_ff": 128, "lr": 2e-3, "wd": 1e-2, "clip": 1.0, "epochs": 30},
        {"nome": "EXP3_MiniGPT_d128_L2_AdamW", "d_model": 128, "n_heads": 4, "n_layers": 2, "d_ff": 256, "lr": 2e-3, "wd": 1e-2, "clip": 1.0, "epochs": 30},
    ]

    train_loader = DataLoader(RoteirosDataset(train_seqs), batch_size=64, shuffle=True)
    val_loader = DataLoader(RoteirosDataset(val_seqs), batch_size=64, shuffle=False)
    test_loader = DataLoader(RoteirosDataset(test_seqs), batch_size=64, shuffle=False)

    melhor_geral_loss = float('inf')
    curvas_val = {}

    for cfg in experimentos:
        torch.manual_seed(SEED)
        with mlflow.start_run(run_name=cfg["nome"]):
            model = MiniGPT_Teresina(
                vocab_size=vocab_size, pad_idx=pad_idx, d_model=cfg["d_model"],
                n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"], max_len=12
            )
            n_params = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

            mlflow.log_params({k: v for k, v in cfg.items() if k != "nome"})
            mlflow.log_param("n_params", n_params)

            best_val = float('inf')
            best_ep = 1
            ckpt_temp = f"ckpt_{cfg['nome']}.pt"
            hist_v = []

            for ep in range(1, cfg["epochs"] + 1):
                model.train()
                tr_loss, tr_b = 0.0, 0
                for x, y in train_loader:
                    optimizer.zero_grad()
                    _, loss = model(x, y)
                    loss.backward()
                    if cfg["clip"] > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                    optimizer.step()
                    tr_loss += loss.item()
                    tr_b += 1

                model.eval()
                vl_loss, vl_b = 0.0, 0
                with torch.no_grad():
                    for xv, yv in val_loader:
                        _, lv = model(xv, yv)
                        vl_loss += lv.item()
                        vl_b += 1

                tr_m = tr_loss / tr_b
                vl_m = vl_loss / vl_b
                hist_v.append(vl_m)
                mlflow.log_metrics({"train_loss": tr_m, "val_loss": vl_m}, step=ep)

                if vl_m < best_val:
                    best_val = vl_m
                    best_ep = ep
                    torch.save(model.state_dict(), ckpt_temp)

            # Avaliação única final no Conjunto de Teste Reservado
            model.load_state_dict(torch.load(ckpt_temp, weights_only=True))
            model.eval()
            ts_loss, ts_b = 0.0, 0
            with torch.no_grad():
                for xt, yt in test_loader:
                    _, lt = model(xt, yt)
                    ts_loss += lt.item()
                    ts_b += 1
            test_loss = ts_loss / ts_b
            test_ppl = math.exp(test_loss)

            regras = avaliar_regras_teste(
                lambda p: model.gerar_roteiro_ids(p, idx_to_token, temperatura=0.6),
                test_seqs, idx_to_token, catalogo
            )

            mlflow.log_metrics({
                "best_epoch": best_ep,
                "best_val_loss": best_val,
                "test_loss": test_loss,
                "test_perplexity": test_ppl,
                "test_todas_regras_pct": regras['todas_regras_pct'],
                "test_regiao_pct": regras['regiao_pct'],
                "test_turno_pct": regras['turno_pct'],
                "test_orcamento_pct": regras['orcamento_pct']
            })
            mlflow.log_artifact(ckpt_temp)
            mlflow.log_artifact("data/curated/manifest.json")

            curvas_val[cfg["nome"]] = hist_v
            resultados_tabela.append({
                "Experimento": cfg["nome"],
                "Params": n_params,
                "Melhor Epoca": best_ep,
                "Val Loss": round(best_val, 4),
                "Test Loss": round(test_loss, 4),
                "Test PPL": round(test_ppl, 2),
                "Regiao (%)": round(regras['regiao_pct'], 1),
                "Turno (%)": round(regras['turno_pct'], 1),
                "Orcamento (%)": round(regras['orcamento_pct'], 1),
                "Todas Regras (%)": round(regras['todas_regras_pct'], 1)
            })
            print(f"[{cfg['nome']}] Params={n_params:,} | BestEp={best_ep:02d} | Val={best_val:.4f} | "
                  f"Test={test_loss:.4f} (PPL={test_ppl:.2f}) | Regras={regras['todas_regras_pct']:.1f}%")

            if test_loss < melhor_geral_loss and cfg["d_model"] == 64 and cfg["n_layers"] == 2:
                melhor_geral_loss = test_loss
                shutil.copy2(ckpt_temp, "minigpt_teresina.pt")

    df_res = pd.DataFrame(resultados_tabela)
    df_res.to_csv("resultados_experimentos.csv", index=False)
    print("\n=== TABELA COMPARATIVA FINAL (CONJUNTO DE TESTE RESERVADO) ===")
    print(df_res.to_string(index=False))

    # Gráfico comparativo para slides
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for nome, curva in curvas_val.items():
        axes[0].plot(range(1, len(curva) + 1), curva, label=nome, linewidth=2)
    axes[0].set_title(r"Curvas de Validação (Sem Vazamento de Dados)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    nomes_bar = [r["Experimento"] for r in resultados_tabela]
    regras_bar = [r["Todas Regras (%)"] for r in resultados_tabela]
    cores = ["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd"]
    bars = axes[1].bar(nomes_bar, regras_bar, color=cores)
    axes[1].set_title("Cumprimento de Todas as Regras no Teste (%)")
    axes[1].set_ylabel("Acurácia Estrutural (%)")
    axes[1].set_ylim(0, 110)
    axes[1].tick_params(axis='x', rotation=15)
    for b, v in zip(bars, regras_bar):
        axes[1].text(b.get_x() + b.get_width()/2, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("comparativo_experimentos_rubrica.png", dpi=180)
    print("\nGráfico salvo em 'comparativo_experimentos_rubrica.png' e runs registrados em './mlruns'.")


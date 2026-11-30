import os
import random
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ==============================================================================
# 1. REPRODUTIBILIDADE E CARREGAMENTO DA BASE DE DADOS
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Ajuste o nome do arquivo se estiver rodando localmente como 'BASE DE DADOS IA_2.xlsx'
ARQUIVO_PLANILHA = 'BASE DE DADOS IA_2.xlsx' if os.path.exists('BASE DE DADOS IA_2.xlsx') else 'BASE DE DADOS IA.xlsx'

df = pd.read_excel(ARQUIVO_PLANILHA, sheet_name='Planilha1')
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].astype(str).str.strip()

assert df['ID'].nunique() == len(df), "Erro: IDs duplicados detectados!"
assert df.isna().sum().sum() == 0, "Erro: Valores nulos detectados!"

# Dicionário de consulta rápida por ID (1 a 136)
catalogo = df.set_index('ID').to_dict(orient='index')

# ==============================================================================
# 2. VOCABULÁRIO DE TOKENS (CONTROLE + CONDIÇÕES + 136 PONTOS DE TERESINA)
# ==============================================================================
TOKENS_ESPECIAIS = ['<PAD>', '<BOS>', '<EOS>']
TOKENS_REGIAO = [f'<REG_{r}>' for r in sorted(df['REGIÃO'].unique())]
TOKENS_ORCAMENTO = ['<ORC_GRATUITO>', '<ORC_ATE_30>', '<ORC_ATE_60>', '<ORC_ATE_100>', '<ORC_ACIMA_100>']
TOKENS_TURNO = ['<TURNO_MANHA>', '<TURNO_TARDE>', '<TURNO_NOITE>']
TOKENS_PREF = ['<PREF_CULTURA_PARQUE>', '<PREF_GASTRONOMIA>', '<PREF_MISTO>']
TOKENS_LOCAIS = [f'<LOC_{i:03d}>' for i in df['ID'].tolist()]

VOCAB = TOKENS_ESPECIAIS + TOKENS_REGIAO + TOKENS_ORCAMENTO + TOKENS_TURNO + TOKENS_PREF + TOKENS_LOCAIS
token_to_idx = {tok: idx for idx, tok in enumerate(VOCAB)}
idx_to_token = {idx: tok for tok, idx in token_to_idx.items()}
VOCAB_SIZE = len(VOCAB)
PAD_IDX = token_to_idx['<PAD>']
BOS_IDX = token_to_idx['<BOS>']
EOS_IDX = token_to_idx['<EOS>']

def formatar_token(tok: str) -> str:
    if tok.startswith('<LOC_'):
        loc_id = int(tok.replace('<LOC_', '').replace('>', ''))
        info = catalogo[loc_id]
        return f"{info['NOME']} (R$ {info['CUSTO_REAIS']}, {info['DURACAO_MIN']}min, {info['CATEGORIA']})"
    return tok

# ==============================================================================
# 3. GERADOR SINTÉTICO BALANCEADO DE ROTEIROS (APRENDIZADO DA DISTRIBUIÇÃO)
# ==============================================================================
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
    else:
        return '<ORC_ACIMA_100>', 250

def gerar_dataset_roteiros(n_amostras: int = 5000, max_len: int = 11) -> list[list[int]]:
    regioes = sorted(df['REGIÃO'].unique())
    turnos = ['MANHA', 'TARDE', 'NOITE']
    prefs = ['CULTURA_PARQUE', 'GASTRONOMIA', 'MISTO']
    orcamentos_alvo = [0, 30, 60, 100, 180]

    sequencias = []
    tentativas = 0
    while len(sequencias) < n_amostras and tentativas < n_amostras * 20:
        tentativas += 1
        reg = random.choice(regioes)
        turno = random.choice(turnos)
        pref = random.choice(prefs)
        orc_val = random.choice(orcamentos_alvo)
        orc_tok, teto_gasto = bucket_orcamento(orc_val)

        # Filtra candidatos da região e turno compatíveis e dentro do teto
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
        escolhidos = []
        gasto_acum = 0
        tempo_acum = 0
        limite_tempo = 260  # Máximo ~4h20 de passeio por turno

        for passo in range(n_paradas):
            # Estratificação para compensar desbalanceamento (65.4% gastronomia)
            if pref == 'CULTURA_PARQUE':
                pool = nao_gastro if (nao_gastro and passo < n_paradas - 1) else (nao_gastro + gastro)
            elif pref == 'GASTRONOMIA':
                pool = gastro if (gastro and passo >= 1) else (nao_gastro + gastro)
            else:  # MISTO: alterna passeio/cultura com gastronomia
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
                and (tempo_acum + catalogo[lid]['DURACAO_MIN'] <= limite_tempo)
            ]
            if not validos:
                break

            # Ordenação suave por proximidade geográfica da parada anterior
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

        # Valida coerência do bucket de orçamento gerado
        orc_tok_real, _ = bucket_orcamento(gasto_acum)
        seq_tokens = [
            '<BOS>',
            f'<REG_{reg}>',
            orc_tok_real,
            f'<TURNO_{turno}>',
            f'<PREF_{pref}>',
            *[f'<LOC_{lid:03d}>' for lid in escolhidos],
            '<EOS>'
        ]
        ids = [token_to_idx[t] for t in seq_tokens]
        ids = ids[:max_len] + [PAD_IDX] * max(0, max_len - len(ids))
        sequencias.append(ids)

    return sequencias

class RoteirosDataset(Dataset):
    def __init__(self, sequencias: list[list[int]]):
        self.data = torch.tensor(sequencias, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        # Entrada x: tokens [0 .. T-2] | Alvo y: tokens [1 .. T-1] (próximo token)
        return seq[:-1], seq[1:]

# ==============================================================================
# 4. ARQUITETURA MATEMÁTICA: MINI-TRANSFORMER DECODER-ONLY (PYTORCH PURO)
# ==============================================================================
class CausalSelfAttention(nn.Module):
    """
    Implementação explícita da Atenção Escalonada por Produto Escalar com Máscara Causal:
        Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + M) @ V
    """
    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projeções lineares (Perceptrons sem viés) para Query, Key e Value
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Máscara triangular inferior M: impede olhar para tokens futuros (t+1, t+2...)
        mask = torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len)
        self.register_buffer('causal_mask', mask)
        self.last_attn_weights = None  # Armazena pesos de atenção para visualização

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        # 1. Projeções lineares Q, K, V divididas em n_heads
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # 2. Produto escalar escalonado por sqrt(d_k) para estabilizar variância
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 3. Aplicação da máscara causal (-inf nas posições futuras)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))

        # 4. Softmax nas linhas para obter matriz estocástica de pesos de atenção
        attn_weights = F.softmax(scores, dim=-1)
        self.last_attn_weights = attn_weights.detach().cpu()
        attn_weights = self.dropout(attn_weights)

        # 5. Combinação linear dos valores V e projeção de saída
        out = (attn_weights @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        # Perceptron Multicamadas (FFN): FFN(h) = GELU(h W1 + b1) W2 + b2
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # Conexão residual 1
        x = x + self.ffn(self.ln2(x))   # Conexão residual 2
        return x

class MiniGPT_Teresina(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 128, max_len: int = 12, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_len, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        # Camada linear final (Perceptron de saída) gerando logits z in R^{|V|}
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.token_embedding(idx) + self.pos_embedding(pos)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # Dimensão: (B, T, VOCAB_SIZE)

        loss = None
        if targets is not None:
            # Entropia Cruzada (Log-Verossimilhança Negativa) ignorando <PAD>
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=PAD_IDX
            )
        return logits, loss

    @torch.no_grad()
    def gerar_roteiro(self, regiao: str, orcamento_tok: str, turno: str, pref: str,
                      temperatura: float = 0.7, max_novos_tokens: int = 6):
        self.eval()
        prompt_tokens = ['<BOS>', f'<REG_{regiao}>', orcamento_tok, f'<TURNO_{turno}>', f'<PREF_{pref}>']
        idx = torch.tensor([[token_to_idx[t] for t in prompt_tokens]], dtype=torch.long)

        passos_detalhados = []
        for _ in range(max_novos_tokens):
            idx_cond = idx[:, -self.max_len:]
            logits, _ = self(idx_cond)
            # Logits do último passo temporal escalonados pela temperatura tau
            logits_ultimo = logits[:, -1, :] / temperatura

            # Bloqueia tokens inválidos na geração (controle/condição ou repetição)
            for t_idx in range(VOCAB_SIZE):
                tok_nome = idx_to_token[t_idx]
                if tok_nome != '<EOS>' and not tok_nome.startswith('<LOC_'):
                    logits_ultimo[0, t_idx] = float('-inf')
                if t_idx in idx[0].tolist() and tok_nome.startswith('<LOC_'):
                    logits_ultimo[0, t_idx] = float('-inf')

            # Distribuição de probabilidade via Softmax
            probs = F.softmax(logits_ultimo, dim=-1)
            proximo_idx = torch.multinomial(probs, num_samples=1)
            tok_escolhido = idx_to_token[proximo_idx.item()]

            # Registra Top-5 probabilidades da Softmax neste passo
            top5_probs, top5_indices = torch.topk(probs[0], k=5)
            passos_detalhados.append({
                'escolhido': tok_escolhido,
                'prob_escolhido': probs[0, proximo_idx.item()].item(),
                'top5': [(idx_to_token[i.item()], p.item()) for i, p in zip(top5_indices, top5_probs)]
            })

            idx = torch.cat((idx, proximo_idx), dim=1)
            if tok_escolhido == '<EOS>':
                break

        return [idx_to_token[i] for i in idx[0].tolist()], passos_detalhados

# ==============================================================================
# 5. TREINAMENTO, REGISTRO DE GRADIENTES E DIAGNÓSTICO MATEMÁTICO
# ==============================================================================
if __name__ == '__main__':
    print(f"Vocabulário construído com |V| = {VOCAB_SIZE} tokens.")
    sequencias = gerar_dataset_roteiros(n_amostras=5000, max_len=11)
    print(f"Sequências de treinamento geradas: {len(sequencias)}")

    split = int(0.9 * len(sequencias))
    train_ds = RoteirosDataset(sequencias[:split])
    val_ds = RoteirosDataset(sequencias[split:])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    model = MiniGPT_Teresina(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=12)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total de parâmetros treináveis do MiniGPT_Teresina: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    EPOCHS = 35
    hist_train_loss, hist_val_loss, hist_grad_norm = [], [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_grad, n_batches = 0.0, 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()

            # Calcula a norma L2 global dos gradientes antes da atualização do Adam
            grad_norm = torch.sqrt(sum(p.grad.norm(2) ** 2 for p in model.parameters() if p.grad is not None)).item()
            optimizer.step()

            total_loss += loss.item()
            total_grad += grad_norm
            n_batches += 1

        model.eval()
        val_loss, val_batches = 0.0, 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                _, l_v = model(x_v, y_v)
                val_loss += l_v.item()
                val_batches += 1

        hist_train_loss.append(total_loss / n_batches)
        hist_val_loss.append(val_loss / val_batches)
        hist_grad_norm.append(total_grad / n_batches)

        if hist_val_loss[-1] == min(hist_val_loss):
            torch.save(model.state_dict(), 'minigpt_teresina.pt')
            melhor_epoca = epoch

        if epoch in [1, 5, 10, 20, 35]:
            print(f"Época {epoch:02d}/{EPOCHS} | Train Loss: {hist_train_loss[-1]:.4f} | "
                  f"Val Loss: {hist_val_loss[-1]:.4f} | Perplexidade: {math.exp(hist_val_loss[-1]):.2f} | "
                  f"||Grad||_2: {hist_grad_norm[-1]:.4f}")

    model.load_state_dict(torch.load('minigpt_teresina.pt', weights_only=True))
    model.eval()
    print(f"Melhor época (validação): {melhor_epoca} | Val Loss: {min(hist_val_loss):.4f}")

    # Demonstração de Geração Autoregressiva
    print("\n--- EXEMPLO DE ROTEIRO GERADO (ZONA LESTE | ATÉ R$ 100 | TARDE | MISTO | tau=0.6) ---")
    seq_gerada, detalhes = model.gerar_roteiro('LESTE', '<ORC_ATE_100>', 'TARDE', 'MISTO', temperatura=0.6)
    custo_total, duracao_total = 0, 0
    for passo_idx, tok in enumerate(seq_gerada):
        if tok.startswith('<LOC_'):
            lid = int(tok.replace('<LOC_', '').replace('>', ''))
            custo_total += catalogo[lid]['CUSTO_REAIS']
            duracao_total += catalogo[lid]['DURACAO_MIN']
        print(f"  t={passo_idx}: {formatar_token(tok)}")
    print(f"Resumo do Roteiro Gerado -> Custo Total: R$ {custo_total} | Duração Total: {duracao_total} min")

    # ==========================================================================
    # 6. GERAÇÃO DO PAINEL VISUAL PARA APRESENTAÇÃO ACADÊMICA
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('MiniGPT-Teresina: Diagnóstico Matemático do Treinamento e Inferência', fontsize=14, fontweight='bold')

    # Gráfico 1: Curva de Entropia Cruzada (Cross-Entropy Loss)
    ax = axes[0, 0]
    ax.plot(range(1, EPOCHS + 1), hist_train_loss, label='Treino (Cross-Entropy)', color='#1f77b4', linewidth=2)
    ax.plot(range(1, EPOCHS + 1), hist_val_loss, label='Validação (Cross-Entropy)', color='#ff7f0e', linestyle='--', linewidth=2)
    ax.set_title(r'1. Minimização da Função de Perda $\mathcal{L}(\theta)$')
    ax.set_xlabel('Época')
    ax.set_ylabel('Cross-Entropy Loss')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Gráfico 2: Norma L2 do Gradiente durante o Backpropagation
    ax = axes[0, 1]
    ax.plot(range(1, EPOCHS + 1), hist_grad_norm, color='#2ca02c', linewidth=2)
    ax.set_title(r'2. Norma L2 dos Gradientes $\|\nabla_\theta \mathcal{L}\|_2$')
    ax.set_xlabel('Época')
    ax.set_ylabel('Norma Euclidiana do Gradiente')
    ax.grid(True, alpha=0.3)

    # Gráfico 3: Matriz de Atenção Causal (Cabeça 0, Última Camada)
    ax = axes[1, 0]
    attn_matrix = model.blocks[-1].attn.last_attn_weights[0, 0].numpy()
    labels_curtos = [t.replace('<', '').replace('>', '') for t in seq_gerada[:-1]]
    n_t = len(labels_curtos)
    im = ax.imshow(attn_matrix[:n_t, :n_t], cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n_t))
    ax.set_yticks(range(n_t))
    ax.set_xticklabels(labels_curtos, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels_curtos, fontsize=8)
    ax.set_title(r'3. Matriz de Atenção Causal $\text{softmax}(QK^T/\sqrt{d_k} + M)$')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Gráfico 4: Distribuição Softmax na Escolha da 1ª Parada
    ax = axes[1, 1]
    top5_p1 = detalhes[0]['top5']
    nomes_p1 = [formatar_token(t).split(' (')[0][:26] for t, _ in top5_p1]
    probs_p1 = [p * 100 for _, p in top5_p1]
    bars = ax.barh(nomes_p1[::-1], probs_p1[::-1], color='#9467bd')
    ax.set_title(r'4. Distribuição Softmax ($\tau=0.6$) na 1ª Parada')
    ax.set_xlabel('Probabilidade (%)')
    ax.set_xlim(0, max(probs_p1) * 1.2)
    for bar, p_val in zip(bars, probs_p1[::-1]):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height()/2, f'{p_val:.1f}%', va='center', fontsize=9)
    ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('diagnostico_treinamento_ia.png', dpi=180)
    print("Gráfico salvo em 'diagnostico_treinamento_ia.png'")

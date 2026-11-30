# MiniGPT-Teresina: IA Generativa de Roteiros Turísticos

Modelo **Decoder-Only Transformer** implementado em PyTorch puro (`87.168` parâmetros na configuração base) para geração autoregressiva condicionada de roteiros turísticos em Teresina (PI).

## Estrutura do Projeto

- `data/raw/`: Base tabular imutável (`BASE DE DADOS IA_2.xlsx`, 136 pontos turísticos).
- `data/processed/`: Catálogo higienizado e validado por esquema (`catalogo_teresina.parquet` e `.csv`).
- `data/curated/`: Splits sem vazamento (`80%` treino, `10%` validação, `10%` teste reservado) e `manifest.json` com hashes SHA-256.
- `roteiros_teresina_pipeline.py`: Arquitetura matemática do Transformer (Atenção Causal, LayerNorm, FFN GELU) e treinamento base.
- `executar_rubrica_completa.py`: Pipeline reprodutível com Baseline Bigrama, 3 experimentos Transformer, rastreamento no **MLflow** (`sqlite:///mlflow.db`) e avaliação no teste reservado.
- `app.py`: Interface interativa em **Streamlit** com extração semântica e visualização da distribuição Softmax.
- `api.py`: Serviço REST em **FastAPI** com endpoints `/health` e `/gerar`.
- `test_pipeline.py`: Suíte de testes automatizados com **Pytest**.

## Como Executar

1. **Ativar ambiente e instalar dependências:**
   ```bash
   pip install -r requirements.txt
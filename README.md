# MiniGPT-Teresina: IA Generativa de Roteiros Turísticos

Modelo **Decoder-Only Transformer** em PyTorch (87.168 parâmetros na configuração escolhida, EXP1) que gera,
de forma autorregressiva e condicionada, roteiros turísticos em Teresina (PI). O roteiro é sorteado token a token
pela distribuição softmax, a partir de 4 tokens de controle: região, faixa de gasto, turno e preferência.

---

## 1. Dados, origem, licença e os 5 Vs

* **Origem dos dados:** catálogo de **136 lugares reais** de Teresina (zonas Norte, Sul, Leste, Sudeste e Centro),
  levantado e preenchido pelo autor. **Custos, durações e turnos são estimativas** e podem mudar; devem ser
  reconferidos antes de qualquer uso real.
* **Licenciamento:**
  * Base de dados (`data/`): Creative Commons Attribution 4.0 (CC BY 4.0).
  * Código-fonte, pipeline e modelos (`*.py`, `Dockerfile`): MIT.
* **Os 5 Vs:**
  * **Volume:** 136 lugares expandidos em **8.000 roteiros únicos** (6.400 treino / 800 validação / 800 teste)
    sobre um vocabulário fechado de **155 tokens** (3 especiais, 5 regiões, 5 faixas de gasto, 3 turnos,
    3 preferências e 136 lugares).
  * **Velocidade:** cada experimento de 30 épocas levou de **56 a 88 segundos** em CPU (timestamps do MLflow).
    A geração de um roteiro leva alguns milissegundos em CPU; meça na sua máquina com `python medir_latencia.py`.
  * **Variedade:** dados tabulares (`.xlsx`, `.parquet`, `.csv`), entrada em texto livre (interpretada por regras
    de palavras-chave) e tensores sequenciais (`.pt`).
  * **Veracidade:** esquema validado, zero valores ausentes, sequências deduplicadas e **hashes SHA-256**
    registrados em `data/curated/manifest.json`.
  * **Valor:** planejamento turístico que respeita ao mesmo tempo orçamento, turno, região e preferência.

---

## 2. Arquitetura medalhão e cuidado anti-vazamento

* `data/raw/`: planilha original (`BASE DE DADOS IA_2.xlsx`), versionada com **DVC**.
* `data/processed/`: catálogo validado (`catalogo_teresina.parquet` e `.csv`).
* `data/curated/`: partições (`dataset_splits.pt`) e manifesto de auditoria (`manifest.json`).
* **Limitação metodológica:** os roteiros são **sintéticos**, gerados por amostragem sob regras de domínio. Não há
  sequências idênticas entre treino, validação e teste (`intersecao_treino_teste = 0`), mas as partições
  compartilham os mesmos 136 lugares e as mesmas regras, o que cria acoplamento entre elas. Em produção,
  recomenda-se dividir por entidade ou usuário e usar logs reais de navegação. A rede aprende as regras que
  definimos; não descobre regras novas.

---

## 3. Experimentos e MLflow

Comparação reproduzível (`SEED = 42`, `sqlite:///mlflow.db`, exportada em `mlflow_runs_export.csv`) entre um
**baseline bigrama (Markov)** e três configurações do MiniGPT. Cada experimento foi executado duas vezes e deu
resultados idênticos.

| Modelo | Parâmetros | Otimização | Melhor época | Perplexidade (teste) |
| :--- | :---: | :--- | :---: | :---: |
| Baseline bigrama | — | Contagem com suavização de Laplace (α = 0,1) | — | 9,29 |
| **EXP1** (`d=64, L=2`) | **87.168** | Adam, lr 3e-3, **sem** weight decay e **sem** clipping | 16 | 4,73 |
| EXP2 (`d=64, L=3`) | 120.384 | AdamW, lr 2e-3, wd 0,01, clipping 1,0 | 15 | 4,72 |
| EXP3 (`d=128, L=2`) | 305.408 | AdamW, lr 2e-3, wd 0,01, clipping 1,0 | 11 | 4,66 |

Adesão às regras no **modelo puro** (sem máscara), em 800 contextos do conjunto de teste:

| Modelo | Região | Turno | Orçamento | **Todas as regras** |
| :--- | :---: | :---: | :---: | :---: |
| Baseline bigrama | 17,1% | 64,5% | 64,4% | 9,4% |
| **EXP1** | 100% | 99,6% | 97,3% | **96,9%** |
| EXP2 | 100% | 99,3% | 97,4% | 96,6% |
| EXP3 | 99,8% | 99,5% | 95,4% | 94,6% |

Observações:

* O EXP1 e o EXP2 diferem por 0,25 ponto percentual (2 roteiros em 800), com uma única semente: **a diferença não
  é estatisticamente comprovada**. O EXP1 foi adotado por ter o menor número de parâmetros e a maior adesão.
* O EXP1 usou Adam simples; os outros dois usaram AdamW com clipping. Os otimizadores não são iguais entre os
  experimentos, então a comparação não isola o efeito do tamanho do modelo.
* A perda ignora apenas `<PAD>`, então a perplexidade inclui a previsão dos tokens de contexto, que são sorteados.
  Por isso ela tem um piso e serve para comparar modelos entre si, não para ser lida como "qualidade absoluta".
* A medição usa contextos da mesma distribuição sintética do treino: mostra que a rede aprendeu as regras, não que
  os roteiros agradam turistas.

---

## 4. Garantia de orçamento e MLOps

* **Inferência (`inferencia.py`, usada por `api.py` e `app.py`):** a cada passo, antes do softmax, o logit de
  qualquer lugar inválido (repetido, fora da região, incompatível com o turno ou mais caro do que o orçamento que
  sobra) recebe **−∞**, e como e^(−∞) = 0, a probabilidade dele é zero. O custo total **nunca** passa do orçamento
  informado, por construção. Se o roteiro sair curto (menos de 3 paradas), o sistema repete a amostragem até
  12 vezes e, se ainda assim não houver opções, avisa o usuário.
* **API (`api.py`):** `GET /health`, `GET /` (página em `static/index.html`) e `POST /gerar`. As probabilidades
  do campo `top5` e os `tokens` vêm do modelo treinado.
* **Versionamento:** dados e modelo rastreados com **DVC**; experimentos no **MLflow**.
* **Testes:** `pytest -q` (`test_pipeline.py`) cobre integridade do catálogo, causalidade da atenção, garantia de
  orçamento em dezenas de contextos, interpretador de texto e a API (incluindo uma checagem de que todos os
  tokens devolvidos existem no vocabulário real).

---

## 5. Como executar

```bash
pip install -r requirements.txt

python executar_rubrica_completa.py   # dados em camadas + baseline + 3 experimentos no MLflow
pytest -q                             # testes automatizados
uvicorn api:app --reload              # API em http://localhost:8000  (docs em /docs)
streamlit run app.py                  # interface web em http://localhost:8501
python medir_latencia.py              # latência de geração na sua máquina
mlflow ui --backend-store-uri sqlite:///mlflow.db   # painel dos experimentos
```

Exemplo de chamada à API:

```bash
curl -X POST http://localhost:8000/gerar -H "Content-Type: application/json" \
     -d '{"prompt": "Passeio à tarde na zona leste até 100 reais", "temperatura": 0.6}'
```

---

## 6. Limitações

* O texto livre é lido por **regras de palavras-chave**, não pela rede neural.
* Os roteiros de treino são **sintéticos**; o catálogo tem 136 lugares com custos estimados.
* O token de faixa de gasto foi treinado como o **gasto realizado** do roteiro, e a máscara garante o teto exato.
* Os experimentos usam uma única semente.

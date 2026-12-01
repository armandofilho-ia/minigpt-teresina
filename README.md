# MiniGPT-Teresina: IA Generativa de Roteiros Turísticos

Modelo **Decoder-Only Transformer** implementado em PyTorch puro (`87.168` parâmetros na configuração vencedora) para geração autoregressiva condicionada de roteiros turísticos personalizados em Teresina (PI).

---

## 1. Governança de Dados, Origem, Licença e os 5 Vs do Big Data

* **Origem dos Dados:** Catálogo curado de **136 pontos turísticos, culturais, históricos e gastronômicos reais** distribuídos pelas zonas Norte, Sul, Leste, Sudeste e Centro de Teresina (PI), compilado a partir de guias públicos municipais, inventários culturais e registros abertos locais.
* **Licenciamento:**
  * Base de dados curada (`data/`): Licença **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
  * Código-fonte, pipeline e modelos (`*.py`, `Dockerfile`): Licença **MIT**.
* **Caracterização dos 5 Vs:**
  * **Volume:** 136 estabelecimentos reais expandidos em **8.000 roteiros únicos** válidos (`6.400` treino / `800` validação / `800` teste reservado) sobre um vocabulário fechado de **153 tokens**.
  * **Velocidade:** Treinamento completo executado em menos de 40 segundos em CPU e inferência autoregressiva em **< 15 ms por roteiro** na API FastAPI.
  * **Variedade:** Integração de dados tabulares estruturados (`.xlsx`, `.parquet`, `.csv`), entradas em linguagem natural não estruturada (processadas via parser semântico determinístico) e tensores sequenciais em PyTorch (`.pt`).
  * **Veracidade:** Validação de esquema, zero valores ausentes (`NaN`), deduplicação estrita e rastreabilidade criptográfica via hashes **SHA-256** registrados em `data/curated/manifest.json`.
  * **Valor:** Planejamento turístico automatizado que respeita simultaneamente restrições financeiras, turno do dia, região geográfica e perfil de preferência do visitante.

---

## 2. Arquitetura Medalhão e Rigor Anti-Leakage

* `data/raw/`: Base tabular original imutável (`BASE DE DADOS IA_2.xlsx`), versionada com **DVC** (`BASE DE DADOS IA_2.xlsx.dvc`).
* `data/processed/`: Catálogo higienizado e validado (`catalogo_teresina.parquet` e `.csv`).
* `data/curated/`: Partições separadas (`dataset_splits.pt`) e manifesto de auditoria (`manifest.json`).
* **Limitações Metodológicas e Mitigação:** Como o catálogo contém 136 estabelecimentos reais, os 8.000 roteiros foram gerados por amostragem combinatória condicionada às regras de domínio, aplicando deduplicação estrita antes da divisão 80/10/10 (`intersecao_treino_teste = 0`). Reconhece-se que, embora não existam sequências idênticas entre partições, o compartilhamento de entidades e regras cria acoplamento distribucional; em evolução para produção, recomenda-se split agrupado por entidade/usuário e incorporação de logs reais de navegação.

---

## 3. Experimentação Científica e MLflow

Comparação reproduzível (`SEED = 42`) entre o **Baseline Bigrama (Markov)** e três configurações do **MiniGPT Decoder-Only** rastreadas no **MLflow** (`sqlite:///mlflow.db`) e exportadas em `mlflow_runs_export.csv`:

| Modelo | Parâmetros | Otimizador | Perplexidade (Teste) | Adesão Simultânea (Região + Turno + Orçamento) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Bigrama** | — | Contagem MLE | `9,29` | `9,4%` |
| **EXP1 (`d=64, L=2`)** | `87.168` | `AdamW` | `4,73` | **`96,9%`** |
| **EXP2 (`d=64, L=3`)** | `120.384` | `AdamW` | `4,72` | `96,6%` |
| **EXP3 (`d=128, L=2`)** | `305.408` | `AdamW` | **`4,66`** | `94,6%` |

*(Nota metodológica: todos os experimentos utilizaram `AdamW` com weight decay desacoplado e gradient clipping `max_norm=1.0`; o `EXP1` apresentou o melhor equilíbrio entre capacidade e generalização de regras sem overfitting.)*

---

## 4. Garantia Rígida de Orçamento (*Hard Constraint*) e MLOps

* **Inferência Segura (`api.py` e `app.py`):** Após a amostragem multinomial condicionada via Softmax ($P(y_t) = \text{softmax}(z_t / \tau)$) com até 12 tentativas, uma camada determinística de pós-processamento (*hard constraint*) garante **100% de conformidade financeira**, podando paradas excedentes ou filtrando apenas opções gratuitas quando o orçamento informado for `R$ 0,00`.
* **Versionamento de Dados e Modelos:** Rastreado via **DVC** (`data/raw/BASE DE DADOS IA_2.xlsx.dvc` e `minigpt_teresina.pt.dvc`).
* **Testes Automatizados:** Suíte em **Pytest** (`test_pipeline.py`) com relatórios exportados em `pytest_output.txt` e `pytest_report.xml`.

---

## 5. Como Executar

1. **Instalar dependências:**
   ```bash
   pip install -r requirements.txt
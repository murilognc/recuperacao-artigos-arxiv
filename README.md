# Trabalho Prático --- Inteligência Artificial (FACOM/UFMS, 2026/1)

**Aluno:** _Murilo Gustavo Nabarrete Costa_
**Matrícula:** _2026.01773_
**Nível:** _Doutorado_
**Tema da coleção:** _Geração de Artefatos a partir de Informações de Projetos de Software para Engenharia Reversa_

## Estrutura do repositório

```
.
├── README.md                <- este arquivo
├── requirements.txt         <- dependências Python
├── data/                    <- coleção bruta e processada (não versionar arquivos grandes)
│   ├── arxiv_raw.jsonl
│   └── corpus.jsonl
├── notebooks/
│   ├── 01_coleta_arxiv.ipynb
│   ├── 02_baseline_bm25.ipynb
│   ├── 03_retrieval_knn.ipynb
│   ├── 04_aprofundamento.ipynb
│   ├── auxiliar_classificacao_manual.ipynb
│   └── runs/                <- arquivos .trec gerados pelos modelos
├── eval/
│   ├── qrels_by_query/
│       └── qrels_q*.tsv    <- arquivos de relevância por query para análise qualitativa
│   ├── queries.tsv
│   ├── qrels.tsv
│   ├── evaluate2.py        <- versão com Wilcoxon e.g., para comparação estatística entre modelos
│   └── evaluate.py
└── relatorio/
    └── relatorio.pdf
```

## Reprodução

```bash
# 1. Criar ambiente e instalar dependências
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Coletar dados
jupyter notebook notebooks/01_coleta_arxiv.ipynb

# 3. Rodar o baseline BM25
jupyter notebook notebooks/02_baseline_bm25.ipynb

# 4. Rodar o baseline KNN
jupyter notebook notebooks/03_retrieval_knn.ipynb

# 5. Rodar o aprofundamento (re-ranqueamento)
jupyter notebook notebooks/04_aprofundamento.ipynb

# 6. Rodar o auxiliar de classificação manual
jupyter notebook notebooks/05_auxiliar_classificacao_manual.ipynb

# 7. Rodar avaliação
python eval/evaluate.py \
    --qrels eval/qrels.tsv \
    --runs notebooks/runs/bm25.trec notebooks/runs/knn.trec \
    --k 10
```

## Decisões de projeto

- **Tema/escopo da coleção:** Recuperação e Compreensão de Software, incluindo engenharia reversa, mineração de repositórios e análise de código-fonte.
- **Categorias do ArXiv consideradas:** "cs.SE", "cs.IR","cs.CL" e "cs.AI"
- **Janela temporal: Artigos até 2026
- **Tamanho final da coleção:** 1327 artigos
- **Pré-processamento:** lower-casing, remoção de pontuação, remoção de stopwords
- **Modelos implementados:** BM25, KNN, TF-IDF
- **Módulo(s) de aprofundamento:** Re-ranqueamento por classificação supervisionada - Regressão logística e  Ranking híbrido 

## Uso de assistentes de IA generativa

- Auxílio para instalação de dependências ou indicação de possíveis libs para execução dos modelos
- Uso do Copilot embarcado no VSCode durante a programação, aceitando sugestões e auto-completes, quando pertinente
- Sugestão de novas palavras chaves, categorias do ArXiv e queries, de acordo com contexto e informações já preenchidas anteriormente
- Auxílio para revisão de escrita do relatório corrigindo erros de português, concordância e mais clareza do que foi escrito.
- Uso para geração de trechos de readme e descrição dos notebooks, como a estrutura do repositório, instruções de reprodução e decisões de projeto, com base nas informações do projeto.
- Auxílio para implementação de avaliação estatística, como o teste de Wilcoxon, para comparação entre modelos, sugerindo bibliotecas e trechos de código para isso.
- Auxílio para geração de tabelas formatadas em LateX para inclusão no relatório, com base nos resultados extraídos de avaliação dos modelos.


## Vídeo de apresentação

URL: _https://drive.google.com/drive/folders/1uk64H8rB1EL-f-fgiZ1TxBBtDXaMpz_a?usp=sharing_

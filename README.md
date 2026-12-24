# ai-studies

Repositório de estudos sobre inteligência artificial. Reúne exemplos práticos de conceitos e algoritmos da área, implementados em Python, e cresce conforme os estudos avançam.

## Temas

- **Sistemas de recuperação de informação:** tokenização, stop words, busca booleana, TF-IDF e BM25. Os exemplos estão em [`src/retrieval_systems_fundamentals`](src/retrieval_systems_fundamentals).

Próximos temas previstos:

- **RAG** (Retrieval-Augmented Generation)
- **IA generativa**
- **Machine learning**

## Como executar

O projeto usa Python 3.13 ou superior e o [uv](https://docs.astral.sh/uv/) para gerenciar as dependências.

```bash
# Cria o ambiente virtual e instala as dependências
uv sync

# Baixa os dados do NLTK usados nos exemplos
uv run python -m nltk.downloader punkt_tab stopwords

# Executa um exemplo
uv run python src/retrieval_systems_fundamentals/tokenization_example_01.py
```

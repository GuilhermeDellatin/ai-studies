import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi
from text_preprocessing import preprocess

documents = [
    "Machine learning é um campo da inteligência artificial que permite que computadores aprendam padrões a partir de dados.",
    "O aprendizado de máquina dá aos sistemas a capacidade de melhorar seu desempenho sem serem explicitamente programados.",
    "Em vez de seguir apenas regras fixas, o machine learning descobre relações escondidas nos dados.",
    "Esse campo combina estatística, algoritmos e poder computacional para extrair conhecimento.",
    "O objetivo é criar modelos capazes de generalizar além dos exemplos vistos no treinamento.",
    "Aplicações de machine learning vão desde recomendações de filmes até diagnósticos médicos.",
    "Os algoritmos de aprendizado de máquina transformam dados brutos em previsões úteis.",
    "Diferente de um software tradicional, o ML adapta-se conforme novos dados chegam.",
    "O aprendizado pode ser supervisionado, não supervisionado ou por reforço, dependendo do tipo de problema.",
    "Na prática, machine learning é o motor que impulsiona muitos avanços em visão computacional e processamento de linguagem natural.",
    "Mais do que encontrar padrões, o machine learning ajuda a tomar decisões baseadas em evidências.",
]

tokenized_docs = [preprocess(doc) for doc in documents]

bm25 = BM25Okapi(tokenized_docs)

query = "machine learning"


def search_bm25(query: str, bm25: BM25Okapi) -> NDArray[np.float64]:
    tokenized_query = preprocess(query)
    results = bm25.get_scores(tokenized_query)
    return results


results = search_bm25(query=query, bm25=bm25)

for i in np.argsort(results)[::-1]:
    print(f"Document {i}: {documents[i]}")

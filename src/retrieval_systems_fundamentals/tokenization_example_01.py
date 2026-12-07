import nltk
from text_preprocessing import preprocess

nltk.download("punkt_tab")

text = "Machine learning é um campo da inteligência artificial que permite que computadores aprendam padrões a partir de dados. Sem serem programados para cada tarefa."

word_tokens = nltk.word_tokenize(text)
print(word_tokens)

sentence_tokens = nltk.sent_tokenize(text)
print(sentence_tokens)

documents = [
    "Machine learning é o aprendizado automático de máquinas a partir de dados.",
    "Ele permite que sistemas façam previsões e decisões sem programação explicita.",
    "É usado em áreas como reconhecimento de voz, imagens e recomendação de conteúdo.",
]

preprocessed_docs = [" ".join(preprocess(doc)) for doc in documents]
print(preprocessed_docs)

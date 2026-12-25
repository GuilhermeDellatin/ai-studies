import pytest

from retrieval_systems_fundamentals.text_preprocessing import (
    preprocess,
    preprocess_without_stopwords,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Machine LEARNING", ["machine", "learning"], id="lowercase"),
        pytest.param("Olá, mundo!", ["olá", "mundo"], id="punctuation"),
        pytest.param("AÇÃO é útil", ["ação", "é", "útil"], id="accents"),
        pytest.param("python 3 em 2024", ["python", "3", "em", "2024"], id="numbers"),
        pytest.param("um dois um", ["um", "dois", "um"], id="order-and-duplicates"),
        pytest.param("dados \n\t brutos", ["dados", "brutos"], id="extra-whitespace"),
        pytest.param(
            "Primeira frase. Segunda frase.",
            ["primeira", "frase", "segunda", "frase"],
            id="multiple-sentences",
        ),
    ],
)
def test_preprocess_returns_normalized_tokens(text: str, expected: list[str]) -> None:
    assert preprocess(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "!!! ... ?"])
def test_preprocess_returns_empty_list_without_words(text: str) -> None:
    assert preprocess(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "um campo de dados para modelos",
            ["campo", "dados", "modelos"],
            id="lowercase-stopwords",
        ),
        pytest.param("DE Dados PARA Modelos", ["dados", "modelos"], id="uppercase"),
        pytest.param("machine learning", ["machine", "learning"], id="no-stopwords"),
    ],
)
def test_preprocess_without_stopwords_removes_stopwords(
    text: str, expected: list[str]
) -> None:
    assert preprocess_without_stopwords(text) == expected


@pytest.mark.parametrize("operator", ["e", "ou", "não", "E", "OU", "NÃO"])
def test_preprocess_without_stopwords_keeps_boolean_operators(operator: str) -> None:
    result = preprocess_without_stopwords(f"machine {operator} learning")

    assert result == ["machine", operator.lower(), "learning"]


@pytest.mark.parametrize("text", ["", "!!!", "de um para o"])
def test_preprocess_without_stopwords_returns_empty_list(text: str) -> None:
    assert preprocess_without_stopwords(text) == []

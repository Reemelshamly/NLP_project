
import numpy as np
import pytest

from backend.app.embeddings.embedding_model import EmbeddingModel


@pytest.fixture(scope="module")
def embedding_model():
    return EmbeddingModel()


def test_generate_embeddings(embedding_model):

    chunks = [
        "Natural language processing is interesting.",
        "Machine learning helps computers understand text."
    ]

    embeddings = embedding_model.generate_embeddings(chunks)

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (2, 384)


def test_embedding_dimension(embedding_model):

    assert embedding_model.get_embedding_dimension() == 384


def test_empty_chunks(embedding_model):

    embeddings = embedding_model.generate_embeddings([])

    assert embeddings.shape == (0, 384)


def test_invalid_input(embedding_model):

    with pytest.raises(TypeError):
        embedding_model.generate_embeddings("not a list")


def test_non_string_chunks(embedding_model):

    with pytest.raises(TypeError):
        embedding_model.generate_embeddings(["valid text", 123])


def test_empty_string_chunk(embedding_model):

    with pytest.raises(ValueError):
        embedding_model.generate_embeddings(["valid text", " "])


def test_embeddings_are_normalized(embedding_model):

    chunks = [
        "Artificial intelligence is transforming technology.",
        "Deep learning is a branch of machine learning."
    ]

    embeddings = embedding_model.generate_embeddings(chunks)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)

class MockE5Model:
    def __init__(self):
        self.received_texts = None

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, convert_to_numpy, normalize_embeddings):
        self.received_texts = texts

        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)


def test_e5_query_prefix():
    mock = MockE5Model()

    model = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        model=mock
    )

    model.generate_embeddings(
        ["How does AI work?"],
        input_type="query"
    )

    assert mock.received_texts == ["query: How does AI work?"]


def test_e5_passage_prefix():
    mock = MockE5Model()

    model = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        model=mock
    )

    model.generate_embeddings(
        ["Artificial intelligence helps computers learn."],
        input_type="passage"
    )

    assert mock.received_texts == [
        "passage: Artificial intelligence helps computers learn."
    ]


def test_invalid_input_type():
    mock = MockE5Model()

    model = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        model=mock
    )

    with pytest.raises(ValueError):
        model.generate_embeddings(["Some text"], input_type="invalid")


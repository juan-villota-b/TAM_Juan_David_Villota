import numpy as np

from tam_rag import messages
from tam_rag.pipeline import Pipeline


def test_answer_with_sources(ready_session, config, store, ollama, models):
    sid, doc = ready_session
    pipeline = Pipeline(config, store, models)
    events = list(pipeline.answer_stream(sid, "¿Cuál es el resultado del experimento?"))

    kinds = [event["type"] for event in events]
    assert kinds[:2] == ["sources", "delta"]
    assert kinds[-1] == "done"
    source = events[0]["sources"][0]
    assert source["doc_name"] == "documento.pdf"
    assert source["page"] == 1
    assert events[-1]["text"].startswith("El documento")
    assert events[-1]["grounded"] is True


def test_no_documents(config, store, ollama, models):
    sid = store.create_session()
    pipeline = Pipeline(config, store, models)
    events = list(pipeline.answer_stream(sid, "¿Cuál es el resultado del experimento?"))
    assert events[0]["type"] == "refusal"
    assert events[0]["text"] == messages.NO_DOCS


def test_no_support_when_retrieval_is_below_threshold(config, store, ollama, models):
    sid = store.create_session()
    doc = store.add_doc(sid, "documento.pdf", b"%PDF-1.4 fake", max_docs=5)
    store.update_doc(sid, doc["id"], status="ready", pages=1, chunks=1, chunks_done=1)
    store.append_index(
        sid,
        doc["id"],
        [
            {
                "id": "c1",
                "doc_id": doc["id"],
                "doc_name": "documento.pdf",
                "page": 1,
                "text": "Texto sin relación con la consulta.",
            }
        ],
        np.asarray([[0.0, 1.0]], dtype=np.float32),
    )
    pipeline = Pipeline(config, store, models)
    events = list(pipeline.answer_stream(sid, "¿Cuál es el resultado del experimento?"))
    assert events[0]["type"] == "refusal"
    assert events[0]["text"] == messages.NO_SUPPORT


def test_clean_answer_removes_echoed_source_header():
    from tam_rag.pipeline import clean_answer

    raw = "[1] (documento.pdf, página 1)\nEl informe tiene tres secciones."
    assert clean_answer(raw) == "El informe tiene tres secciones."
    assert clean_answer("Respuesta: tres secciones") == "tres secciones"


def test_plain_math_converts_common_latex():
    from tam_rag.pipeline import plain_math

    text = r"La relación es $ f = \frac{1}{2\pi R C} $ y $ P = V \cdot I $."
    plain = plain_math(text)
    assert "$" not in plain
    assert "\\frac" not in plain
    assert "(1) / (2π R C)" in plain
    assert "P = V · I" in plain


def test_query_texts_embed_each_relevant_turn_separately(config, store, ollama, models):
    pipeline = Pipeline(config, store, models)
    selected = [
        {
            "role": "assistant",
            "text": "Las instalaciones solares se rigen por RETIE, NTC 2050, IEC TR 63227 y el Título 13.",
        }
    ]
    texts = pipeline._query_texts("ahora explicame cada una de esas", selected)
    assert texts[0] == "ahora explicame cada una de esas"
    assert any("RETIE" in text for text in texts[1:])
    assert len(texts) == 2


def test_retrieve_expands_neighbor_chunks_of_a_split_list(config, store, ollama, models):
    config.top_k = 1
    sid = store.create_session()
    doc = store.add_doc(sid, "libro.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "a",
            "doc_id": doc["id"],
            "doc_name": "libro.pdf",
            "page": 110,
            "text": "a. Subestaciones de distribución. b. Circuitos primarios.",
        },
        {
            "id": "b",
            "doc_id": doc["id"],
            "doc_name": "libro.pdf",
            "page": 110,
            "text": "en definida. c. Celdas de maniobra. d. Circuitos secundarios.",
        },
        {
            "id": "c",
            "doc_id": doc["id"],
            "doc_name": "libro.pdf",
            "page": 110,
            "text": "e. Las estructuras de soporte. f. Los elementos de control.",
        },
    ]
    vectors = np.asarray([[0.5, 0.5], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    store.append_index(sid, doc["id"], chunks, vectors)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(sid, "explicame cada una")

    assert {source.chunk_id for source in sources} == {"a", "b", "c"}
    assert [source.number for source in sources] == list(range(1, len(sources) + 1))


def test_retrieve_does_not_expand_across_documents(config, store, ollama, models):
    config.top_k = 1
    sid = store.create_session()
    first = store.add_doc(sid, "primero.pdf", b"%PDF-1.4 fake", max_docs=5)
    store.append_index(
        sid,
        first["id"],
        [
            {
                "id": "hit",
                "doc_id": first["id"],
                "doc_name": "primero.pdf",
                "page": 1,
                "text": "Texto relevante del primer documento.",
            }
        ],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    second = store.add_doc(sid, "segundo.pdf", b"%PDF-1.4 fake", max_docs=5)
    store.append_index(
        sid,
        second["id"],
        [
            {
                "id": "otro",
                "doc_id": second["id"],
                "doc_name": "segundo.pdf",
                "page": 1,
                "text": "Otra materia sin relación con la consulta.",
            }
        ],
        np.asarray([[0.1, 0.9]], dtype=np.float32),
    )

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(sid, "texto relevante")
    assert [source.chunk_id for source in sources] == ["hit"]


def test_source_snippet_keeps_the_whole_chunk():
    from tam_rag.pipeline import Source

    text = ("palabra " * 200).strip()
    source = Source(number=1, doc_id="d", doc_name="doc.pdf", page=1, score=0.9, text=text)
    assert len(source.snippet) > 1000
    assert source.snippet == text
    assert source.as_dict()["snippet"] == source.snippet


def test_answer_stream_passes_history_to_the_chat(ready_session, config, store, ollama, models):
    sid, _doc = ready_session
    seen = {}

    class RecordingChat(type(ollama)):
        def stream_chat(self, messages, options):
            seen["messages"] = messages
            yield from super().stream_chat(messages, options)

    models.chat = RecordingChat()
    pipeline = Pipeline(config, store, models)
    history = [
        {"role": "user", "text": "¿Qué normas rigen las instalaciones solares?"},
        {"role": "assistant", "text": "RETIE, NTC 2050, IEC TR 63227 y el Título 13."},
    ]
    list(pipeline.answer_stream(sid, "ahora explicame cada una de esas", history))

    messages = seen["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": history[0]["text"]}
    assert messages[2] == {"role": "assistant", "content": history[1]["text"]}
    assert messages[-1]["role"] == "user"
    assert "Pregunta: ahora explicame cada una de esas" in messages[-1]["content"]


def test_table_of_contents_chunks_are_penalized(config, store, ollama, models):
    config.top_k = 2
    sid = store.create_session()
    doc = store.add_doc(sid, "libro.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "content",
            "doc_id": doc["id"],
            "doc_name": "libro.pdf",
            "page": 12,
            "text": "El diseño de la instalación debe cumplir los requisitos técnicos.",
        },
        {
            "id": "toc",
            "doc_id": doc["id"],
            "doc_name": "libro.pdf",
            "page": 2,
            "text": "TÍTULO 3 – DISEÑO ................ 11 TÍTULO 4 – REQUISITOS ........ 25",
        },
    ]
    vectors = np.asarray([[0.95, 0.05], [1.0, 0.0]], dtype=np.float32)
    store.append_index(sid, doc["id"], chunks, vectors)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(sid, "diseño de instalaciones")

    assert sources[0].chunk_id == "content"


def test_select_history_finds_an_old_relevant_turn(config, store, models):
    class TopicEmbedder:
        def embed(self, texts):
            return np.asarray(
                [
                    [1.0, 0.0]
                    if ("normas" in text.lower() or "retie" in text.lower())
                    else [0.0, 1.0]
                    for text in texts
                ],
                dtype=np.float32,
            )

    models.embedder = TopicEmbedder()
    pipeline = Pipeline(config, store, models)
    history = [
        {"role": "user", "text": "receta de pasta"},
        {"role": "assistant", "text": "hierva la pasta en agua con sal"},
        {"role": "user", "text": "dime las normas RETIE de instalaciones solares"},
        {
            "role": "assistant",
            "text": "RETIE, NTC 2050 e IEC TR 63227 rigen las instalaciones solares.",
        },
        {"role": "user", "text": "¿De qué trata el documento?"},
        {"role": "assistant", "text": "Es la Resolución 40117 de 2024."},
    ]

    selected = pipeline._select_history(
        "cuáles son las normas que rigen las instalaciones eléctricas", history
    )
    texts = [message["text"] for message in selected]
    assert any("RETIE" in text for text in texts)
    assert any("NTC 2050" in text for text in texts)
    assert not any("pasta" in text for text in texts)


def test_bm25_ranks_exact_identifiers(config, store, ollama, models):
    class FixedEmbedder:
        def embed(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    models.embedder = FixedEmbedder()
    sid = store.create_session()
    doc = store.add_doc(sid, "doc.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "generic",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 1,
            "text": "Texto general sin códigos.",
            "embed_text": "Texto general sin códigos.",
        },
        {
            "id": "code",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 2,
            "text": "La NTC 2050 exige protección contra sobrecorriente.",
            "embed_text": "La NTC 2050 exige protección contra sobrecorriente.",
        },
    ]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.append_index(sid, doc["id"], chunks, vectors)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(sid, "¿Qué exige la NTC 2050?")

    assert sources[0].chunk_id == "code"


def test_retrieve_prepends_the_exact_section_code(config, store, ollama, models):
    class FixedEmbedder:
        def embed(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    models.embedder = FixedEmbedder()
    sid = store.create_session()
    doc = store.add_doc(sid, "doc.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "generic",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 1,
            "text": "Texto general sobre instalaciones.",
            "embed_text": "Texto general sobre instalaciones.",
        },
        {
            "id": "section",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 87,
            "text": "Debe instalarse según la sección 690.13 de la NTC 2050.",
            "embed_text": "Debe instalarse según la sección 690.13 de la NTC 2050.",
        },
    ]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.append_index(sid, doc["id"], chunks, vectors)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(sid, "¿Qué dice la sección 690.13?")

    assert sources[0].chunk_id == "section"


def test_overview_sources_cover_each_document(config, store, ollama, models):
    sid = store.create_session()
    first = store.add_doc(sid, "primero.pdf", b"%PDF-1.4 fake", max_docs=5)
    second = store.add_doc(sid, "segundo.pdf", b"%PDF-1.4 fake", max_docs=5)
    for doc, page in ((first, 1), (second, 1)):
        store.append_index(
            sid,
            doc["id"],
            [
                {
                    "id": f"{doc['id']}-00000",
                    "doc_id": doc["id"],
                    "doc_name": doc["name"],
                    "page": page,
                    "text": f"Contenido inicial de {doc['name']}.",
                    "embed_text": f"Contenido inicial de {doc['name']}.",
                }
            ],
            np.asarray([[1.0, 0.0]], dtype=np.float32),
        )
        store.update_doc(sid, doc["id"], status="ready", pages=1, chunks=1)

    pipeline = Pipeline(config, store, models)
    sources = pipeline._overview_sources(sid, "Resumí los documentos")
    assert {source.doc_id for source in sources} == {first["id"], second["id"]}


def test_rare_term_prefers_the_chunk_with_more_query_concepts(config, store, ollama, models):
    class FixedEmbedder:
        def embed(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    models.embedder = FixedEmbedder()
    sid = store.create_session()
    doc = store.add_doc(sid, "doc.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "grounding",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 36,
            "text": "Sistemas de puesta a tierra dedicadas e interconectadas.",
            "embed_text": "Sistemas de puesta a tierra dedicadas e interconectadas.",
        },
        {
            "id": "isolated",
            "doc_id": doc["id"],
            "doc_name": "doc.pdf",
            "page": 11,
            "text": "Instalaciones FNCER individuales que no están interconectadas a una red general.",
            "embed_text": "Instalaciones FNCER individuales que no están interconectadas a una red general.",
        },
    ]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.append_index(sid, doc["id"], chunks, vectors)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(
        sid, "instalaciones en lugares no interconectados a la red general"
    )
    assert sources[0].chunk_id == "isolated"


def test_no_support_falls_back_to_the_closest_phrase(config, store, models):
    from conftest import FakeOllama

    sid = store.create_session()
    doc = store.add_doc(sid, "doc.pdf", b"%PDF-1.4 fake", max_docs=5)
    text = "Instalaciones FNCER individuales que no están interconectadas a una red general."
    store.append_index(
        sid,
        doc["id"],
        [
            {
                "id": "isolated",
                "doc_id": doc["id"],
                "doc_name": "doc.pdf",
                "page": 11,
                "text": text,
                "embed_text": text,
            }
        ],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    store.update_doc(sid, doc["id"], status="ready", pages=1, chunks=1)
    models.chat = FakeOllama(answer=messages.NO_SUPPORT)

    pipeline = Pipeline(config, store, models)
    events = list(
        pipeline.answer_stream(
            sid, "instalaciones en lugares no interconectados a la red general"
        )
    )
    assert "contenido más cercano" in events[-1]["text"]
    assert "página 11" in events[-1]["text"]


def test_phrase_search_matches_gender_variants(config, store, ollama, models):
    class FixedEmbedder:
        def embed(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    models.embedder = FixedEmbedder()
    sid = store.create_session()
    doc = store.add_doc(sid, "doc.pdf", b"%PDF-1.4 fake", max_docs=5)
    text = "Los procesos de generación no conectados a la red general deben cumplir el Artículo 3.18.3."
    store.append_index(
        sid,
        doc["id"],
        [
            {
                "id": "generation",
                "doc_id": doc["id"],
                "doc_name": "doc.pdf",
                "page": 95,
                "text": text,
                "embed_text": text,
            }
        ],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    store.update_doc(sid, doc["id"], status="ready", pages=1, chunks=1)

    pipeline = Pipeline(config, store, models)
    sources = pipeline.retrieve(
        sid, "instalaciones no conectadas a la red general"
    )
    assert sources[0].page == 95
    assert sources[0].match == "phrase"

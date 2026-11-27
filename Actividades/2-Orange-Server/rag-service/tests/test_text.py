from tam_rag.text import chunk_text, clean_page, is_scanned


def test_chunk_text_respects_size_and_keeps_all_content():
    text = "\n\n".join(
        f"Párrafo {i} sobre el informe y sus conclusiones." for i in range(20)
    )
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert chunks[0].startswith("Párrafo 0")
    assert chunks[-1].endswith("conclusiones.")


def test_chunk_text_overlap_repeats_the_tail():
    first = "A" * 200 + "."
    second = "B" * 200 + "."
    chunks = chunk_text(f"{first}\n\n{second}", size=260, overlap=40)
    assert len(chunks) == 2
    assert "B" in chunks[1]


def test_chunk_text_short_text_is_kept():
    text = "El informe describe los resultados del proyecto."
    assert chunk_text(text, size=300, overlap=50) == [text]


def test_chunk_text_empty():
    assert chunk_text("", size=300, overlap=50) == []


def test_clean_page_joins_hyphenated_lines():
    assert clean_page("infor-\nme final") == "informe final"


def test_is_scanned_detects_empty_text():
    assert is_scanned(["", "", ""]) is True
    assert is_scanned([" " * 50, "texto " * 40]) is False


def test_strip_boilerplate_removes_repeated_page_furniture():
    from tam_rag.text import strip_boilerplate

    pages = [
        f'RESOLUCIÓN NÚMERO 40117 DE 02 ABR 2024 Hoja {number} de 4 – Libro 3\n'
        f'Contenido propio de la página {number}.\n'
        f'Hoja {number} de 4'
        for number in range(1, 5)
    ]
    cleaned = strip_boilerplate(pages)
    assert all("RESOLUCIÓN NÚMERO" not in page for page in cleaned)
    assert all("Hoja" not in page for page in cleaned)
    assert all(f"Contenido propio de la página {number}." in cleaned[number - 1] for number in range(1, 5))


def test_strip_boilerplate_keeps_short_documents():
    from tam_rag.text import strip_boilerplate

    pages = ["Encabezado repetido", "Encabezado repetido\nContenido"]
    assert strip_boilerplate(pages) == pages


def test_chunk_sections_splits_at_headings():
    from tam_rag.text import chunk_sections

    text = (
        "TÍTULO 1 – OBJETO\n"
        "El objeto de este reglamento es la seguridad.\n\n"
        "Artículo 1.1. Alcance\n"
        "Aplica a las instalaciones nuevas.\n\n"
        "Contenido sin encabezado."
    )
    sections = chunk_sections(text, 1000, 100)
    headings = [heading for heading, _ in sections]
    assert any("TÍTULO 1" in heading for heading in headings)
    assert any("Artículo 1.1" in heading for heading in headings)
    assert any("Contenido sin encabezado" in body for _, body in sections)


def test_chunk_text_overlap_does_not_start_lowercase():
    from tam_rag.text import chunk_text

    sentences = [
        "La primera oración es suficientemente larga para ocupar espacio en el documento.",
        "La segunda oración también es larga y continúa el texto con más detalles.",
        "La tercera oración cierra el párrafo y deja claro el resultado final.",
        "La cuarta oración agrega una conclusión adicional para el lector.",
        "La quinta oración repite el patrón para forzar varios fragmentos.",
    ]
    chunks = chunk_text(" ".join(sentences), size=300, overlap=80)
    assert len(chunks) > 1
    assert all(not chunk[:1].islower() for chunk in chunks)


def test_tokenize_keeps_identifiers_and_removes_stopwords():
    from tam_rag.text import tokenize

    assert tokenize("La NTC 2050 y el 690.13") == ["ntc", "2050", "690.13"]


def test_tokenize_stems_spanish_morphology():
    from tam_rag.text import tokenize

    stems = tokenize("interconectados interconectadas interconectado")
    assert len(set(stems)) == 1
    assert tokenize("instalaciones instalación")[0] == tokenize("instalación")[0]

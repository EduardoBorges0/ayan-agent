from data.model.knowledge_model import TextSection
from service.knowledge_service import MAX_CHUNK_CHARS, chunk_text


def test_chunking_preserves_sections_and_page_locations():
    first_word = "Início"
    last_word = "Final"
    paragraph = f"{first_word} " + "regra " * MAX_CHUNK_CHARS + last_word
    source = "manual.pdf"
    sections = [
        TextSection(f"# Batalha\n\n{paragraph}", page=4),
        TextSection("Um dado por ataque.", page=5, section="Dados"),
    ]
    chunks = chunk_text(sections, source)

    assert all(len(chunk.text) <= MAX_CHUNK_CHARS and chunk.source == source for chunk in chunks)
    battle = chunks[:-1]
    assert all((chunk.page, chunk.section) == (4, "Batalha") for chunk in battle)
    assert " ".join(" ".join(chunk.text.split()) for chunk in battle) == f"# Batalha {paragraph}"
    assert (chunks[-1].page, chunks[-1].section) == (5, "Dados")
    assert chunks == chunk_text(sections, source)

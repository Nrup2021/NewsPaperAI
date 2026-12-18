"""Tests for source-node citation validation."""

from llama_index.core.schema import NodeWithScore, TextNode

from src.citations import build_citations


def source_node(text: str, metadata: dict[str, object]) -> NodeWithScore:
    return NodeWithScore(node=TextNode(text=text, metadata=metadata), score=0.9)


def test_citations_contain_pages_and_short_source_excerpt() -> None:
    source = source_node(
        "  A council report says the bridge will reopen next week.  ",
        {
            "page_number": 2,
            "page_numbers": "2,3",
            "source_name": "edition.pdf",
        },
    )

    citations = build_citations([source], excerpt_chars=40)

    assert len(citations) == 1
    assert citations[0].page_numbers == (2, 3)
    assert citations[0].excerpt == "A council report says the bridge will re"
    assert citations[0].source_name == "edition.pdf"


def test_missing_or_invalid_page_metadata_never_creates_citation() -> None:
    sources = [
        source_node("No page information.", {}),
        source_node("Invalid page.", {"page_number": "unknown"}),
        source_node(
            "Inconsistent pages.",
            {"page_number": 3, "page_numbers": "2,3"},
        ),
        source_node("Zero is not a PDF page.", {"page_number": 0}),
    ]

    assert build_citations(sources) == []


def test_duplicate_source_nodes_are_deduplicated() -> None:
    source = source_node("City hall opened a new clinic.", {"page_number": 7})

    citations = build_citations([source, source])

    assert len(citations) == 1


def test_answer_scoped_citations_exclude_irrelevant_retrieved_pages() -> None:
    relevant = source_node(
        "The Riverfront Market will open May 24 at 9:00 a.m. "
        "Organizers expect 42 vendor stalls.",
        {"page_number": 2, "source_name": "edition.pdf"},
    )
    irrelevant = source_node(
        "The animal shelter currently cares for 31 dogs and 24 cats.",
        {"page_number": 7, "source_name": "edition.pdf"},
    )

    citations = build_citations(
        [relevant, irrelevant],
        answer="The Riverfront Market will have 42 stalls and opens May 24 "
        "at 9:00 a.m.",
    )

    assert [citation.page_numbers for citation in citations] == [(2,)]
    assert "May 24 at 9:00 a.m." in citations[0].excerpt
    assert "31 dogs" not in citations[0].excerpt


def test_answer_scoped_citations_preserve_multi_page_support() -> None:
    library = source_node(
        "Mayor Lena Ortiz said the North Library renovation is scheduled to "
        "finish by September 30, 2025.",
        {"page_number": 1},
    )
    drains = source_node(
        "The Pine Street drain work is expected to finish on October 10, 2025.",
        {"page_number": 3},
    )
    unrelated = source_node(
        "Artwork will be displayed at the Mapleton Arts Center.",
        {"page_number": 8},
    )

    citations = build_citations(
        [library, drains, unrelated],
        answer="The North Library renovation is scheduled to finish September "
        "30, 2025, and the Pine Street drain work is expected to finish "
        "October 10, 2025.",
    )

    assert [citation.page_numbers for citation in citations] == [(1,), (3,)]
    assert "September 30, 2025" in citations[0].excerpt
    assert "October 10, 2025" in citations[1].excerpt


def test_numeric_answer_facts_require_an_exact_source_anchor() -> None:
    unrelated = source_node(
        "The Gazette says the project schedule remains the factual source.",
        {"page_number": 4},
    )
    supporting = source_node(
        "The North Library renovation is scheduled to finish September 30, 2025.",
        {"page_number": 1},
    )

    citations = build_citations(
        [unrelated, supporting],
        answer="The renovation is scheduled to finish September 30, 2025.",
    )

    assert [citation.page_numbers for citation in citations] == [(1,)]
    assert "September 30, 2025" in citations[0].excerpt


def test_paraphrased_numeric_answers_anchor_and_cite_correct_page() -> None:
    source_pg2 = source_node(
        "Laxman's epic 281 at Eden Gardens in March 2001 was a masterpiece.",
        {"page_number": 2},
    )
    unrelated_pg5 = source_node(
        "The stadium hosted 500 visitors during the summer tournament.",
        {"page_number": 5},
    )

    citations = build_citations(
        [source_pg2, unrelated_pg5],
        answer=(
            "V. V. S. Laxman scored an incredible 281 runs in the "
            "Kolkata 2001 Test."
        ),
    )

    assert len(citations) == 1
    assert citations[0].page_numbers == (2,)
    assert "281" in citations[0].excerpt


def test_detailed_conceptual_answers_cite_with_moderate_overlap() -> None:
    source = source_node(
        "During the tour controversy, allegations of racial abuse arose. "
        "The committee imposed a three-match ban which was overturned on appeal.",
        {"page_number": 16},
    )

    citations = build_citations(
        [source],
        answer=(
            "The controversy involved allegations of racial abuse. "
            "A three-match ban was imposed before being overturned on appeal."
        ),
    )

    assert len(citations) == 1
    assert citations[0].page_numbers == (16,)
    assert "three-match ban" in citations[0].excerpt

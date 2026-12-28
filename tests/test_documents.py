from research_agent.documents import Document, search_documents

TOWER = Document("tower", "Eiffel Tower", "The tower in Paris is 330 metres tall.")
BRIDGE = Document("bridge", "Tower Bridge", "The bridge in London opened in 1894.")
RIVER = Document("river", "Seine", "The river in Paris is 777 km long.")
DOCUMENTS = [TOWER, BRIDGE, RIVER]


def test_matches_titles_and_text_ignoring_case_and_punctuation() -> None:
    assert search_documents("SEINE?", DOCUMENTS) == (RIVER,)
    assert search_documents("opened, 1894", DOCUMENTS) == (BRIDGE,)


def test_a_rare_word_counts_for_more_than_a_common_one() -> None:
    # Every document matches one word, but "paris" is in two of them and "london" in only one.
    assert search_documents("paris london", DOCUMENTS) == (BRIDGE, TOWER, RIVER)


def test_equal_scores_keep_document_order_and_respect_the_limit() -> None:
    assert search_documents("paris", DOCUMENTS) == (TOWER, RIVER)
    assert search_documents("paris", DOCUMENTS, limit=1) == (TOWER,)


def test_no_shared_word_returns_nothing() -> None:
    assert search_documents("volcano", DOCUMENTS) == ()
    assert search_documents("", DOCUMENTS) == ()

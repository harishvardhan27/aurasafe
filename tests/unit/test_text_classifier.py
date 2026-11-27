import pytest

from text_service.classifier import KEYWORD_WEIGHT, TextClassifier, keyword_score


@pytest.fixture(scope="module")
def fallback():
    return TextClassifier(model_dir="does/not/exist")


def test_fallback_used_when_no_model(fallback):
    assert not fallback.model_loaded
    assert fallback.model_version == "keyword-fallback"


@pytest.mark.parametrize("text", ["I visited Sussex and Essex", "Charles Dickens wrote novels",
                                  "a cumulative analysis", "the Scunthorpe problem", "class assessment"])
def test_whole_word_matching_avoids_false_positives(text):
    assert keyword_score(text) == 0.0


def test_explicit_terms_score_and_suffixes():
    assert keyword_score("watch porn") == KEYWORD_WEIGHT
    assert keyword_score("NUDES here") == KEYWORD_WEIGHT  # case-insensitive, plural
    assert keyword_score("porn porn porn") == KEYWORD_WEIGHT  # distinct terms only


def test_score_is_capped_at_one():
    assert keyword_score("porn nude sex fuck slut xxx") == 1.0


def test_empty_text_is_zero(fallback):
    assert fallback.analyze_text("   ")["confidence"] == 0.0


def test_batch_preserves_order(fallback):
    results = fallback.analyze_batch(["hello", "", "porn"])
    assert [r["confidence"] for r in results] == [0.0, 0.0, KEYWORD_WEIGHT]

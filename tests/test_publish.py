from niome.validator.king import Entry
from niome.validator.publish import submissions_doc


def test_submissions_doc_includes_submission_url():
    entry = Entry("miner", 1, "model-hash", 50, url="https://example.test/submission.env")

    doc = submissions_doc(1, 100, [entry])

    assert doc["submissions"][0]["url"] == "https://example.test/submission.env"

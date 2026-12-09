"""Files that are not perfect must give a clear message, not a crash."""

import pytest

from app import ingest


# region Files
def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_files_in_common_encodings(tmp_path, encoding):
    path = write(tmp_path, "a.txt", "Café costs £5.".encode(encoding))
    assert ingest.load_pages(path) == [(1, "Café costs £5.")]


def test_damaged_pdf(tmp_path):
    with pytest.raises(ingest.UnreadableFile, match="damaged"):
        ingest.load_pages(write(tmp_path, "b.pdf", b"not a pdf"))


def test_file_without_text(tmp_path):
    with pytest.raises(ingest.UnreadableFile, match="no text"):
        ingest.ingest_file(write(tmp_path, "c.txt", b""), collection=None)
# endregion

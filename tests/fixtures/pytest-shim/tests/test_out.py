from pathlib import Path


def test_sum():
    assert Path("/app/out.txt").read_text().strip() == "12"

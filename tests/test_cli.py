"""CLI behaviour: clean error messages (no tracebacks) and exit codes."""

import pytest

from stegosentinel.cli import main


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch):
    monkeypatch.setenv("STEGO_PASSPHRASE", "pw")


def _exit_message(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    return str(e.value.code)


def test_missing_files_give_clean_errors(tmp_path, gray_cover):
    assert "No such file" in _exit_message(["hide", "--cover", "nope.png", "--text", "x",
                                            "--out", str(tmp_path / "a.png")])
    assert "No such file" in _exit_message(["hide", "--cover", str(gray_cover), "--file", "nope.txt",
                                            "--out", str(tmp_path / "a.png")])
    assert "No such file" in _exit_message(["reveal", "--image", "nope.png"])
    assert "does not exist" in _exit_message(["scan", "nope_dir"])


def test_lossy_output_and_non_image_rejected(tmp_path, gray_cover):
    assert "lossless" in _exit_message(["hide", "--cover", str(gray_cover), "--text", "x",
                                        "--out", str(tmp_path / "a.jpg")])
    bad = tmp_path / "notes.png"
    bad.write_text("not an image")
    assert "cannot identify" in _exit_message(["capacity", "--cover", str(bad)])


def test_hide_reveal_and_exit_codes(tmp_path, gray_cover, capsys):
    out = tmp_path / "s.png"
    assert main(["hide", "--cover", str(gray_cover), "--text", "hello", "--out", str(out),
                 "--kdf", "pbkdf2"]) == 0
    assert main(["reveal", "--image", str(out), "--out-dir", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "message.txt").read_text() == "hello"
    assert main(["reveal", "--image", str(out), "--out-dir", str(tmp_path / "o"),
                 "--passphrase", "wrong"]) == 2


def test_scan_reports_corrupt_file_without_crashing(tmp_path, capsys):
    bad = tmp_path / "broken.png"
    bad.write_text("garbage")
    assert main(["scan", str(bad), "--no-report"]) == 0
    assert "ERROR" in capsys.readouterr().out

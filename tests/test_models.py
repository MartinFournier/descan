import hashlib
import http.client
import sys

import pytest

from descan import models


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    source = tmp_path / "source.onnx"
    source.write_bytes(b"network")
    digest = hashlib.sha256(b"network").hexdigest()
    model = models.Model("m.onnx", source.as_uri(), digest, 1)
    monkeypatch.setattr(models, "MODELS", {"stamps": (model,)})
    models.model_path.cache_clear()
    yield model
    models.model_path.cache_clear()


def test_a_missing_model_says_how_to_get_it(model):
    with pytest.raises(models.ModelMissing, match="descan-fetch-models stamps"):
        models.require("stamps")


def test_fetch_script_downloads_once(model, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(sys, "argv", ["descan-fetch-models", "stamps"])
    assert models.main() == 0
    assert models.require("stamps")[0].read_bytes() == b"network"
    assert "already here" not in caplog.text
    assert models.main() == 0
    assert "already here" in caplog.text


def test_a_damaged_model_is_replaced(model):
    path = models._target(model)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"half")
    assert models.fetch(model)
    assert path.read_bytes() == b"network"


def test_an_unexpected_download_is_refused(model):
    wrong = models.Model("m.onnx", model.url, "0" * 64, 1)
    with pytest.raises(ValueError, match="checksum"):
        models.fetch(wrong)
    assert not models._target(wrong).exists()


def test_a_cut_off_download_is_reported(model, monkeypatch, caplog):
    def cut_off(*_, **__):
        raise http.client.IncompleteRead(b"half")

    monkeypatch.setattr(models.urllib.request, "urlopen", cut_off)
    monkeypatch.setattr(sys, "argv", ["descan-fetch-models"])
    assert models.main() == 2
    assert "cut short" in caplog.text
    assert not models._target(model).exists()

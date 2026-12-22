"""LocalStorage keeps every key inside its base folder."""

import os
from pathlib import Path

import pytest

from autoxgb.storage.base import StorageConfig
from autoxgb.storage.local import LocalStorage


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(StorageConfig(base_path=str(tmp_path / "store")))


def test_normal_keys_work(storage):
    storage.save("pipelines/p1.json", {"a": 1}, content_type="application/json")
    assert storage.load_json("pipelines/p1.json") == {"a": 1}
    assert storage.exists("pipelines/p1.json")


@pytest.mark.parametrize(
    "key", ["../outside.json", "pipelines/../../outside.json", "/tmp/abs.json"]
)
def test_keys_outside_base_are_rejected(storage, key):
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.save(key, {"a": 1}, content_type="application/json")
    with pytest.raises(ValueError):
        storage.exists(key)


@pytest.mark.parametrize("prefix", ["../", "..", "pipelines/../../", "/srv", "/"])
def test_list_rejects_prefixes_outside_base(storage, tmp_path, prefix):
    (tmp_path / "outside.txt").write_text("x")
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.list(prefix=prefix)


def test_list_rejects_absolute_tmp_path_prefix(storage, tmp_path):
    (tmp_path / "outside.txt").write_text("x")
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.list(prefix=str(tmp_path))


def test_list_allows_normal_prefixes(storage):
    storage.save("pipelines/p1.json", {"a": 1}, content_type="application/json")
    storage.save("models/m1.pkl", b"x")

    expected_pipeline = str(Path("pipelines/p1.json"))
    expected_model = str(Path("models/m1.pkl"))

    assert storage.list() == sorted([expected_model, expected_pipeline])
    assert storage.list(prefix="pipelines") == [expected_pipeline]
    assert isinstance(storage.list(prefix="pipelines/"), list)
    if os.sep == "/":
        assert storage.list(prefix="pipelines/") == [expected_pipeline]

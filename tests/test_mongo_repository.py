from __future__ import annotations

import hashlib

import pytest

from backend.app.database.file_storage import LocalImageStorage
from backend.app.database.mongo import COLLECTION_NAMES, MongoRepository


class FakeResult:
    def __init__(self, upserted_id=None, modified_count=0, matched_count=0, deleted_count=0):
        self.upserted_id = upserted_id
        self.modified_count = modified_count
        self.matched_count = matched_count
        self.deleted_count = deleted_count


class FakeCollection:
    def __init__(self):
        self.indexes = []
        self.documents = []

    def create_index(self, keys, **kwargs):
        self.indexes.append((keys, kwargs))
        return kwargs.get("name", "index")

    def update_one(self, query, update, upsert=False):
        doc = next(
            (d for d in self.documents if all(d.get(k) == v for k, v in query.items())), None
        )
        if doc is None:
            if not upsert:
                return FakeResult(matched_count=0)
            doc = dict(update.get("$setOnInsert", {}))
            doc.update(update.get("$set", {}))
            self.documents.append(doc)
            return FakeResult(upserted_id="new-id")
        doc.update(update.get("$set", {}))
        return FakeResult(modified_count=1, matched_count=1)


class FakeDatabase:
    name = "space_analyzer_test"

    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        return self.collections.setdefault(name, FakeCollection())

    def command(self, name):
        assert name == "ping"
        return {"ok": 1}


def test_required_collections_are_declared():
    assert set(COLLECTION_NAMES) == {
        "raw_materials",
        "materials",
        "embeddings",
        "feedback",
        "model_versions",
    }


def test_repository_creates_indexes_for_all_collections():
    db = FakeDatabase()
    repo = MongoRepository(db)
    repo.ensure_indexes()
    assert all(db[name].indexes for name in COLLECTION_NAMES)
    raw_unique = [opts for _, opts in db["raw_materials"].indexes if opts.get("unique")]
    assert raw_unique
    material_unique = [opts for _, opts in db["materials"].indexes if opts.get("unique")]
    assert len(material_unique) == 2


def test_repository_ping():
    assert MongoRepository(FakeDatabase()).ping() is True


def test_raw_material_upsert_is_idempotent():
    repo = MongoRepository(FakeDatabase())
    repo.upsert_raw_material(
        source="nasa", source_id="123", payload_type="record", payload={"x": 1}
    )
    repo.upsert_raw_material(
        source="nasa", source_id="123", payload_type="record", payload={"x": 2}
    )
    docs = repo.raw_materials.documents
    assert len(docs) == 1
    assert docs[0]["payload"] == {"x": 2}


def test_material_requires_natural_key():
    repo = MongoRepository(FakeDatabase())
    with pytest.raises(ValueError):
        repo.upsert_material({"sample_id": "x"})


def test_material_upsert_uses_source_and_source_id():
    repo = MongoRepository(FakeDatabase())
    doc = {"sample_id": "stable-id", "source": "nasa", "source_id": "123", "title": "Galaxy"}
    repo.upsert_material(doc)
    repo.upsert_material({**doc, "title": "Updated galaxy"})
    assert len(repo.materials.documents) == 1
    assert repo.materials.documents[0]["title"] == "Updated galaxy"


def test_embedding_requires_vector_or_path():
    repo = MongoRepository(FakeDatabase())
    with pytest.raises(ValueError):
        repo.upsert_embedding(sample_id="s1", model_name="clip", model_version="v1")


def test_embedding_vector_is_converted_to_float_and_upserted():
    repo = MongoRepository(FakeDatabase())
    repo.upsert_embedding(sample_id="s1", model_name="clip", model_version="v1", vector=[1, 2])
    assert repo.embeddings.documents[0]["vector"] == [1.0, 2.0]
    assert repo.embeddings.documents[0]["dimensions"] == 2


def test_feedback_rejects_unknown_decision():
    repo = MongoRepository(FakeDatabase())
    with pytest.raises(ValueError):
        repo.add_feedback(sample_id="s1", decision="maybe")


def test_model_version_unique_upsert():
    repo = MongoRepository(FakeDatabase())
    repo.upsert_model_version(model_name="clip", version="baseline", status="registered")
    repo.upsert_model_version(model_name="clip", version="baseline", status="trained")
    assert len(repo.model_versions.documents) == 1
    assert repo.model_versions.documents[0]["status"] == "trained"


def test_local_storage_is_content_addressed_and_idempotent(tmp_path):
    source = tmp_path / "source.jpg"
    source.write_bytes(b"fake-jpeg-data")
    storage = LocalImageStorage(tmp_path)
    first = storage.store("source.jpg", image_format="JPEG")
    second = storage.store("source.jpg", image_format="JPEG")
    assert first == second
    assert storage.resolve(first["path"]).read_bytes() == b"fake-jpeg-data"
    assert first["sha256"] == hashlib.sha256(b"fake-jpeg-data").hexdigest()


def test_local_storage_checks_expected_hash(tmp_path):
    (tmp_path / "source.png").write_bytes(b"image")
    storage = LocalImageStorage(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        storage.store("source.png", expected_sha256="not-the-right-hash")


def test_local_storage_rejects_absolute_directory(tmp_path):
    with pytest.raises(ValueError):
        LocalImageStorage(tmp_path, str(tmp_path / "outside"))


def test_local_storage_rejects_path_escape(tmp_path):
    storage = LocalImageStorage(tmp_path)
    with pytest.raises(ValueError):
        storage.resolve("../secret.txt")

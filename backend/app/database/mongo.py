"""MongoDB repository for raw data, normalized materials and analysis metadata."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import settings

COLLECTION_NAMES = ("raw_materials", "materials", "embeddings", "feedback", "model_versions")


def utc_now() -> datetime:
    return datetime.now(UTC)


def _plain_document(value: dict[str, Any]) -> dict[str, Any]:
    """Copy input data and remove MongoDB's reserved _id field on upserts."""
    result = deepcopy(value)
    result.pop("_id", None)
    return result


class MongoRepository:
    """Small synchronous repository. A MongoClient is created only on connect()."""

    def __init__(self, database: Any, client: Any = None) -> None:
        self.database = database
        self.client = client
        self.raw_materials = database["raw_materials"]
        self.materials = database["materials"]
        self.embeddings = database["embeddings"]
        self.feedback = database["feedback"]
        self.model_versions = database["model_versions"]

    @classmethod
    def connect(
        cls,
        uri: str | None = None,
        database_name: str | None = None,
        server_selection_timeout_ms: int = 5000,
    ) -> MongoRepository:
        try:
            from pymongo import MongoClient
        except ImportError as exc:  # pragma: no cover - exercised by setup troubleshooting
            raise RuntimeError("PyMongo is not installed. Run: pip install pymongo") from exc

        client = MongoClient(
            uri or settings.mongodb_uri,
            serverSelectionTimeoutMS=server_selection_timeout_ms,
            appname="space_analyzer",
        )
        repository = cls(client[database_name or settings.mongodb_database], client=client)
        repository.ping()
        repository.ensure_indexes()
        return repository

    def close(self) -> None:
        if self.client is not None:
            self.client.close()

    def ping(self) -> bool:
        self.database.command("ping")
        return True

    def ensure_indexes(self) -> None:
        """Create unique keys and query indexes; safe to execute on every start."""
        self.raw_materials.create_index(
            [("source", 1), ("source_id", 1), ("payload_type", 1)],
            unique=True,
            name="uq_raw_source_id_type",
        )
        self.raw_materials.create_index(
            [("source", 1), ("captured_at", -1)], name="ix_raw_source_captured"
        )

        self.materials.create_index([("sample_id", 1)], unique=True, name="uq_material_sample_id")
        self.materials.create_index(
            [("source", 1), ("source_id", 1)], unique=True, name="uq_material_source_id"
        )
        self.materials.create_index([("source", 1), ("date", -1)], name="ix_material_source_date")
        self.materials.create_index(
            [("title", "text"), ("description", "text"), ("keywords", "text")],
            name="tx_materials_title_description_keywords",
        )

        self.embeddings.create_index(
            [("sample_id", 1), ("model_name", 1), ("model_version", 1), ("modality", 1)],
            unique=True,
            name="uq_embedding_material_model_modality",
        )
        self.embeddings.create_index(
            [("model_name", 1), ("model_version", 1)], name="ix_embedding_model"
        )

        self.feedback.create_index(
            [("sample_id", 1), ("created_at", -1)], name="ix_feedback_sample_created"
        )
        self.feedback.create_index(
            [("reviewer_id", 1), ("created_at", -1)], name="ix_feedback_reviewer_created"
        )

        self.model_versions.create_index(
            [("model_name", 1), ("version", 1)], unique=True, name="uq_model_name_version"
        )
        self.model_versions.create_index([("created_at", -1)], name="ix_model_created")

    @staticmethod
    def _upsert(collection: Any, key: dict[str, Any], document: dict[str, Any]) -> Any:
        now = utc_now()
        values = _plain_document(document)
        values["updated_at"] = now
        values.setdefault("schema_version", "1.0")
        return collection.update_one(
            key,
            {"$set": values, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )

    # raw_materials ---------------------------------------------------------
    def upsert_raw_material(
        self,
        *,
        source: str,
        source_id: str,
        payload_type: str,
        payload: Any = None,
        payload_format: str = "json",
        source_page_url: str | None = None,
        raw_path: str | None = None,
        payload_external: bool = False,
    ) -> Any:
        document = {
            "source": source,
            "source_id": str(source_id),
            "payload_type": payload_type,
            "payload_format": payload_format,
            "payload": payload,
            "payload_external": bool(payload_external),
            "raw_path": raw_path,
            "source_page_url": source_page_url,
            "captured_at": utc_now(),
        }
        return self._upsert(
            self.raw_materials,
            {"source": source, "source_id": str(source_id), "payload_type": payload_type},
            document,
        )

    def get_raw_material(
        self, source: str, source_id: str, payload_type: str = "record"
    ) -> dict[str, Any] | None:
        return self.raw_materials.find_one(
            {"source": source, "source_id": str(source_id), "payload_type": payload_type}
        )

    def list_raw_materials(
        self, query: dict[str, Any] | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        return list(
            self.raw_materials.find(query or {})
            .sort("captured_at", -1)
            .limit(max(1, min(limit, 1000)))
        )

    # materials -------------------------------------------------------------
    def upsert_material(self, record: dict[str, Any]) -> Any:
        if not record.get("sample_id") or not record.get("source") or not record.get("source_id"):
            raise ValueError("Material must contain sample_id, source and source_id")
        document = _plain_document(record)
        return self._upsert(
            self.materials,
            {"source": document["source"], "source_id": str(document["source_id"])},
            document,
        )

    def get_material(self, sample_id: str) -> dict[str, Any] | None:
        return self.materials.find_one({"sample_id": sample_id})

    def list_materials(
        self, query: dict[str, Any] | None = None, limit: int = 100, skip: int = 0
    ) -> list[dict[str, Any]]:
        cursor = self.materials.find(query or {}).sort("collected_at_utc", -1)
        return list(cursor.skip(max(0, skip)).limit(max(1, min(limit, 1000))))

    def search_materials(self, text: str, limit: int = 50) -> list[dict[str, Any]]:
        query = text.strip()
        if not query:
            return []
        return list(
            self.materials.find({"$text": {"$search": query}}, {"score": {"$meta": "textScore"}})
            .sort([("score", {"$meta": "textScore"})])
            .limit(max(1, min(limit, 200)))
        )

    def update_material(self, sample_id: str, fields: dict[str, Any]) -> bool:
        updates = _plain_document(fields)
        if not updates:
            return False
        updates["updated_at"] = utc_now()
        result = self.materials.update_one({"sample_id": sample_id}, {"$set": updates})
        return result.matched_count > 0

    def delete_material(self, sample_id: str) -> bool:
        result = self.materials.delete_one({"sample_id": sample_id})
        return result.deleted_count > 0

    # embeddings ------------------------------------------------------------
    def upsert_embedding(
        self,
        *,
        sample_id: str,
        model_name: str,
        model_version: str,
        vector: Iterable[float] | None = None,
        vector_path: str | None = None,
        modality: str = "image_text",
        dimensions: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        if vector is None and not vector_path:
            raise ValueError("Provide vector or vector_path")
        vector_values = [float(value) for value in vector] if vector is not None else None
        document = {
            "sample_id": sample_id,
            "model_name": model_name,
            "model_version": model_version,
            "modality": modality,
            "vector": vector_values,
            "vector_path": vector_path,
            "dimensions": dimensions
            if dimensions is not None
            else (len(vector_values) if vector_values is not None else None),
            "metadata": metadata or {},
        }
        return self._upsert(
            self.embeddings,
            {
                "sample_id": sample_id,
                "model_name": model_name,
                "model_version": model_version,
                "modality": modality,
            },
            document,
        )

    def get_embeddings(self, sample_id: str, model_name: str | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"sample_id": sample_id}
        if model_name:
            query["model_name"] = model_name
        return list(self.embeddings.find(query))

    # feedback --------------------------------------------------------------
    def add_feedback(
        self,
        *,
        sample_id: str,
        decision: str,
        reviewer_id: str = "local_user",
        comment: str | None = None,
        labels: list[str] | None = None,
    ) -> Any:
        allowed = {"accepted", "rejected", "needs_review"}
        if decision not in allowed:
            raise ValueError(f"decision must be one of: {', '.join(sorted(allowed))}")
        document = {
            "sample_id": sample_id,
            "decision": decision,
            "reviewer_id": reviewer_id,
            "comment": comment,
            "labels": labels or [],
            "created_at": utc_now(),
        }
        return self.feedback.insert_one(document)

    def list_feedback(self, sample_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = {"sample_id": sample_id} if sample_id else {}
        return list(
            self.feedback.find(query).sort("created_at", -1).limit(max(1, min(limit, 1000)))
        )

    def update_feedback(self, feedback_id: Any, fields: dict[str, Any]) -> bool:
        updates = _plain_document(fields)
        if "decision" in updates and updates["decision"] not in {
            "accepted",
            "rejected",
            "needs_review",
        }:
            raise ValueError("Invalid feedback decision")
        updates["updated_at"] = utc_now()
        result = self.feedback.update_one({"_id": feedback_id}, {"$set": updates})
        return result.matched_count > 0

    # model_versions --------------------------------------------------------
    def upsert_model_version(
        self,
        *,
        model_name: str,
        version: str,
        status: str = "registered",
        metrics: dict[str, Any] | None = None,
        artifact_path: str | None = None,
        config: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> Any:
        document = {
            "model_name": model_name,
            "version": version,
            "status": status,
            "metrics": metrics or {},
            "artifact_path": artifact_path,
            "config": config or {},
            "notes": notes,
        }
        return self._upsert(
            self.model_versions, {"model_name": model_name, "version": version}, document
        )

    def get_model_version(self, model_name: str, version: str) -> dict[str, Any] | None:
        return self.model_versions.find_one({"model_name": model_name, "version": version})

    def list_model_versions(
        self, model_name: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        query = {"model_name": model_name} if model_name else {}
        return list(
            self.model_versions.find(query).sort("created_at", -1).limit(max(1, min(limit, 500)))
        )

    def count_materials(self, query: dict[str, Any] | None = None) -> int:
        return int(self.materials.count_documents(query or {}))

    def count_embeddings(self, query: dict[str, Any] | None = None) -> int:
        return int(self.embeddings.count_documents(query or {}))

    def list_embeddings(
        self,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        modality: str | None = None,
        limit: int = 20_000,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {}
        if model_name:
            query["model_name"] = model_name
        if model_version:
            query["model_version"] = model_version
        if modality:
            query["modality"] = modality
        return list(self.embeddings.find(query).limit(max(1, min(limit, 50_000))))

    def source_counts(self) -> dict[str, int]:
        pipeline = [{"$group": {"_id": "$source", "count": {"$sum": 1}}}]
        return {
            str(item["_id"] or "unknown"): int(item["count"])
            for item in self.materials.aggregate(pipeline)
        }

    def set_active_model(self, model_name: str, version: str) -> bool:
        document = self.get_model_version(model_name, version)
        if document is None:
            return False
        self.model_versions.update_many({}, {"$set": {"is_active": False, "updated_at": utc_now()}})
        self.model_versions.update_one(
            {"model_name": model_name, "version": version},
            {"$set": {"is_active": True, "status": "active", "updated_at": utc_now()}},
        )
        return True

    def get_active_model(self) -> dict[str, Any] | None:
        active = self.model_versions.find_one({"is_active": True})
        if active:
            return active
        return self.model_versions.find_one(sort=[("created_at", -1)])

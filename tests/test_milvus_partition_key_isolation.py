"""Milvus partition key isolation, num_partitions, TLS, setup provenance and segment listing."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest
from click.testing import CliRunner
from pymilvus import DataType, MilvusException

from vectordb_bench.backend.clients.milvus import cli as milvus_cli
from vectordb_bench.backend.clients.milvus import milvus as milvus_module
from vectordb_bench.backend.clients.milvus.config import HNSWConfig, MilvusConfig
from vectordb_bench.backend.clients.milvus.milvus import PARTITION_KEY_ISOLATION_PROPERTY, Milvus

TENANTS = ["tenant_0000", "tenant_0001"]


def _fake_client(monkeypatch: pytest.MonkeyPatch, *, collection_exists: bool = False, desc: dict | None = None):
    client = MagicMock()
    client.has_collection.return_value = collection_exists
    client.describe_collection.return_value = desc or {"properties": {}, "fields": []}
    client_cls = MagicMock(return_value=client)
    client_cls.create_schema.return_value = MagicMock()
    index_params = MagicMock()
    client_cls.prepare_index_params.return_value = index_params
    monkeypatch.setattr("vectordb_bench.backend.clients.milvus.milvus.MilvusClient", client_cls)
    return client_cls, client, index_params


def _hnsw(**update) -> HNSWConfig:
    return HNSWConfig(**{"M": 16, "efConstruction": 200, "ef": 200, "use_partition_key": True, **update})


def _milvus(
    db_case_config: HNSWConfig, *, db_config: dict | None = None, tenants: list[str] = TENANTS, **kwargs
) -> Milvus:
    return Milvus(
        dim=4,
        db_config=db_config or {"uri": "http://example.invalid"},
        db_case_config=db_case_config,
        multitenant_tenant_labels=tenants,
        **kwargs,
    )


def test_isolation_sets_property_num_partitions_and_tenant_index(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, index_params = _fake_client(monkeypatch)

    _milvus(_hnsw(partition_key_isolation=True, num_partitions=64))

    create = client.create_collection.call_args.kwargs
    assert create["properties"] == {PARTITION_KEY_ISOLATION_PROPERTY: True}
    assert create["num_partitions"] == 64
    tenant_index = [c.kwargs for c in index_params.add_index.call_args_list if c.kwargs["field_name"] == "labels"]
    assert tenant_index == [{"field_name": "labels", "index_name": "tenant_idx", "index_type": "INVERTED"}]
    # Properties must be in place before the vector index is built.
    names = [c[0] for c in client.method_calls]
    assert names.index("create_collection") < names.index("create_index")


def test_without_isolation_the_collection_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, index_params = _fake_client(monkeypatch)

    _milvus(_hnsw())

    create = client.create_collection.call_args.kwargs
    assert "properties" not in create
    assert "num_partitions" not in create
    assert all(c.kwargs["field_name"] != "labels" for c in index_params.add_index.call_args_list)


def test_isolation_keeps_large_topk_property(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, _ = _fake_client(monkeypatch)

    _milvus(_hnsw(partition_key_isolation=True), collection_properties={"query_mode": "large_topk"})

    assert client.create_collection.call_args.kwargs["properties"] == {
        "query_mode": "large_topk",
        PARTITION_KEY_ISOLATION_PROPERTY: True,
    }


@pytest.mark.parametrize("update", [{"partition_key_isolation": True}, {"num_partitions": 8}])
def test_partition_key_options_need_a_partition_key(monkeypatch: pytest.MonkeyPatch, update: dict) -> None:
    _, client, _ = _fake_client(monkeypatch)
    with pytest.raises(ValueError, match="need a partition key"):
        _milvus(_hnsw(**update), tenants=[])
    client.create_collection.assert_not_called()


def _existing(properties: dict, num_partitions: int = 16) -> dict:
    return {
        "properties": properties,
        "num_partitions": num_partitions,
        "fields": [{"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 4}}],
    }


def test_existing_collection_accepts_isolation_as_returned_by_milvus(monkeypatch: pytest.MonkeyPatch) -> None:
    # Milvus returns property values as strings.
    _fake_client(monkeypatch, collection_exists=True, desc=_existing({PARTITION_KEY_ISOLATION_PROPERTY: "true"}, 64))
    _milvus(_hnsw(partition_key_isolation=True, num_partitions=64))


def test_existing_collection_without_isolation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_client(monkeypatch, collection_exists=True, desc=_existing({}))
    with pytest.raises(ValueError, match="incompatible collection properties"):
        _milvus(_hnsw(partition_key_isolation=True))


def test_existing_collection_with_other_num_partitions_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_client(monkeypatch, collection_exists=True, desc=_existing({}, 16))
    with pytest.raises(ValueError, match="num_partitions=16, expected 64"):
        _milvus(_hnsw(num_partitions=64))


def test_tls_options_reach_every_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client_cls, _, _ = _fake_client(monkeypatch)
    db_config = MilvusConfig(
        uri="https://milvus.example:19530", secure=True, server_pem_path="/certs/ca.pem", server_name="milvus"
    ).to_dict()

    db = _milvus(_hnsw(), db_config=db_config)
    with db.init():
        pass

    assert client_cls.call_count == 2
    for call in client_cls.call_args_list:
        assert call.kwargs["secure"] is True
        assert call.kwargs["server_pem_path"] == "/certs/ca.pem"
        assert call.kwargs["server_name"] == "milvus"


def test_plain_connection_passes_no_tls_options(monkeypatch: pytest.MonkeyPatch) -> None:
    client_cls, _, _ = _fake_client(monkeypatch)
    _milvus(_hnsw(), db_config=MilvusConfig(uri="http://milvus:19530").to_dict())
    kwargs = client_cls.call_args.kwargs
    assert not {"secure", "server_pem_path", "server_name"} & kwargs.keys()


def test_describe_setup_is_json_serializable(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, _ = _fake_client(monkeypatch)
    db = _milvus(_hnsw(partition_key_isolation=True), db_config={"uri": "http://x", "replica_number": 3})
    client.describe_collection.return_value = {
        "num_shards": 1,
        "num_partitions": 16,
        "consistency_level": 2,
        "properties": {PARTITION_KEY_ISOLATION_PROPERTY: "true"},
        "fields": [{"name": "labels", "type": DataType.VARCHAR, "is_partition_key": True, "params": {}}],
    }
    client.list_indexes.return_value = ["vector_idx", "tenant_idx"]
    client.describe_index.side_effect = lambda _c, name: {"index_name": name, "pending_index_rows": 0}
    client.describe_replica.return_value = [SimpleNamespace(id=7, group_nodes=(1, 2, 3), shards=[object()])]
    client.get_server_version.return_value = "v3.0.7"

    with db.init():
        setup = db.describe_setup()

    json.dumps(setup)
    assert setup["server_version"] == "v3.0.7"
    assert setup["collection"]["num_partitions"] == 16
    assert setup["collection"]["properties"] == {PARTITION_KEY_ISOLATION_PROPERTY: "true"}
    assert setup["fields"][0] == {"name": "labels", "type": "VARCHAR", "is_partition_key": True, "params": {}}
    assert set(setup["indexes"]) == {"vector_idx", "tenant_idx"}
    assert setup["replica_number_requested"] == 3
    assert setup["replicas"][0]["nodes"] == [1, 2, 3]
    assert setup["tls"] is False


def test_hnsw_cli_passes_isolation_partitions_and_tls(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    monkeypatch.setattr(milvus_cli, "run", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(
        milvus_cli.MilvusHNSW,
        [
            "--case-type", "CloudMultiTenantSearchCase",
            "--uri", "https://milvus:19530",
            "--m", "16", "--ef-construction", "200", "--ef-search", "200",
            "--partition-key-isolation",
            "--num-partitions", "64",
            "--secure", "--server-pem-path", "/certs/ca.pem", "--server-name", "milvus",
            "--dry-run",
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    case_config = captured["db_case_config"]
    assert (case_config.use_partition_key, case_config.partition_key_isolation, case_config.num_partitions) == (
        True,
        True,
        64,
    )
    db_config = captured["db_config"]
    assert (db_config.secure, db_config.server_pem_path, db_config.server_name) == (True, "/certs/ca.pem", "milvus")


def test_hnsw_cli_defaults_leave_the_leaderboard_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    monkeypatch.setattr(milvus_cli, "run", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(
        milvus_cli.MilvusHNSW,
        ["--case-type", "CloudMultiTenantSearchCase", "--uri", "http://milvus:19530",
         "--m", "16", "--ef-construction", "200", "--ef-search", "200", "--dry-run"],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].partition_key_isolation is False
    assert captured["db_case_config"].num_partitions is None
    assert captured["db_config"].secure is False


def test_cli_rejects_isolation_without_partition_key() -> None:
    parameters = {
        "case_type": "Performance768D1M",
        "use_partition_key": None,
        "partition_key_isolation": True,
        "num_partitions": None,
        "force_merge_enabled": True,
        "force_merge_target_size_mb": None,
    }
    with pytest.raises(click.UsageError, match="need a partition key"):
        milvus_cli._apply_milvus_case_defaults(_hnsw(use_partition_key=False), parameters)


def test_cli_rejects_certificate_options_without_secure() -> None:
    parameters = {
        "db_label": "",
        "uri": "http://milvus:19530",
        "user_name": None,
        "password": None,
        "num_shards": 1,
        "replica_number": 1,
        "collection_name": "VDBBench",
        "secure": False,
        "server_pem_path": "/certs/ca.pem",
        "server_name": None,
    }
    with pytest.raises(click.UsageError, match="need --secure"):
        milvus_cli._build_milvus_config(parameters)


def _segment_not_found() -> MilvusException:
    return MilvusException(code=600, message="segment not found[segment=1]")


def test_listing_segments_retries_when_a_compaction_drops_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seen on Milvus 3.0.7 right after flush, while sort compactions replace segments.
    _, client, _ = _fake_client(monkeypatch)
    monkeypatch.setattr(milvus_module.time, "sleep", lambda _s: None)
    segment = SimpleNamespace(segment_id=1, is_sorted=True, state_name="Flushed", level_name="L1")
    client.list_persistent_segments.side_effect = [_segment_not_found(), _segment_not_found(), [segment]]

    db = _milvus(_hnsw())
    with db.init():
        db._wait_for_segments_sorted()

    assert client.list_persistent_segments.call_count == 3


def test_listing_segments_gives_up_after_max_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, _ = _fake_client(monkeypatch)
    monkeypatch.setattr(milvus_module.time, "sleep", lambda _s: None)
    client.list_persistent_segments.side_effect = _segment_not_found()

    db = _milvus(_hnsw())
    with db.init(), pytest.raises(MilvusException, match="segment not found"):
        db._force_merge_source_segment_ids()

    assert client.list_persistent_segments.call_count == milvus_module.MILVUS_LIST_SEGMENTS_MAX_ATTEMPTS


def test_listing_segments_does_not_retry_other_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, _ = _fake_client(monkeypatch)
    client.list_persistent_segments.side_effect = MilvusException(code=100, message="collection not found")

    db = _milvus(_hnsw())
    with db.init(), pytest.raises(MilvusException, match="collection not found"):
        db._wait_for_segments_sorted()

    assert client.list_persistent_segments.call_count == 1

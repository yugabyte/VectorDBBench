"""Dataset tenant ground truth for CloudMultiTenantSearchCase (backend/tenant_ground_truth.py)."""

import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vectordb_bench.backend import task_runner
from vectordb_bench.backend import tenant_ground_truth as tgt
from vectordb_bench.backend.cases import CaseType, CloudMultiTenantSearchCase
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import EmptyDBCaseConfig, MetricType
from vectordb_bench.backend.data_source import DatasetSource
from vectordb_bench.backend.dataset import DatasetWithSizeType
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.backend.runner.serial_runner import SerialSearchRunner
from vectordb_bench.backend.task_runner import CaseRunner, RunningStatus
from vectordb_bench.cli import cli as common_cli
from vectordb_bench.metric import Metric
from vectordb_bench.models import CaseConfig, TaskConfig, TaskStage


def _brute_force(
    train_ids: np.ndarray,
    train_vecs: np.ndarray,
    queries: np.ndarray,
    query_tenants: list[int],
    tenant_count: int,
    k: int,
    metric: MetricType,
) -> list[list[int]]:
    """Reference: full sort of each query's tenant rows."""
    out = []
    for query, tenant in zip(queries, query_tenants, strict=True):
        mask = train_ids % tenant_count == tenant
        ids, x = train_ids[mask], train_vecs[mask].astype(np.float64)
        q = query.astype(np.float64)
        if metric == MetricType.COSINE:
            d = 1 - (x @ q) / (np.linalg.norm(x, axis=1) * np.linalg.norm(q))
        elif metric == MetricType.IP:
            d = -(x @ q)
        else:
            d = ((x - q) ** 2).sum(axis=1)
        order = np.lexsort((ids, d))[:k]
        out.append(ids[order].tolist())
    return out


def _batches(ids: np.ndarray, vecs: np.ndarray, size: int):
    for start in range(0, len(ids), size):
        yield ids[start : start + size], vecs[start : start + size]


@pytest.mark.parametrize("metric", [MetricType.COSINE, MetricType.IP, MetricType.L2])
@pytest.mark.parametrize("k", [3, 50])
def test_compute_matches_brute_force(monkeypatch: pytest.MonkeyPatch, metric: MetricType, k: int) -> None:
    # Small row blocks so a tenant's rows span several blocks and several batches.
    monkeypatch.setattr(tgt, "_ROW_BLOCK", 7)
    rng = np.random.default_rng(1)
    tenant_count, dim = 5, 8
    ids = rng.permutation(400).astype(np.int64)
    vecs = rng.standard_normal((400, dim)).astype(np.float32)
    queries = rng.standard_normal((30, dim)).astype(np.float32)
    query_tenants = rng.integers(0, tenant_count, size=30)

    got, rows = tgt.compute_tenant_ground_truth(
        _batches(ids, vecs, 64), queries, query_tenants, tenant_count, k, metric
    )

    assert rows == 400
    expected = _brute_force(ids, vecs, queries, query_tenants, tenant_count, k, metric)
    assert got == expected
    # 80 rows per tenant: k=50 fits, so every row is full.
    assert all(len(row) == k for row in got)


def test_compute_short_tenant_returns_fewer_than_k() -> None:
    ids = np.arange(6, dtype=np.int64)  # tenants 0,1,2 with 2 rows each
    vecs = np.eye(6, dtype=np.float32)
    got, _ = tgt.compute_tenant_ground_truth(_batches(ids, vecs, 4), vecs[:1], np.array([0]), 3, 5, MetricType.COSINE)
    assert got == [[0, 3]]


def test_compute_single_tenant_is_global_top_k() -> None:
    rng = np.random.default_rng(2)
    ids = np.arange(300, dtype=np.int64)
    vecs = rng.standard_normal((300, 6)).astype(np.float32)
    queries = rng.standard_normal((10, 6)).astype(np.float32)
    got, _ = tgt.compute_tenant_ground_truth(
        _batches(ids, vecs, 100), queries, np.zeros(10, dtype=np.int64), 1, 10, MetricType.COSINE
    )
    x = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    expected = np.argsort(-(q.astype(np.float64) @ x.T.astype(np.float64)), axis=1, kind="stable")[:, :10]
    assert got == expected.tolist()


def test_compute_orders_ties_by_id() -> None:
    ids = np.array([9, 3, 6, 0], dtype=np.int64)  # one tenant
    vecs = np.ones((4, 2), dtype=np.float32)  # every row at the same distance
    got, _ = tgt.compute_tenant_ground_truth(
        _batches(ids, vecs, 2), np.ones((1, 2), dtype=np.float32), np.array([0]), 3, 4, MetricType.L2
    )
    assert got == [[0, 3, 6, 9]]


def test_compute_rejects_unsupported_metric() -> None:
    with pytest.raises(ValueError, match="supports"):
        tgt.compute_tenant_ground_truth([], np.zeros((1, 2)), np.array([0]), 1, 1, MetricType.HAMMING)


def test_assign_query_tenants_matches_the_serial_runners_draw() -> None:
    labels = [f"tenant_{i:04d}" for i in range(1000)]
    rng = random.Random(0)
    expected = [labels[rng.randrange(len(labels))] for _ in range(25)]
    assert tgt.assign_query_tenants(labels, 25) == expected


def test_compare_ground_truth_uses_id_sets() -> None:
    check = tgt.compare_ground_truth([[1, 2, 3], [4, 5, 6]], [[3, 2, 1], [4, 5, 7]], k=3)
    assert check == {
        "queries": 2,
        "same_id_set": 1,
        "mean_overlap": pytest.approx(5 / 6),
        "min_overlap": pytest.approx(2 / 3),
    }


def test_iter_train_batches_needs_train_files() -> None:
    with pytest.raises(ValueError, match="train files"):
        list(tgt.iter_train_batches(SimpleNamespace(train_files=[])))


class _FakeDataset:
    def __init__(self, ids: np.ndarray, vecs: np.ndarray):
        self.train_files = ["train.parquet"]
        self.data = SimpleNamespace(
            train_id_field="id", train_vector_field="emb", metric_type=MetricType.COSINE, size=len(ids)
        )
        self._df = pd.DataFrame({"id": ids, "emb": list(vecs)})

    def iter_batches(self, batch_size: int):
        for start in range(0, len(self._df), batch_size):
            yield self._df.iloc[start : start + batch_size]


def test_dataset_tenant_ground_truth_maps_labels_to_tenants() -> None:
    rng = np.random.default_rng(3)
    ids = np.arange(200, dtype=np.int64)
    vecs = rng.standard_normal((200, 4)).astype(np.float32)
    labels = [f"t{i}" for i in range(4)]
    case = SimpleNamespace(
        tenant_distribution="uniform_by_id_mod",
        tenant_count=4,
        tenant_labels=lambda: labels,
        dataset=_FakeDataset(ids, vecs),
    )
    queries = rng.standard_normal((6, 4)).astype(np.float32)
    query_tenants = ["t2", "t0", "t3", "t3", "t1", "t2"]

    gt, info = tgt.dataset_tenant_ground_truth(case, queries.tolist(), query_tenants, k=5)

    expected = _brute_force(ids, vecs, queries, [2, 0, 3, 3, 1, 2], 4, 5, MetricType.COSINE)
    assert gt == expected
    assert all(i % 4 == t for row, t in zip(gt, [2, 0, 3, 3, 1, 2], strict=True) for i in row)
    assert info["source"] == "dataset"
    assert info["train_rows_read"] == 200
    assert info["queries_with_fewer_than_k"] == 0


def test_dataset_tenant_ground_truth_rejects_other_distributions() -> None:
    case = SimpleNamespace(tenant_distribution="hash", tenant_labels=list)
    with pytest.raises(ValueError, match="uniform_by_id_mod"):
        tgt.dataset_tenant_ground_truth(case, [], [], k=1)


def test_multitenant_case_tenant_ground_truth_option() -> None:
    assert CloudMultiTenantSearchCase().tenant_ground_truth == "db"
    assert CloudMultiTenantSearchCase(tenant_ground_truth="dataset").tenant_ground_truth == "dataset"
    with pytest.raises(ValueError, match="tenant_ground_truth must be one of"):
        CloudMultiTenantSearchCase(tenant_ground_truth="file")
    with pytest.raises(ValueError, match="unfiltered"):
        CloudMultiTenantSearchCase(tenant_ground_truth="dataset", filter_rate=0.01)


def test_cli_passes_tenant_ground_truth_to_the_case() -> None:
    parameters = {
        "case_type": "CloudMultiTenantSearchCase",
        "tenant_count": 10,
        "tenant_prefix": "tenant_",
        "tenant_id_width": 4,
        "payload_profile": "ids_only",
        "tenant_ground_truth": "dataset",
        "dataset_with_size_type": None,
        "cloud_filter_rate": None,
        "cloud_label_percentage": None,
    }
    assert common_cli.get_custom_case_config(parameters)["tenant_ground_truth"] == "dataset"


class _ExactDB:
    """Minimal DB: search returns the tenant's ids in a fixed order; exact search returns ground truth."""

    name = "fake"

    def __init__(self, exact: dict[str, list[int]], results: dict[str, list[int]]):
        self.exact = exact
        self.results = results

    @contextmanager
    def init(self):
        yield

    def prepare_filter(self, filters: object) -> None:
        pass

    @staticmethod
    def supports_payload_profile(_payload_profile: PayloadProfile) -> bool:
        return True

    def supports_exact_tenant_search(self) -> bool:
        return True

    def exact_tenant_search(self, query: list[float], k: int, tenant: str) -> list[int]:
        return self.exact[tenant][:k]

    def search_embedding(self, query: list[float], k: int, tenant: str | None = None, **kwargs) -> list[int]:
        return self.results[tenant][:k]


def test_serial_runner_uses_given_tenants_and_checks_against_exact_search() -> None:
    tenants = ["a", "b", "a"]
    db = _ExactDB(
        exact={"a": [1, 2, 3], "b": [4, 5, 6]},
        results={"a": [1, 2, 9], "b": [4, 5, 6]},
    )
    ground_truth = [[1, 2, 3], [4, 5, 7], [1, 2, 3]]  # query 1 disagrees with the DB's exact search
    runner = SerialSearchRunner(
        db=db,
        test_data=[[0.0, 1.0]] * 3,
        ground_truth=ground_truth,
        k=3,
        tenant_labels=["a", "b"],
        measure_recall=True,
        query_tenants=tenants,
        exact_check_queries=2,
    )

    recall, *_, recall_stats = runner.search((runner.test_data, ground_truth))

    assert recall == pytest.approx(round((2 / 3 + 2 / 3 + 2 / 3) / 3, 4))
    check = recall_stats["tenant_ground_truth_check"]
    assert check["queries"] == 2
    assert check["same_id_set"] == 1


def test_serial_runner_rejects_tenant_count_mismatch() -> None:
    db = _ExactDB(exact={}, results={"a": [1]})
    runner = SerialSearchRunner(
        db=db,
        test_data=[[0.0]] * 2,
        ground_truth=[[1], [1]],
        k=1,
        tenant_labels=["a"],
        query_tenants=["a"],
    )
    with pytest.raises(ValueError, match="query tenants"):
        runner.search((runner.test_data, [[1], [1]]))


def _dataset_mode_runner(stages: list[TaskStage]) -> CaseRunner:
    case_config = CaseConfig(
        case_id=CaseType.CloudMultiTenantSearchCase,
        k=3,
        custom_case={
            "dataset_with_size_type": DatasetWithSizeType.CohereSmall.value,
            "tenant_count": 4,
            "tenant_ground_truth": "dataset",
        },
    )
    return CaseRunner(
        run_id="tenant-gt",
        config=TaskConfig(
            db=DB.Test,
            db_config=DB.Test.config_cls(),
            db_case_config=EmptyDBCaseConfig(),
            case_config=case_config,
            stages=stages,
        ),
        ca=case_config.case,
        status=RunningStatus.PENDING,
        dataset_source=DatasetSource.S3,
    )


def test_search_only_run_prepares_train_files_in_dataset_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _dataset_mode_runner([TaskStage.SEARCH_SERIAL])
    prepared = {}
    dataset_cls = type(runner.ca.dataset)
    monkeypatch.setattr(dataset_cls, "prepare", lambda _self, *_a, **kw: prepared.update(kw))
    monkeypatch.setattr(dataset_cls, "resolve_search_files", lambda _self, **_kw: None)
    monkeypatch.setattr(CaseRunner, "init_db", lambda _self, _drop_old=True: None)

    runner._pre_run(drop_old=False)

    assert prepared["with_train_files"] is True


def test_search_only_run_skips_train_files_in_db_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _dataset_mode_runner([TaskStage.SEARCH_SERIAL])
    runner.ca.tenant_ground_truth = "db"
    prepared = {}
    dataset_cls = type(runner.ca.dataset)
    monkeypatch.setattr(dataset_cls, "prepare", lambda _self, *_a, **kw: prepared.update(kw))
    monkeypatch.setattr(dataset_cls, "resolve_search_files", lambda _self, **_kw: None)
    monkeypatch.setattr(CaseRunner, "init_db", lambda _self, _drop_old=True: None)

    runner._pre_run(drop_old=False)

    assert prepared["with_train_files"] is False


def test_serial_runner_gets_the_dataset_ground_truth(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _dataset_mode_runner([TaskStage.SEARCH_SERIAL])
    runner.ca.dataset.test_data = [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    runner.db = _ExactDB(exact={}, results={})
    runner.db.need_normalize_cosine = lambda: False
    calls = {}

    def fake_ground_truth(_case: object, queries: list, query_tenants: list[str], k: int) -> tuple:
        calls.update(queries=queries, query_tenants=query_tenants, k=k)
        return [[1], [2], [3]], {"source": "dataset", "k": k}

    monkeypatch.setattr(task_runner, "dataset_tenant_ground_truth", fake_ground_truth)

    runner._init_search_runner()

    serial = runner.serial_search_runner
    expected_tenants = tgt.assign_query_tenants(runner.ca.tenant_labels(), 3)
    assert calls == {"queries": runner.ca.dataset.test_data, "query_tenants": expected_tenants, "k": 3}
    assert serial.query_tenants == expected_tenants
    assert serial.ground_truth == [[1], [2], [3]]
    assert serial.measure_recall is True
    assert serial.exact_check_queries == task_runner.TENANT_GROUND_TRUTH_CHECK_QUERIES

    runner.tenant_ground_truth_check = {"queries": 3, "same_id_set": 3}
    m = Metric()
    runner._record_setup_parameters(m)
    assert m.additional_parameters["tenant_ground_truth"] == {
        "source": "dataset",
        "k": 3,
        "check_against_db_exact_search": {"queries": 3, "same_id_set": 3},
    }
    assert "db_setup" not in m.additional_parameters  # the fake DB has no describe_setup


def test_db_mode_records_whether_the_db_has_exact_search() -> None:
    runner = _dataset_mode_runner([TaskStage.SEARCH_SERIAL])
    runner.ca.tenant_ground_truth = "db"
    runner.db = SimpleNamespace(supports_exact_tenant_search=lambda: False)
    m = Metric()
    runner._record_setup_parameters(m)
    assert m.additional_parameters["tenant_ground_truth"] == {"source": "none", "k": 3}


def test_multitenant_result_does_not_name_the_neighbors_file(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _dataset_mode_runner([TaskStage.SEARCH_SERIAL])
    runner.tenant_ground_truth_info = {"source": "dataset", "k": 3}

    class SerialRunner:
        def run(self) -> tuple:
            return (1.0, 1.0, 0.01, 0.01, 0.01, {}, {}), 0.1

    def fake_init_search_runners(self: CaseRunner) -> None:
        self.serial_search_runner = SerialRunner()

    monkeypatch.setattr(CaseRunner, "_init_search_runners", fake_init_search_runners)
    runner.ca.dataset.gt_data = SimpleNamespace(path=Path("neighbors.parquet"), row_count=1000, width=1000)

    metrics = runner._run_perf_case(drop_old=False)

    assert "ground_truth" not in metrics.additional_parameters
    assert metrics.additional_parameters["tenant_ground_truth"] == {"source": "dataset", "k": 3}

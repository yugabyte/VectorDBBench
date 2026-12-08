"""Exact per-tenant ground truth for CloudMultiTenantSearchCase, computed from the dataset's train files.

The multi-tenant case has no ground-truth file per tenant. In ``db`` mode (the default) the serial runner
asks the database for an exact per-tenant search (``VectorDB.exact_tenant_search``), so recall is measured
only for databases that implement it, each against its own exact search. In ``dataset`` mode the client
computes the exact top-k of each query among its tenant's train rows, so every database is scored against
the same ground truth.
"""

import logging
import random
import time
from collections.abc import Iterable, Iterator, Sequence

import numpy as np

from .clients.api import MetricType

log = logging.getLogger(__name__)

TENANT_GROUND_TRUTH_DB = "db"
TENANT_GROUND_TRUTH_DATASET = "dataset"
TENANT_GROUND_TRUTH_SOURCES = (TENANT_GROUND_TRUTH_DB, TENANT_GROUND_TRUTH_DATASET)

# Train rows read per batch, and rows per distance block: a block's distance matrix is
# (queries of one tenant) x _ROW_BLOCK float64 values.
TRAIN_BATCH_SIZE = 100_000
_ROW_BLOCK = 10_000
_SUPPORTED_METRICS = (MetricType.COSINE, MetricType.IP, MetricType.L2)


def assign_query_tenants(tenant_labels: Sequence[str], query_count: int, seed: int = 0) -> list[str]:
    """The tenant each serial query searches: one draw per query from random.Random(seed).

    The serial runner and the dataset ground truth both use this, so the ground truth of a query is
    computed for the tenant the query is sent to.
    """
    rng = random.Random(seed)
    return [tenant_labels[rng.randrange(len(tenant_labels))] for _ in range(query_count)]


def _prepare_vectors(vectors: np.ndarray, metric: MetricType) -> tuple[np.ndarray, np.ndarray | None]:
    """float64 vectors (unit length for COSINE) and, for L2, their squared norms."""
    x = np.asarray(vectors, dtype=np.float64)
    if metric == MetricType.COSINE:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, np.finfo(np.float64).tiny), None
    if metric == MetricType.L2:
        return x, np.einsum("ij,ij->i", x, x)
    return x, None


def _distances(
    q: np.ndarray, q_sq: np.ndarray | None, x: np.ndarray, x_sq: np.ndarray | None, metric: MetricType
) -> np.ndarray:
    """Distance of every query row to every train row; smaller is nearer."""
    dot = q @ x.T
    if metric == MetricType.COSINE:
        return 1.0 - dot
    if metric == MetricType.IP:
        return -dot
    # Squared L2 ranks the same as L2.
    return q_sq[:, None] - 2.0 * dot + x_sq[None, :]


def compute_tenant_ground_truth(
    batches: Iterable[tuple[np.ndarray, np.ndarray]],
    queries: np.ndarray,
    query_tenant_ids: np.ndarray,
    tenant_count: int,
    k: int,
    metric: MetricType,
) -> tuple[list[list[int]], int]:
    """Exact top-k ids of each query among the train rows of its tenant.

    Args:
        batches: (ids, vectors) per train batch; a row's tenant is ``id % tenant_count``, the case's
            ``uniform_by_id_mod`` distribution.
        queries: (query_count, dim) query vectors.
        query_tenant_ids: (query_count,) tenant index of each query.
        tenant_count: number of tenants.
        k: neighbors per query.
        metric: COSINE, IP or L2.

    Returns:
        The ground truth (one id list per query, nearest first; shorter than k only when the tenant has
        fewer than k rows) and the number of train rows read.
    """
    if metric not in _SUPPORTED_METRICS:
        msg = f"tenant ground truth supports {[m.value for m in _SUPPORTED_METRICS]}, not {metric}"
        raise ValueError(msg)
    if k <= 0:
        msg = f"k must be greater than 0, got {k}"
        raise ValueError(msg)

    q_all, q_sq_all = _prepare_vectors(queries, metric)
    query_tenant_ids = np.asarray(query_tenant_ids, dtype=np.int64)
    queries_by_tenant = {
        int(tenant): np.flatnonzero(query_tenant_ids == tenant) for tenant in np.unique(query_tenant_ids)
    }

    best_d = np.full((len(q_all), k), np.inf)
    best_id = np.full((len(q_all), k), -1, dtype=np.int64)
    rows_read = 0

    for batch_ids, batch_vectors in batches:
        ids = np.asarray(batch_ids, dtype=np.int64)
        vectors = np.asarray(batch_vectors)
        rows_read += len(ids)
        row_tenants = ids % tenant_count
        order = np.argsort(row_tenants, kind="stable")
        sorted_tenants = row_tenants[order]
        for tenant, qidx in queries_by_tenant.items():
            lo = np.searchsorted(sorted_tenants, tenant, side="left")
            hi = np.searchsorted(sorted_tenants, tenant, side="right")
            q = q_all[qidx]
            q_sq = q_sq_all[qidx] if q_sq_all is not None else None
            for start in range(lo, hi, _ROW_BLOCK):
                rows = order[start : min(start + _ROW_BLOCK, hi)]
                x, x_sq = _prepare_vectors(vectors[rows], metric)
                d = _distances(q, q_sq, x, x_sq, metric)
                block_ids = ids[rows]
                if d.shape[1] > k:
                    keep = np.argpartition(d, k - 1, axis=1)[:, :k]
                    d = np.take_along_axis(d, keep, axis=1)
                    block_ids = block_ids[keep]
                else:
                    block_ids = np.broadcast_to(block_ids, d.shape)
                merged_d = np.concatenate([best_d[qidx], d], axis=1)
                merged_id = np.concatenate([best_id[qidx], block_ids], axis=1)
                # Nearest first; equal distances in id order, so the result does not depend on read order.
                top = np.lexsort((merged_id, merged_d), axis=-1)[:, :k]
                best_d[qidx] = np.take_along_axis(merged_d, top, axis=1)
                best_id[qidx] = np.take_along_axis(merged_id, top, axis=1)

    return [row[row >= 0].tolist() for row in best_id], rows_read


def iter_train_batches(dataset: object, batch_size: int = TRAIN_BATCH_SIZE) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(ids, vectors) of every train batch of a prepared DatasetManager."""
    if not getattr(dataset, "train_files", None):
        msg = (
            "dataset tenant ground truth needs the train files, but the dataset was prepared without them; "
            "prepare it with with_train_files=True"
        )
        raise ValueError(msg)
    id_field = dataset.data.train_id_field
    vector_field = dataset.data.train_vector_field
    for df in dataset.iter_batches(batch_size):
        yield df[id_field].to_numpy(dtype=np.int64), np.stack(df[vector_field].to_numpy())


def dataset_tenant_ground_truth(
    case: object,
    queries: Sequence[Sequence[float]],
    query_tenants: Sequence[str],
    k: int,
) -> tuple[list[list[int]], dict]:
    """Exact per-tenant ground truth of a CloudMultiTenantSearchCase from its dataset's train files.

    Returns the ground truth and a dict that describes how it was computed, for the result's
    additional_parameters.
    """
    if case.tenant_distribution != "uniform_by_id_mod":
        msg = (
            "dataset tenant ground truth supports tenant_distribution=uniform_by_id_mod, "
            f"not {case.tenant_distribution}"
        )
        raise ValueError(msg)
    tenant_index = {label: i for i, label in enumerate(case.tenant_labels())}
    query_tenant_ids = np.array([tenant_index[label] for label in query_tenants], dtype=np.int64)
    metric = case.dataset.data.metric_type

    started = time.perf_counter()
    log.info(
        f"Computing exact per-tenant ground truth from the train files: {len(queries)} queries, "
        f"{case.tenant_count} tenants, k={k}, metric={metric.value}"
    )
    ground_truth, rows_read = compute_tenant_ground_truth(
        iter_train_batches(case.dataset),
        np.asarray(queries),
        query_tenant_ids,
        case.tenant_count,
        k,
        metric,
    )
    seconds = round(time.perf_counter() - started, 2)

    short = sum(1 for row in ground_truth if len(row) < k)
    if short:
        log.warning(f"{short} of {len(ground_truth)} queries have fewer than k={k} rows in their tenant")
    expected_rows = getattr(case.dataset.data, "size", None)
    if expected_rows is not None and rows_read != expected_rows:
        log.warning(f"Read {rows_read} train rows; the dataset declares {expected_rows}")
    log.info(f"Per-tenant ground truth computed in {seconds}s from {rows_read} train rows")

    info = {
        "source": TENANT_GROUND_TRUTH_DATASET,
        "k": k,
        "metric": metric.value,
        "queries": len(ground_truth),
        "train_rows_read": rows_read,
        "queries_with_fewer_than_k": short,
        "seconds": seconds,
    }
    return ground_truth, info


def compare_ground_truth(expected: Sequence[Sequence[int]], actual: Sequence[Sequence[int]], k: int) -> dict:
    """How far two ground truths agree, comparing each query's top-k as an id set (ties aside)."""
    overlaps = []
    same = 0
    for exp, act in zip(expected, actual, strict=True):
        exp_set, act_set = set(exp[:k]), set(act[:k])
        same += exp_set == act_set
        overlaps.append(len(exp_set & act_set) / max(len(exp_set), 1))
    return {
        "queries": len(overlaps),
        "same_id_set": same,
        "mean_overlap": round(float(np.mean(overlaps)), 6) if overlaps else None,
        "min_overlap": round(float(np.min(overlaps)), 6) if overlaps else None,
    }

from __future__ import annotations

import numpy as np
import pytest
import zarr

from hapstore import HapStore, HapStoreDosageRequest, HapStoreHaplotypeBatch
from hapstore import store as store_module


def test_create_and_read_roundtrip(tmp_path, synthetic_arrays):
    store_path = tmp_path / "panel.zarr"
    store = HapStore(store_path, mode="w")

    store.create_chromosome(chrom="1", **synthetic_arrays)

    assert store.has_chromosome("chr1")
    assert store.has_chromosome("1")
    assert store.chromosomes == ["chr1"]
    assert store.n_samples("chr1") == 2
    assert store.n_haplotypes("chr1") == 4
    assert store.n_variants("chr1") == 4

    h = store.haplotypes("1")
    np.testing.assert_array_equal(h, synthetic_arrays["haplotypes"])

    info = store.variant_info("chr1")
    np.testing.assert_array_equal(info["pos"], synthetic_arrays["variant_pos"])
    assert info["vid"] == synthetic_arrays["vid"].tolist()
    assert info["ref"] == synthetic_arrays["ref"].tolist()
    assert info["alt"] == synthetic_arrays["alt"].tolist()
    np.testing.assert_array_equal(info["genetic_pos"], synthetic_arrays["genetic_positions"])

    attrs = store.attrs("chr1")
    assert attrs["missing_sentinel"] == 255
    assert attrs["has_missing"] is True
    assert attrs["chunk_variant_size"] == 4
    assert attrs["chunk_haplotype_size"] == 4
    assert attrs["chunk_sample_size"] is None


def test_duplicate_chromosome_raises(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "dup.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays)

    with pytest.raises(ValueError, match="already exists"):
        store.create_chromosome(chrom="chr1", **synthetic_arrays)


def test_create_chromosome_rejects_invalid_contract_before_writing(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "invalid.zarr", mode="w")
    invalid_haps = np.asarray(synthetic_arrays["haplotypes"], dtype=np.int16)
    invalid_haps[0, 0] = 2

    with pytest.raises(ValueError, match="only 0, 1"):
        store.create_chromosome(chrom="1", haplotypes=invalid_haps, **{
            key: value for key, value in synthetic_arrays.items() if key != "haplotypes"
        })
    assert store.has_chromosome("1") is False

    with pytest.raises(ValueError, match="sample_ids must be unique"):
        store.create_chromosome(
            chrom="1",
            **{**synthetic_arrays, "sample_ids": ["s1", "s1"]},
        )
    assert store.has_chromosome("1") is False

    with pytest.raises(ValueError, match="non-decreasing"):
        store.create_chromosome(
            chrom="1",
            **{**synthetic_arrays, "variant_pos": np.asarray([100, 300, 200, 400])},
        )
    assert store.has_chromosome("1") is False


def test_variant_alias_lookup_rejects_ambiguous_positions(
    tmp_path,
    synthetic_arrays,
    monkeypatch,
):
    store = HapStore(tmp_path / "ambiguous.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **{
            **synthetic_arrays,
            "variant_pos": np.asarray([100, 100, 300, 400]),
            "vid": ["v1", "v2", ".", "."],
        },
    )
    alias_scans: list[set[str]] = []
    original_alias_scanner = store._scan_variant_aliases

    def recording_alias_scanner(**kwargs):
        alias_scans.append(set(kwargs["aliases"]))
        return original_alias_scanner(**kwargs)

    monkeypatch.setattr(store, "_scan_variant_aliases", recording_alias_scanner)

    with pytest.raises(ValueError, match="ambiguous variant alias"):
        store.read_dosages("1", variant_ids=["1:100"])
    with pytest.raises(ValueError, match="ambiguous variant alias"):
        store.read_dosages("1", variant_ids=["1:100"])
    with pytest.raises(ValueError, match="missing"):
        store.read_dosages("1", variant_ids=["."])
    with pytest.raises(ValueError, match="missing"):
        store.read_dosages("1", variant_ids=["."])
    assert alias_scans == [{"1:100"}, {"."}]


def test_variant_id_resolution_scans_metadata_chunks_and_caches_requests(
    tmp_path,
    synthetic_arrays,
    monkeypatch,
):
    store = HapStore(tmp_path / "chunked_aliases.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
    )
    metadata_reads: list[tuple[str, slice]] = []
    original_getitem = zarr.Array.__getitem__

    def recording_getitem(array, selection):
        if array.path.endswith("variants/vid") or array.path.endswith("variants/pos"):
            metadata_reads.append((array.path, selection))
        return original_getitem(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", recording_getitem)
    observed = store.read_dosages(
        "1",
        variant_ids=["v4", "1:100", "v4"],
        workers=1,
        missing="sentinel",
    )
    expected = store.genotypes("1")[:, [3, 0, 3]].astype(np.float32)

    np.testing.assert_array_equal(observed, expected)
    assert metadata_reads
    assert all(isinstance(selection, slice) for _path, selection in metadata_reads)
    assert all(
        int(selection.stop) - int(selection.start) <= 2
        for _path, selection in metadata_reads
    )
    assert store._variant_index_cache == {}
    assert store._resolved_variant_alias_cache["chr1"] == {"v4": 3, "1:100": 0}

    metadata_reads.clear()
    cached = store.read_dosages(
        "1",
        variant_ids=["1:100", "v4"],
        workers=1,
        missing="sentinel",
    )
    np.testing.assert_array_equal(cached, store.genotypes("1")[:, [0, 3]].astype(np.float32))
    assert metadata_reads == []

    full_map = store.variant_index_map("1")
    assert full_map["v1"] == 0
    assert full_map["chr1:400"] == 3


def test_delete_chromosome(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "delete.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays)

    store.delete_chromosome("1")
    assert store.has_chromosome("chr1") is False


def test_haplotype_variant_slice_and_sample_mask(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "slice.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays)

    sub = store.haplotypes("chr1", variant_slice=(1, 3))
    np.testing.assert_array_equal(sub, synthetic_arrays["haplotypes"][:, 1:3])

    sample_mask = np.asarray([True, False])
    sub_masked = store.haplotypes("chr1", sample_mask=sample_mask)
    np.testing.assert_array_equal(sub_masked, synthetic_arrays["haplotypes"][0:2, :])


def test_create_chromosome_with_2d_chunks_enables_sample_subset_reads(tmp_path, synthetic_arrays):
    store_path = tmp_path / "chunks_v2.zarr"
    store = HapStore(store_path, mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    root = store.root
    assert int(root.attrs["schema_version"]) >= 2

    chrom = root["chr1"]
    assert tuple(chrom["haplotypes"].chunks) == (2, 2)
    assert tuple(chrom["genotypes"].chunks) == (1, 2)

    mask = np.asarray([False, True])
    h = store.haplotypes("1", sample_mask=mask)
    np.testing.assert_array_equal(h, synthetic_arrays["haplotypes"][2:4, :])

    g = store.genotypes("1", sample_mask=mask)
    np.testing.assert_array_equal(g, store.genotypes("1")[1:2, :])


def test_genotypes_on_the_fly_and_stored(tmp_path, synthetic_arrays):
    expected = np.asarray(
        [
            [1, 2, 0, 255],
            [0, 1, 2, 255],
        ],
        dtype=np.uint8,
    )

    store_a = HapStore(tmp_path / "geno_a.zarr", mode="w")
    store_a.create_chromosome(chrom="1", **synthetic_arrays, store_genotypes=False)
    got_a = store_a.genotypes("1")
    np.testing.assert_array_equal(got_a, expected)

    store_b = HapStore(tmp_path / "geno_b.zarr", mode="w")
    store_b.create_chromosome(chrom="1", **synthetic_arrays, store_genotypes=True)
    got_b = store_b.genotypes("1")
    np.testing.assert_array_equal(got_b, expected)


def test_iter_blocks_genotypes_default_blocks_match_direct(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "iter_blocks_default.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    blocks = list(store.iter_blocks("1", data="genotypes"))

    assert [(block.start, block.stop) for block in blocks] == [(0, 2), (2, 4)]
    np.testing.assert_array_equal(
        np.concatenate([block.values for block in blocks], axis=1),
        store.genotypes("1"),
    )
    np.testing.assert_array_equal(
        np.concatenate([block.variant_indices for block in blocks]),
        np.arange(4, dtype=np.int64),
    )
    np.testing.assert_array_equal(
        np.concatenate([block.positions for block in blocks]),
        synthetic_arrays["variant_pos"],
    )
    assert blocks[0].ref == ("A", "C")
    assert blocks[0].alt == ("G", "T")
    assert blocks[0].vid == ("v1", "v2")
    np.testing.assert_allclose(blocks[0].genetic_pos, synthetic_arrays["genetic_positions"][:2])


def test_iter_blocks_preserves_requested_variant_and_sample_order(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "iter_blocks_order.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    requested_variants = np.asarray([3, 0, 2], dtype=np.int64)
    requested_samples = np.asarray([1, 0], dtype=np.int64)
    blocks = list(
        store.iter_blocks(
            "1",
            block_size=2,
            variant_indices=requested_variants,
            sample_indices=requested_samples,
            data="genotypes",
        )
    )

    assert [tuple(block.variant_indices.tolist()) for block in blocks] == [(3, 0), (2,)]
    assert [block.vid for block in blocks] == [("v4", "v1"), ("v3",)]
    got = np.concatenate([block.values for block in blocks], axis=1)
    expected = store.genotypes("1")[np.ix_(requested_samples, requested_variants)]
    np.testing.assert_array_equal(got, expected)


def test_iter_blocks_haplotypes_sample_mask_match_direct(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "iter_blocks_haps.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=3,
        chunk_haplotype_size=2,
    )

    full_blocks = list(store.iter_blocks("1", block_size=2, data="haplotypes"))
    full = np.concatenate([block.values for block in full_blocks], axis=1)
    np.testing.assert_array_equal(full, store.haplotypes("1"))

    sample_mask = np.asarray([False, True])
    blocks = list(store.iter_blocks("1", block_size=2, sample_mask=sample_mask, data="haplotypes"))
    got = np.concatenate([block.values for block in blocks], axis=1)

    np.testing.assert_array_equal(got, store.haplotypes("1", sample_mask=sample_mask))
    assert all(block.data == "haplotypes" for block in blocks)
    assert all(tuple(block.sample_indices.tolist()) == (1,) for block in blocks)


def test_iter_blocks_genotype_fallback_matches_stored_genotypes(tmp_path, synthetic_arrays):
    hap_only = HapStore(tmp_path / "iter_blocks_hap_only.zarr", mode="w")
    hap_only.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        store_genotypes=False,
    )

    stored = HapStore(tmp_path / "iter_blocks_stored.zarr", mode="w")
    stored.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    variants = np.asarray([3, 1, 0], dtype=np.int64)
    hap_blocks = list(hap_only.iter_blocks("1", block_size=2, variant_indices=variants, data="genotypes"))
    stored_blocks = list(stored.iter_blocks("1", block_size=2, variant_indices=variants, data="genotypes"))

    np.testing.assert_array_equal(
        np.concatenate([block.values for block in hap_blocks], axis=1),
        np.concatenate([block.values for block in stored_blocks], axis=1),
    )


def test_read_dosages_contiguous_matches_genotypes(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "dosage_contiguous.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
    )

    got = store.read_dosages("1", variant_indices=np.asarray([0, 1, 2]), workers=2)
    expected = store.genotypes("1", variant_slice=(0, 3)).astype(np.float32)
    np.testing.assert_array_equal(got, expected)


def test_read_dosages_unsorted_variant_ids_preserve_request_order(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "dosage_ids.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
    )

    got = store.read_dosages("chr1", variant_ids=["v3", "v1", "v2"], workers=4)
    expected = store.genotypes("1")[:, [2, 0, 1]].astype(np.float32)
    np.testing.assert_array_equal(got, expected)


def test_read_dosages_worker_counts_are_equal(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "dosage_workers.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
        store_genotypes=True,
    )

    request = np.asarray([3, 0, 2, 1], dtype=np.int64)
    one = store.read_dosages("1", variant_indices=request, sample_indices=[1, 0], workers=1)
    many = store.read_dosages("1", variant_indices=request, sample_indices=[1, 0], workers=4)
    np.testing.assert_allclose(one, many, equal_nan=True)


@pytest.mark.parametrize("store_genotypes", [False, True])
def test_sparse_serial_reads_are_chunk_bounded_and_preserve_order(tmp_path, store_genotypes):
    n_variants = 16
    alternating = np.arange(n_variants, dtype=np.uint8) % 2
    haplotypes = np.vstack(
        [alternating, 1 - alternating, np.zeros(n_variants, dtype=np.uint8), alternating]
    )
    haplotypes[:, 15] = 255
    store = HapStore(tmp_path / f"sparse_serial_{store_genotypes}.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        haplotypes=haplotypes,
        variant_pos=np.arange(1, n_variants + 1, dtype=np.int64) * 100,
        sample_ids=np.asarray(["s1", "s2"], dtype=object),
        ref=np.asarray(["A"] * n_variants, dtype=object),
        alt=np.asarray(["G"] * n_variants, dtype=object),
        vid=np.asarray([f"v{i}" for i in range(n_variants)], dtype=object),
        genetic_positions=np.arange(n_variants, dtype=np.float64) / 10.0,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=store_genotypes,
    )
    requested_variants = np.asarray([15, 0, 15, 8], dtype=np.int64)
    requested_samples = np.asarray([1, 0, 1], dtype=np.int64)
    expected_u8 = store.genotypes("1")[np.ix_(requested_samples, requested_variants)]
    expected = expected_u8.astype(np.float32)
    expected[expected_u8 == 255] = np.nan

    observed = store.read_dosages(
        "1",
        variant_indices=requested_variants,
        sample_indices=requested_samples,
        workers=1,
    )
    sparse_metrics = store.last_read_metrics

    np.testing.assert_allclose(observed, expected, equal_nan=True)
    assert sparse_metrics["span_variants"] == 16
    assert sparse_metrics["read_span_variants"] == 3
    assert sparse_metrics["max_read_span_variants"] == 1
    assert sparse_metrics["variant_groups"] == 3

    blocks = list(
        store.iter_blocks(
            "1",
            block_size=4,
            variant_indices=requested_variants,
            sample_indices=requested_samples,
            data="genotypes",
        )
    )
    assert len(blocks) == 1
    np.testing.assert_array_equal(blocks[0].values, expected_u8)
    np.testing.assert_array_equal(blocks[0].variant_indices, requested_variants)
    assert blocks[0].vid == ("v15", "v0", "v15", "v8")
    np.testing.assert_array_equal(blocks[0].positions, np.asarray([1600, 100, 1600, 900]))

    store.read_dosages("1", variant_indices=np.arange(n_variants), workers=1)
    dense_metrics = store.last_read_metrics
    assert dense_metrics["variant_groups"] == 1
    assert dense_metrics["read_span_variants"] == n_variants


def test_read_dosages_auto_workers_match_serial(tmp_path, synthetic_arrays, monkeypatch):
    store = HapStore(tmp_path / "dosage_auto_workers.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
    )

    monkeypatch.setenv("HAPSTORE_READ_WORKERS", "3")
    request = np.asarray([3, 0, 2, 1], dtype=np.int64)
    auto = store.read_dosages("1", variant_indices=request, workers="auto")
    metrics = store.last_read_metrics
    serial = store.read_dosages("1", variant_indices=request, workers=1)
    np.testing.assert_allclose(auto, serial, equal_nan=True)
    assert metrics["auto_worker_source"] == "HAPSTORE_READ_WORKERS"
    assert 1 <= int(metrics["workers"]) <= 3


def test_read_dosages_auto_default_cap_is_sixteen(monkeypatch):
    monkeypatch.delenv("HAPSTORE_READ_WORKERS", raising=False)
    monkeypatch.delenv("HAPSTORE_AUTO_READ_WORKERS", raising=False)
    monkeypatch.delenv("HAPSTORE_READ_AUTO_MAX_WORKERS", raising=False)
    monkeypatch.delenv("HAPSTORE_READ_AUTO_MAX", raising=False)
    monkeypatch.setattr(store_module, "_available_read_cpu_count", lambda: (32, "test"))
    monkeypatch.setattr(
        store_module,
        "_available_read_memory_bytes",
        lambda _cpu_count: (64 * 1024**3, "test"),
    )

    workers, policy = store_module._resolve_read_worker_count(
        "auto",
        n_tasks=100,
        n_sample_groups=10,
        n_variant_groups=10,
        n_samples=150_000,
        n_variants=5_000,
        row_chunk=7_500,
        variant_chunk=500,
        dataset="haplotypes",
    )

    assert workers == 16
    assert policy["auto_worker_cap"] == 16
    assert policy["auto_worker_cap_source"] == "default"
    assert policy["auto_worker_source"] == "large_tile_grid"


def test_auto_read_cpu_count_respects_affinity_and_slurm(monkeypatch):
    monkeypatch.setattr(store_module.os, "sched_getaffinity", lambda _pid: set(range(12)), raising=False)
    monkeypatch.setattr(store_module.os, "cpu_count", lambda: 32)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")

    count, source = store_module._available_read_cpu_count()

    assert count == 4
    assert source == "SLURM_CPUS_PER_TASK"


def test_auto_read_workers_are_capped_by_estimated_tile_memory(monkeypatch):
    monkeypatch.delenv("HAPSTORE_READ_WORKERS", raising=False)
    monkeypatch.delenv("HAPSTORE_AUTO_READ_WORKERS", raising=False)
    monkeypatch.setattr(store_module, "_available_read_cpu_count", lambda: (16, "test"))
    monkeypatch.setattr(
        store_module,
        "_available_read_memory_bytes",
        lambda _cpu_count: (1024 * 1024**2, "test"),
    )

    workers, policy = store_module._resolve_read_worker_count(
        "auto",
        n_tasks=100,
        n_sample_groups=10,
        n_variant_groups=10,
        n_samples=150_000,
        n_variants=5_000,
        row_chunk=7_500,
        variant_chunk=500,
        dataset="haplotypes",
        estimated_tile_bytes=200 * 1024**2,
        output_bytes=100 * 1024**2,
    )

    assert workers == 2
    assert policy["auto_memory_worker_cap"] == 2
    assert policy["auto_memory_budget_mb"] == pytest.approx(412.0)


def test_read_dosages_bounds_in_flight_tiles(tmp_path, synthetic_arrays, monkeypatch):
    store = HapStore(tmp_path / "dosage_bounded_futures.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
    )
    monkeypatch.setenv("HAPSTORE_READ_VARIANT_GROUP_CHUNKS", "1")
    monkeypatch.setenv("HAPSTORE_READ_SAMPLE_GROUP_CHUNKS", "1")

    got = store.read_dosages(
        "1",
        variant_indices=np.asarray([0, 1, 2, 3]),
        sample_indices=np.asarray([0, 1]),
        workers=2,
    )
    metrics = store.last_read_metrics

    expected = store.read_dosages(
        "1",
        variant_indices=np.asarray([0, 1, 2, 3]),
        sample_indices=np.asarray([0, 1]),
        workers=1,
    )
    np.testing.assert_allclose(got, expected, equal_nan=True)
    assert metrics["n_tiles"] > metrics["max_in_flight_tiles"]
    assert metrics["max_in_flight_tiles"] == metrics["workers"] == 2


def test_read_dosages_missing_modes(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "dosage_missing.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays, chunk_variant_size=1, chunk_haplotype_size=2)

    as_nan = store.read_dosages("1", variant_indices=[3], missing="nan", workers=2)
    assert np.isnan(as_nan[0, 0])
    assert np.isnan(as_nan[1, 0])

    as_sentinel = store.read_dosages("1", variant_indices=[3], missing="sentinel", workers=2)
    np.testing.assert_array_equal(as_sentinel, np.asarray([[255.0], [255.0]], dtype=np.float32))


def test_read_dosages_stored_and_haplotype_only_are_equal(tmp_path, synthetic_arrays):
    hap_only = HapStore(tmp_path / "dosage_hap_only.zarr", mode="w")
    hap_only.create_chromosome(chrom="1", **synthetic_arrays, chunk_variant_size=1, chunk_haplotype_size=2)

    stored = HapStore(tmp_path / "dosage_stored.zarr", mode="w")
    stored.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    request = ["v4", "v1", "v3"]
    got_hap = hap_only.read_dosages("1", variant_ids=request, workers=4)
    got_stored = stored.read_dosages("1", variant_ids=request, workers=4)
    np.testing.assert_allclose(got_hap, got_stored, equal_nan=True)


def test_variant_maf_matches_direct_numpy_and_handles_missing(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "maf_direct.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    table = store.variant_maf("1", block_size=2)

    np.testing.assert_array_equal(table["variant_indices"], np.arange(4, dtype=np.int64))
    np.testing.assert_allclose(table["allele_frequency"][:3], np.asarray([0.25, 0.75, 0.5]))
    np.testing.assert_allclose(table["maf"][:3], np.asarray([0.25, 0.25, 0.5]))
    assert np.isnan(table["allele_frequency"][3])
    assert np.isnan(table["maf"][3])
    np.testing.assert_array_equal(table["alt_allele_count"], np.asarray([1, 3, 2, 0]))
    np.testing.assert_array_equal(table["called_genotype_count"], np.asarray([2, 2, 2, 0]))
    np.testing.assert_array_equal(table["called_allele_count"], np.asarray([4, 4, 4, 0]))
    np.testing.assert_array_equal(table["positions"], synthetic_arrays["variant_pos"])
    np.testing.assert_array_equal(table["vid"], synthetic_arrays["vid"])


def test_variant_maf_sample_subset_and_non_monomorphic_indices(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "maf_subset.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    subset = store.variant_maf("1", sample_indices=[1], include_metadata=False)

    np.testing.assert_allclose(subset["maf"][:3], np.asarray([0.0, 0.5, 0.0]))
    assert np.isnan(subset["maf"][3])
    np.testing.assert_array_equal(
        store.non_monomorphic_variant_indices("1", sample_indices=[1]),
        np.asarray([1], dtype=np.int64),
    )


def test_variant_maf_haplotype_fallback_matches_stored_and_filters_in_request_order(tmp_path, synthetic_arrays):
    hap_only = HapStore(tmp_path / "maf_hap_only.zarr", mode="w")
    hap_only.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        store_genotypes=False,
    )
    stored = HapStore(tmp_path / "maf_stored.zarr", mode="w")
    stored.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        store_genotypes=True,
    )

    variants = np.asarray([2, 0, 3], dtype=np.int64)
    hap_table = hap_only.variant_maf("1", variant_indices=variants, min_maf=0.1)
    stored_table = stored.variant_maf("1", variant_indices=variants, min_maf=0.1)

    np.testing.assert_array_equal(hap_table["variant_indices"], np.asarray([2, 0], dtype=np.int64))
    np.testing.assert_array_equal(hap_table["positions"], np.asarray([300, 100], dtype=np.int64))
    np.testing.assert_allclose(hap_table["maf"], stored_table["maf"])
    np.testing.assert_array_equal(hap_table["alt_allele_count"], stored_table["alt_allele_count"])


def test_read_dosage_batch_window_matrix_and_project(tmp_path, synthetic_arrays, monkeypatch):
    store = HapStore(tmp_path / "dosage_batch.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        **synthetic_arrays,
        chunk_variant_size=1,
        chunk_haplotype_size=2,
    )

    selected_metadata: list[np.ndarray] = []
    alias_scans: list[set[str]] = []
    original_metadata_reader = store._read_variant_metadata_block
    original_alias_scanner = store._scan_variant_aliases

    def recording_metadata_reader(**kwargs):
        selected_metadata.append(np.asarray(kwargs["variant_indices"], dtype=np.int64))
        return original_metadata_reader(**kwargs)

    def recording_alias_scanner(**kwargs):
        alias_scans.append(set(kwargs["aliases"]))
        return original_alias_scanner(**kwargs)

    monkeypatch.setattr(store, "_read_variant_metadata_block", recording_metadata_reader)
    monkeypatch.setattr(store, "_scan_variant_aliases", recording_alias_scanner)
    monkeypatch.setattr(
        store,
        "variant_info",
        lambda _chrom: (_ for _ in ()).throw(AssertionError("full metadata read")),
    )
    batch = store.read_dosage_batch(
        "1",
        [
            HapStoreDosageRequest("a", variant_ids=["v3", "v1"]),
            {"request_id": "b", "variant_ids": ["v2", "v3"]},
            ("c", [1, 2]),
        ],
        workers=4,
    )
    assert alias_scans == [{"v1", "v2", "v3"}]
    assert len(selected_metadata) == 1
    np.testing.assert_array_equal(selected_metadata[0], np.asarray([0, 1, 2]))
    assert batch.variant_ids == ("v1", "v2", "v3")
    np.testing.assert_array_equal(batch.positions, synthetic_arrays['variant_pos'][:3])
    assert batch.ref == tuple(synthetic_arrays['ref'][:3])
    assert batch.alt == tuple(synthetic_arrays['alt'][:3])
    expected_a = store.read_dosages("1", variant_ids=["v3", "v1"], workers=1)
    np.testing.assert_allclose(batch.window_matrix("a"), expected_a, equal_nan=True)

    weights = np.asarray([0.5, -1.0], dtype=np.float32)
    np.testing.assert_allclose(
        batch.project("a", weights),
        expected_a @ weights,
        equal_nan=True,
    )


def test_read_dosage_batch_rejects_duplicate_request_ids(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "duplicate_dosage_requests.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays)

    with pytest.raises(ValueError, match="request IDs must be unique"):
        store.read_dosage_batch(
            "1",
            [
                HapStoreDosageRequest("duplicate", variant_ids=["v1"]),
                HapStoreDosageRequest("duplicate", variant_ids=["v2"]),
            ],
        )


def test_mode_enforcement_and_missing_chrom(tmp_path, synthetic_arrays):
    store_path = tmp_path / "mode.zarr"
    writer = HapStore(store_path, mode="w")
    writer.create_chromosome(chrom="1", **synthetic_arrays)

    reader = HapStore(store_path, mode="r")

    with pytest.raises(ValueError, match="read-only"):
        reader.create_chromosome(chrom="2", **synthetic_arrays)

    with pytest.raises(ValueError, match="read-only"):
        reader.delete_chromosome("1")

    with pytest.raises(KeyError, match="not found"):
        reader.haplotypes("chr2")


def test_cross_chrom_sample_consistency_check(tmp_path, synthetic_arrays):
    store = HapStore(tmp_path / "sample_consistency.zarr", mode="w")
    store.create_chromosome(chrom="1", **synthetic_arrays)

    bad = dict(synthetic_arrays)
    bad["sample_ids"] = np.asarray(["x1", "x2"], dtype=object)
    with pytest.raises(ValueError, match="sample ID ordering mismatch"):
        store.create_chromosome(chrom="2", **bad)


def _random_haplotype_store(tmp_path, *, n_samples=37, n_variants=23, store_genotypes=False, missing=False):
    rng = np.random.default_rng(7)
    haps = rng.integers(0, 2, size=(2 * n_samples, n_variants), dtype=np.uint8)
    if missing:
        haps[5, 3] = 255
    store = HapStore(tmp_path / "haps.zarr", mode="w")
    store.create_chromosome(
        chrom="1",
        haplotypes=haps,
        variant_pos=np.arange(1, n_variants + 1, dtype=np.int64) * 100,
        sample_ids=np.asarray([f"s{i}" for i in range(n_samples)], dtype=object),
        ref=np.asarray(["A"] * n_variants, dtype=object),
        alt=np.asarray(["G"] * n_variants, dtype=object),
        vid=np.asarray([f"v{i}" for i in range(n_variants)], dtype=object),
        chunk_variant_size=4,
        chunk_haplotype_size=6,
        store_genotypes=store_genotypes,
    )
    return store, haps


def _expected_haplotypes(haps, samples, variants):
    rows = np.empty(2 * len(samples), dtype=np.int64)
    rows[0::2] = 2 * np.asarray(samples)
    rows[1::2] = 2 * np.asarray(samples) + 1
    return haps[np.ix_(rows, np.asarray(variants))]


@pytest.mark.parametrize("store_genotypes", [False, True])
@pytest.mark.parametrize("workers", [1, 4])
def test_read_haplotypes_preserves_sample_and_variant_order(tmp_path, store_genotypes, workers):
    store, haps = _random_haplotype_store(tmp_path, store_genotypes=store_genotypes)
    samples = [30, 2, 2, 17, 0, 36]
    variants = [22, 3, 4, 3, 0, 11]
    got = store.read_haplotypes("1", variant_indices=variants, sample_indices=samples, workers=workers)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got, _expected_haplotypes(haps, samples, variants))


def test_read_haplotypes_mask_matches_legacy_reader_and_all_samples(tmp_path):
    store, haps = _random_haplotype_store(tmp_path)
    mask = np.zeros(37, dtype=bool)
    mask[::2] = True  # exactly half the samples: the legacy reader's fancy-indexing path
    span = (5, 19)
    legacy = store.haplotypes("1", variant_slice=span, sample_mask=mask)
    threaded = store.read_haplotypes("1", variant_indices=np.arange(*span), sample_indices=mask, workers=4)
    np.testing.assert_array_equal(threaded, legacy)
    np.testing.assert_array_equal(store.read_haplotypes("1", variant_ids=["v0", "v22"], workers=4), haps[:, [0, 22]])
    assert store.last_read_metrics["output"] == "haplotypes"
    assert store.last_read_metrics["n_tiles"] > 1


def test_read_haplotypes_keeps_missing_sentinel(tmp_path):
    store, haps = _random_haplotype_store(tmp_path, missing=True)
    for workers in (1, 4):
        got = store.read_haplotypes("1", variant_indices=[3], sample_indices=[2], workers=workers)
        np.testing.assert_array_equal(got[:, 0], haps[[4, 5], 3])
        assert got[1, 0] == 255


def test_read_haplotype_batch_reads_overlapping_windows_once(tmp_path):
    store, haps = _random_haplotype_store(tmp_path)
    windows = [("w0", list(range(0, 10))), ("w1", list(range(5, 15))), ("w2", [20, 18, 18])]
    batch = store.read_haplotype_batch("1", windows, sample_indices=[4, 1, 9], workers=4)
    assert isinstance(batch, HapStoreHaplotypeBatch)
    np.testing.assert_array_equal(batch.variant_indices, np.r_[np.arange(15), 18, 20])
    assert batch.matrix.shape == (6, 17) and batch.request_ids == ("w0", "w1", "w2")
    for request_id, variants in windows:
        np.testing.assert_array_equal(batch.window_matrix(request_id), _expected_haplotypes(haps, [4, 1, 9], variants))
    assert batch.variant_ids[:2] == ("v0", "v1")
    np.testing.assert_array_equal(batch.positions[:2], [100, 200])
    empty = store.read_haplotype_batch("1", [], sample_indices=[0, 1])
    assert empty.matrix.shape == (4, 0)


def test_read_dosage_batch_unchanged_by_shared_union_planner(tmp_path):
    store, haps = _random_haplotype_store(tmp_path)
    batch = store.read_dosage_batch("1", [("a", [7, 2]), ("b", [2, 9])], sample_indices=[3, 0], workers=4)
    dos = (haps[0::2] + haps[1::2]).astype(np.float32)
    np.testing.assert_array_equal(batch.window_matrix("a"), dos[np.ix_([3, 0], [7, 2])])
    np.testing.assert_array_equal(batch.variant_indices, [2, 7, 9])


@pytest.mark.parametrize(
    "samples, variants",
    [
        (np.arange(37), np.arange(23)),  # every tile is a slice on both axes
        (np.arange(5, 30), np.r_[2:9, 15:21]),  # contiguous rows, gapped columns
        (np.r_[0:10, 20:30], np.arange(4, 19)),  # gapped rows, contiguous columns
    ],
)
def test_slice_fast_path_matches_direct_selection(tmp_path, samples, variants):
    store, haps = _random_haplotype_store(tmp_path, store_genotypes=False)
    got = store.read_haplotypes("1", variant_indices=variants, sample_indices=samples, workers=4)
    np.testing.assert_array_equal(got, _expected_haplotypes(haps, samples, variants))
    assert store.last_read_metrics["n_tiles"] > 1
    dos = store.read_dosages("1", variant_indices=variants, sample_indices=samples, workers=4)
    serial = store.read_dosages("1", variant_indices=variants, sample_indices=samples, workers=1)
    np.testing.assert_array_equal(dos, serial)
    np.testing.assert_array_equal(dos, (haps[0::2] + haps[1::2])[np.ix_(samples, variants)])


def test_index_selector_and_haplotype_rows():
    assert store_module._index_selector(np.asarray([3, 4, 5])) == slice(3, 6)
    assert isinstance(store_module._index_selector(np.asarray([3, 5])), np.ndarray)
    assert isinstance(store_module._index_selector(np.asarray([4, 3])), np.ndarray)
    np.testing.assert_array_equal(store_module._haplotype_rows(np.asarray([2, 0])), [4, 5, 0, 1])


@pytest.mark.parametrize("output", ["haplotypes", "dosages"])
def test_threaded_read_copies_tiles_in_reader_threads(tmp_path, monkeypatch, output):
    """Tiles are written into the output by the reader threads, not serially by the caller."""
    import threading

    store, haps = _random_haplotype_store(tmp_path)
    monkeypatch.setenv("HAPSTORE_READ_VARIANT_GROUP_CHUNKS", "1")
    monkeypatch.setenv("HAPSTORE_READ_SAMPLE_GROUP_CHUNKS", "1")
    threads: list[str] = []
    original_assign = store_module._assign

    def recording_assign(*args, **kwargs):
        threads.append(threading.current_thread().name)
        return original_assign(*args, **kwargs)

    monkeypatch.setattr(store_module, "_assign", recording_assign)
    samples, variants = list(range(37)), list(range(23))
    if output == "haplotypes":
        got = store.read_haplotypes("1", variant_indices=variants, sample_indices=samples, workers=4)
        np.testing.assert_array_equal(got, _expected_haplotypes(haps, samples, variants))
    else:
        got = store.read_dosages("1", variant_indices=variants, sample_indices=samples, workers=4, dtype="uint8",
                                 missing="sentinel")
        np.testing.assert_array_equal(got, haps[0::2] + haps[1::2])
    assert store.last_read_metrics["n_tiles"] > 1
    assert threads and all(name.startswith("hapstore-read") for name in threads)


@pytest.mark.parametrize("columns", [list(range(3, 15)), list(range(14, 2, -1)), [3, 4, 4, 5], [3, 5, 9], [7]])
def test_batch_window_matrix_returns_independent_copy(tmp_path, columns):
    """window_matrix equals the indexed union columns for consecutive and other orders, and never aliases the union."""
    store, haps = _random_haplotype_store(tmp_path)
    samples = [4, 1, 9, 30]
    hb = store.read_haplotype_batch("1", [("w", columns), ("x", [0, 20])], sample_indices=samples, workers=2)
    got = hb.window_matrix("w")
    np.testing.assert_array_equal(got, _expected_haplotypes(haps, samples, columns))
    assert got.dtype == np.uint8 and got.flags.c_contiguous and not np.shares_memory(got, hb.matrix)

    db = store.read_dosage_batch("1", [("w", columns), ("x", [0, 20])], sample_indices=samples, workers=2)
    expected = store.read_dosages("1", variant_indices=columns, sample_indices=samples, workers=1)
    dm = db.window_matrix("w")
    np.testing.assert_allclose(dm, expected, equal_nan=True)
    assert dm.flags.c_contiguous and not np.shares_memory(dm, db.matrix)
    weights = np.linspace(-1.0, 1.0, len(columns)).astype(np.float32)
    np.testing.assert_allclose(db.project("w", weights), expected @ weights, rtol=1e-6)

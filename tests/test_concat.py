from __future__ import annotations

import numpy as np
import pytest

from hapstore import HapStore, concat_hapstores, ingest_arrays


def _split_fixture_arrays(synthetic_arrays: dict) -> tuple[dict, dict]:
    h = synthetic_arrays["haplotypes"]
    left = {
        "haplotypes": np.asarray(h[0:2, :], dtype=np.uint8),
        "variant_pos": synthetic_arrays["variant_pos"],
        "sample_ids": np.asarray(["s1"], dtype=object),
        "ref": synthetic_arrays["ref"],
        "alt": synthetic_arrays["alt"],
        "vid": synthetic_arrays["vid"],
        "genetic_positions": synthetic_arrays["genetic_positions"],
        "populations": np.asarray(["P1"], dtype=object),
    }
    right = {
        "haplotypes": np.asarray(h[2:4, :], dtype=np.uint8),
        "variant_pos": synthetic_arrays["variant_pos"],
        "sample_ids": np.asarray(["s2"], dtype=object),
        "ref": synthetic_arrays["ref"],
        "alt": synthetic_arrays["alt"],
        "vid": synthetic_arrays["vid"],
        "genetic_positions": synthetic_arrays["genetic_positions"],
        "populations": np.asarray(["P2"], dtype=object),
    }
    return left, right


def test_concat_samples_roundtrip(tmp_path, synthetic_arrays):
    left, right = _split_fixture_arrays(synthetic_arrays)
    s1 = ingest_arrays(output_zarr=tmp_path / "left.zarr", chrom="chr21", **left)
    s2 = ingest_arrays(output_zarr=tmp_path / "right.zarr", chrom=21, **right)

    out_path = tmp_path / "concat_samples.zarr"
    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_path,
        chrom="chr21",
        axis="samples",
        validate="full",
        n_workers=1,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        chunk_sample_size=1,
        compression_level=3,
        store_genotypes=True,
        attrs={"source": "concat_test"},
        overwrite=False,
    )

    merged = HapStore(out_path, mode="r")
    assert merged.has_chromosome("chr21")
    assert merged.sample_ids("chr21") == ["s1", "s2"]
    assert merged.n_samples("chr21") == 2
    assert merged.n_haplotypes("chr21") == 4
    assert merged.n_variants("chr21") == 4

    expected_h = np.concatenate([left["haplotypes"], right["haplotypes"]], axis=0)
    np.testing.assert_array_equal(merged.haplotypes("chr21"), expected_h)
    np.testing.assert_array_equal(merged.variant_positions("chr21"), synthetic_arrays["variant_pos"])

    attrs = merged.attrs("chr21")
    assert attrs["source"] == "concat_test"
    assert attrs["chunk_variant_size"] == 2
    assert attrs["chunk_haplotype_size"] == 2
    assert attrs["chunk_sample_size"] == 1


def test_concat_samples_parallel_equals_serial(tmp_path, synthetic_arrays):
    left, right = _split_fixture_arrays(synthetic_arrays)
    s1 = ingest_arrays(output_zarr=tmp_path / "left.zarr", chrom="chr21", **left)
    s2 = ingest_arrays(output_zarr=tmp_path / "right.zarr", chrom="chr21", **right)

    out_serial = tmp_path / "serial.zarr"
    out_parallel = tmp_path / "parallel.zarr"

    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_serial,
        chrom="chr21",
        axis="samples",
        validate="spot",
        n_workers=1,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        compression_level=3,
        overwrite=False,
    )
    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_parallel,
        chrom="chr21",
        axis="samples",
        validate="spot",
        n_workers=2,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        compression_level=3,
        overwrite=False,
    )

    a = HapStore(out_serial, mode="r")
    b = HapStore(out_parallel, mode="r")
    np.testing.assert_array_equal(a.haplotypes("chr21"), b.haplotypes("chr21"))
    np.testing.assert_array_equal(a.variant_positions("chr21"), b.variant_positions("chr21"))
    assert a.sample_ids("chr21") == b.sample_ids("chr21")


def test_concat_samples_default_layout_accepts_different_source_row_chunks(
    tmp_path, synthetic_arrays
):
    left, right_one = _split_fixture_arrays(synthetic_arrays)
    right = {
        **right_one,
        "haplotypes": np.concatenate(
            [right_one["haplotypes"], left["haplotypes"]], axis=0
        ),
        "sample_ids": np.asarray(["s2", "s3"], dtype=object),
        "populations": np.asarray(["P2", "P1"], dtype=object),
    }
    s1 = ingest_arrays(output_zarr=tmp_path / "left.zarr", chrom="chr21", **left)
    s2 = ingest_arrays(output_zarr=tmp_path / "right.zarr", chrom="chr21", **right)

    out_path = tmp_path / "concat_default.zarr"
    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_path,
        chrom="chr21",
        axis="samples",
    )

    merged = HapStore(out_path, mode="r")
    assert merged.sample_ids("chr21") == ["s1", "s2", "s3"]
    assert tuple(merged.root["chr21/haplotypes"].chunks) == (6, 4)


def test_concat_samples_direct_chunk_copy_logs_fastpath(tmp_path, synthetic_arrays, caplog):
    left, right = _split_fixture_arrays(synthetic_arrays)
    s1 = ingest_arrays(
        output_zarr=tmp_path / "left_fast.zarr",
        chrom="chr21",
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        compression_level=3,
        **left,
    )
    s2 = ingest_arrays(
        output_zarr=tmp_path / "right_fast.zarr",
        chrom="chr21",
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        compression_level=3,
        **right,
    )

    caplog.set_level("INFO")
    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=tmp_path / "fast_concat.zarr",
        chrom="chr21",
        axis="samples",
        validate="spot",
        n_workers=1,
        chunk_variant_size=2,
        chunk_haplotype_size=2,
        compression_level=3,
        store_genotypes=False,
        overwrite=False,
    )

    assert "COPY_FASTPATH axis=samples mode=source_chunks" in caplog.text


def test_concat_variants_roundtrip(tmp_path):
    sample_ids = np.asarray(["s1", "s2"], dtype=object)
    pops = np.asarray(["P1", "P1"], dtype=object)

    h_left = np.asarray(
        [
            [0, 1],
            [1, 1],
            [0, 0],
            [1, 0],
        ],
        dtype=np.uint8,
    )
    h_right = np.asarray(
        [
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )

    left = ingest_arrays(
        output_zarr=tmp_path / "left.zarr",
        chrom="chr21",
        haplotypes=h_left,
        variant_pos=np.asarray([100, 200], dtype=np.int64),
        sample_ids=sample_ids,
        ref=np.asarray(["A", "C"], dtype=object),
        alt=np.asarray(["G", "T"], dtype=object),
        vid=np.asarray(["v1", "v2"], dtype=object),
        genetic_positions=np.asarray([0.1, 0.2], dtype=np.float64),
        populations=pops,
    )
    right = ingest_arrays(
        output_zarr=tmp_path / "right.zarr",
        chrom="chr21",
        haplotypes=h_right,
        variant_pos=np.asarray([300, 400, 500], dtype=np.int64),
        sample_ids=sample_ids,
        ref=np.asarray(["G", "T", "A"], dtype=object),
        alt=np.asarray(["A", "C", "G"], dtype=object),
        vid=np.asarray(["v3", "v4", "v5"], dtype=object),
        genetic_positions=np.asarray([0.3, 0.4, 0.5], dtype=np.float64),
        populations=pops,
    )

    out_path = tmp_path / "concat_vars.zarr"
    concat_hapstores(
        input_stores=[left.path, right.path],
        output_store=out_path,
        chrom="chr21",
        axis="variants",
        validate="full",
        n_workers=1,
        chunk_variant_size=2,
        chunk_haplotype_size=4,
        compression_level=3,
        overwrite=False,
    )

    out = HapStore(out_path, mode="r")
    expected = np.concatenate([h_left, h_right], axis=1)
    np.testing.assert_array_equal(out.haplotypes("chr21"), expected)
    np.testing.assert_array_equal(out.variant_positions("chr21"), np.asarray([100, 200, 300, 400, 500], dtype=np.int64))

    parallel_out = tmp_path / "concat_vars_parallel.zarr"
    concat_hapstores(
        input_stores=[left.path, right.path],
        output_store=parallel_out,
        chrom="chr21",
        axis="variants",
        validate="full",
        n_workers=2,
        chunk_variant_size=2,
        chunk_haplotype_size=4,
        compression_level=3,
    )
    np.testing.assert_array_equal(HapStore(parallel_out, mode="r").haplotypes("chr21"), expected)


def test_concat_variants_duplicate_vid_raises_full_validate(tmp_path):
    sample_ids = np.asarray(["s1", "s2"], dtype=object)
    pops = np.asarray(["P1", "P1"], dtype=object)
    h = np.asarray([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.uint8)

    left = ingest_arrays(
        output_zarr=tmp_path / "left.zarr",
        chrom="chr21",
        haplotypes=h,
        variant_pos=np.asarray([100, 200], dtype=np.int64),
        sample_ids=sample_ids,
        ref=np.asarray(["A", "C"], dtype=object),
        alt=np.asarray(["G", "T"], dtype=object),
        vid=np.asarray(["dup", "v2"], dtype=object),
        genetic_positions=np.asarray([0.1, 0.2], dtype=np.float64),
        populations=pops,
    )
    right = ingest_arrays(
        output_zarr=tmp_path / "right.zarr",
        chrom="chr21",
        haplotypes=h,
        variant_pos=np.asarray([300, 400], dtype=np.int64),
        sample_ids=sample_ids,
        ref=np.asarray(["G", "T"], dtype=object),
        alt=np.asarray(["A", "C"], dtype=object),
        vid=np.asarray(["v3", "dup"], dtype=object),
        genetic_positions=np.asarray([0.3, 0.4], dtype=np.float64),
        populations=pops,
    )

    with pytest.raises(ValueError, match="duplicate variant IDs"):
        concat_hapstores(
            input_stores=[left.path, right.path],
            output_store=tmp_path / "out.zarr",
            chrom="chr21",
            axis="variants",
            validate="full",
            forbid_duplicate_variants=True,
        )


def test_overwrite_and_tmp_suffix_behavior(tmp_path, synthetic_arrays):
    left, right = _split_fixture_arrays(synthetic_arrays)
    s1 = ingest_arrays(output_zarr=tmp_path / "left.zarr", chrom="chr21", **left)
    s2 = ingest_arrays(output_zarr=tmp_path / "right.zarr", chrom="chr21", **right)

    out_path = tmp_path / "out.zarr"
    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_path,
        chrom="chr21",
        axis="samples",
        validate="spot",
        overwrite=False,
    )

    with pytest.raises(FileExistsError):
        concat_hapstores(
            input_stores=[s1.path, s2.path],
            output_store=out_path,
            chrom="chr21",
            axis="samples",
            validate="spot",
            overwrite=False,
        )

    concat_hapstores(
        input_stores=[s1.path, s2.path],
        output_store=out_path,
        chrom="chr21",
        axis="samples",
        validate="spot",
        overwrite=True,
    )


def _variant_source(tmp_path, name, h, pos0, sample_ids, chunk_variant_size, chunk_haplotype_size):
    n = int(h.shape[1])
    return ingest_arrays(
        output_zarr=tmp_path / f"{name}.zarr",
        chrom="chr21",
        haplotypes=h,
        variant_pos=(np.arange(pos0, pos0 + n, dtype=np.int64) + 1) * 10,
        sample_ids=sample_ids,
        ref=np.asarray(["A"] * n, dtype=object),
        alt=np.asarray(["G"] * n, dtype=object),
        vid=np.asarray([f"v{pos0 + i}" for i in range(n)], dtype=object),
        chunk_variant_size=chunk_variant_size,
        chunk_haplotype_size=chunk_haplotype_size,
        compression_level=3,
    )


def _concat_variants(tmp_path, name, sources, n_workers, chunk_variant_size, chunk_haplotype_size):
    out = tmp_path / f"{name}.zarr"
    concat_hapstores(
        input_stores=[s.path for s in sources],
        output_store=out,
        chrom="chr21",
        axis="variants",
        validate="full",
        n_workers=n_workers,
        chunk_variant_size=chunk_variant_size,
        chunk_haplotype_size=chunk_haplotype_size,
        compression_level=3,
    )
    return HapStore(out, mode="r")


def test_concat_variants_chunk_aligned_parallel_copies_chunks_and_matches_serial(tmp_path, capfd, caplog):
    rng = np.random.default_rng(7)
    sample_ids = np.asarray([f"s{i}" for i in range(5)], dtype=object)   # 10 haplotypes: hap chunks 4, 4, 2 (edge)
    widths = [4, 2, 6, 3]                                                  # whole chunks of 2, then a 3-wide last source
    hs = [rng.integers(0, 2, size=(10, w), dtype=np.uint8) for w in widths]
    sources, pos = [], 0
    for i, h in enumerate(hs):
        sources.append(_variant_source(tmp_path, f"src{i}", h, pos, sample_ids, 2, 4))
        pos += h.shape[1]

    serial = _concat_variants(tmp_path, "serial", sources, 1, 2, 4)
    caplog.set_level("INFO")
    parallel = _concat_variants(tmp_path, "parallel", sources, 3, 2, 4)

    expected = np.concatenate(hs, axis=1)
    np.testing.assert_array_equal(serial.haplotypes("chr21"), expected)
    np.testing.assert_array_equal(parallel.haplotypes("chr21"), expected)
    assert parallel.variant_info("chr21")["vid"] == serial.variant_info("chr21")["vid"]
    assert parallel.attrs("chr21")["n_variants"] == sum(widths)
    assert "COPY_FASTPATH axis=variants mode=source_chunks" in capfd.readouterr().out   # from the worker processes
    assert "COPY_PROGRESS 4/4 sources copied axis=variants" in caplog.text
    assert "Falling back to serial variant-axis concat" not in caplog.text


def test_concat_variants_misaligned_sources_fall_back_to_serial(tmp_path, caplog):
    rng = np.random.default_rng(8)
    sample_ids = np.asarray(["s1", "s2"], dtype=object)
    hs = [rng.integers(0, 2, size=(4, w), dtype=np.uint8) for w in (3, 2, 3)]   # first boundary inside a chunk of 2
    sources, pos = [], 0
    for i, h in enumerate(hs):
        sources.append(_variant_source(tmp_path, f"mis{i}", h, pos, sample_ids, 2, 4))
        pos += h.shape[1]

    caplog.set_level("INFO")
    out = _concat_variants(tmp_path, "mis_out", sources, 3, 2, 4)

    np.testing.assert_array_equal(out.haplotypes("chr21"), np.concatenate(hs, axis=1))
    assert "Falling back to serial variant-axis concat" in caplog.text


def test_concat_variants_direct_copy_skipped_when_codec_differs(tmp_path):
    rng = np.random.default_rng(9)
    sample_ids = np.asarray(["s1", "s2"], dtype=object)
    hs = [rng.integers(0, 2, size=(4, w), dtype=np.uint8) for w in (2, 2)]
    sources = [_variant_source(tmp_path, f"codec{i}", h, 2 * i, sample_ids, 2, 4) for i, h in enumerate(hs)]
    out = tmp_path / "codec_out.zarr"
    concat_hapstores(
        input_stores=[s.path for s in sources],
        output_store=out,
        chrom="chr21",
        axis="variants",
        n_workers=2,
        chunk_variant_size=2,
        chunk_haplotype_size=4,
        compression_level=5,          # re-encoded: chunks cannot be copied, values must still match
    )
    np.testing.assert_array_equal(HapStore(out, mode="r").haplotypes("chr21"), np.concatenate(hs, axis=1))

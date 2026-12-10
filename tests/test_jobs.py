"""Per-reference sharding (``--jobs``) and the annotate compression level.

Every sharded run must give exactly the output of the single-process run:
the pileup, QC-summary and error tables are compared with
``DataFrame.equals``; the annotate BAM is compared by record order and tag
values.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pysam
import pytest
from _helpers import get_bam_tags_as_string, setup_env

from sam_tagger.cli import AnnotateArgs, ErrorStatsArgs, PileupArgs, QcSummaryArgs
from sam_tagger.lib import run_annotate, run_error_stats, run_pileup, run_qc_summary

Q = "I"  # Phred 40
HDR = (
    "@HD\tVN:1.6\tSO:coordinate\n"
    "@SQ\tSN:seq1\tLN:28\n@SQ\tSN:seq2\tLN:26\n@SQ\tSN:seq3\tLN:30"
)

FASTA = {
    "seq1": "ACGT" * 7,
    "seq2": "AC" * 13,
    "seq3": "ACGTACGTACGTACGTACGTACGTACGTAC",
}

CFG = {
    "seq1": {
        "tc_primer_start_len": 8,
        "tc_primer_end_len": 8,
        "error_primer_start_len": 5,
        "error_primer_end_len": 5,
        "amp_primer_start_len": 8,
        "amp_primer_end_len": 8,
        "next_n": 5,
    },
    "seq2": {
        "tc_primer_start_len": 5,
        "tc_primer_end_len": 5,
        "error_primer_start_len": 5,
        "error_primer_end_len": 5,
        "amp_primer_start_len": 7,
        "amp_primer_end_len": 7,
        "next_n": 5,
    },
    "seq3": {
        "tc_primer_start_len": 5,
        "tc_primer_end_len": 5,
        "error_primer_start_len": 5,
        "error_primer_end_len": 5,
        "next_n": 5,
    },
}


def _cs(ref_span: str, read_span: str) -> str:
    """cs tag of an ungapped alignment (match runs + ``*refread`` substitutions)."""
    parts: list[str] = []
    run = 0
    for ref_base, read_base in zip(ref_span, read_span, strict=True):
        if ref_base == read_base:
            run += 1
            continue
        if run:
            parts.append(f":{run}")
            run = 0
        parts.append(f"*{ref_base.lower()}{read_base.lower()}")
    if run:
        parts.append(f":{run}")
    return "".join(parts)


def _read(ref: str, start: int, length: int, subs: dict[int, str] | None = None) -> tuple[str, str]:
    """A read of ``length`` bases from 1-based ``start`` plus its cs tag."""
    span = ref[start - 1 : start - 1 + length]
    bases = list(span)
    for offset, base in (subs or {}).items():
        bases[offset] = base
    read = "".join(bases)
    return read, _cs(span, read)


def _record(
    name: str, ref_name: str, start: int, read: str, cs: str, flag: int = 0
) -> str:
    return (
        f"{name}\t{flag}\t{ref_name}\t{start}\t60\t{len(read)}M\t*\t0\t0\t{read}"
        f"\t{Q * len(read)}\tcs:Z:{cs}\n"
    )


def _sam_records() -> str:
    s1, c1 = _read(FASTA["seq1"], 1, 28)
    s2, c2 = _read(FASTA["seq1"], 1, 24, {10: "C"})
    s3, c3 = _read(FASTA["seq1"], 5, 20)
    s4, c4 = _read(FASTA["seq2"], 1, 26)
    s5, c5 = _read(FASTA["seq2"], 1, 20, {7: "A"})
    s6, c6 = _read(FASTA["seq2"], 1, 13)
    return (
        _record("r1", "seq1", 1, s1, c1)
        + _record("r2", "seq1", 1, s2, c2)
        + _record("r3", "seq1", 5, s3, c3)
        + _record("r4", "seq2", 1, s4, c4)
        + _record("r5", "seq2", 1, s5, c5, flag=16)
        + _record("r6", "seq2", 1, s6, c6)
        + "u1\t4\t*\t0\t0\t*\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n"
    )


def _setup(tmp_path: Path, *, index: bool = True):
    setup = setup_env(tmp_path, CFG, HDR, _sam_records(), fasta=FASTA)
    if index:
        pysam.index(str(setup.input_bam))
    return setup


def _qnames(bam: Path) -> list[str]:
    with pysam.AlignmentFile(str(bam), "rb") as reader:
        return [record.query_name or "" for record in reader.fetch(until_eof=True)]


def test_pileup_jobs_produce_identical_output(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.parquet", tmp_path / "three.parquet"

    run_pileup(
        PileupArgs(input_bam=setup.input_bam, output=one, fasta=setup.fasta_path, jobs=1)
    )
    run_pileup(
        PileupArgs(input_bam=setup.input_bam, output=three, fasta=setup.fasta_path, jobs=3)
    )

    assert pl.read_parquet(one).equals(pl.read_parquet(three))


def test_pileup_jobs_above_reference_count(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, five = tmp_path / "one.parquet", tmp_path / "five.parquet"

    run_pileup(
        PileupArgs(input_bam=setup.input_bam, output=one, fasta=setup.fasta_path, jobs=1)
    )
    run_pileup(
        PileupArgs(input_bam=setup.input_bam, output=five, fasta=setup.fasta_path, jobs=5)
    )

    assert pl.read_parquet(one).equals(pl.read_parquet(five))


def test_qc_summary_jobs_produce_identical_output(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.parquet", tmp_path / "three.parquet"
    one_ld, three_ld = tmp_path / "one.ld.parquet", tmp_path / "three.ld.parquet"

    run_qc_summary(
        QcSummaryArgs(
            input_bam=setup.input_bam,
            output=one,
            config=setup.config_path,
            fasta=setup.fasta_path,
            length_dist_out=one_ld,
            jobs=1,
        )
    )
    run_qc_summary(
        QcSummaryArgs(
            input_bam=setup.input_bam,
            output=three,
            config=setup.config_path,
            fasta=setup.fasta_path,
            length_dist_out=three_ld,
            jobs=3,
        )
    )

    assert pl.read_parquet(one).equals(pl.read_parquet(three))
    assert pl.read_parquet(one_ld).equals(pl.read_parquet(three_ld))


_TABLES = (
    "error",
    "mismatch",
    "insertion",
    "deletion",
    "per_read",
    "per_base",
    "single_deletion",
    "ref_summary",
)


def test_error_stats_jobs_produce_identical_output(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one_dir, three_dir = tmp_path / "one", tmp_path / "three"
    one_dir.mkdir()
    three_dir.mkdir()

    run_error_stats(
        ErrorStatsArgs(
            input_bam=setup.input_bam,
            config=setup.config_path,
            fasta=setup.fasta_path,
            prefix=one_dir / "x",
            jobs=1,
        )
    )
    run_error_stats(
        ErrorStatsArgs(
            input_bam=setup.input_bam,
            config=setup.config_path,
            fasta=setup.fasta_path,
            prefix=three_dir / "x",
            jobs=3,
        )
    )

    for table in _TABLES:
        left = pl.read_parquet(one_dir / f"x.{table}.parquet")
        right = pl.read_parquet(three_dir / f"x.{table}.parquet")
        assert left.equals(right), table
    # The zero-read reference (seq3) keeps its zero-filled rows in the sharded run.
    rows = pl.read_parquet(three_dir / "x.error.parquet")
    assert rows.filter(pl.col("seq_name") == "seq3").height == 30


def test_annotate_jobs_produce_the_same_records_and_tags(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.bam", tmp_path / "three.bam"

    run_annotate(
        AnnotateArgs(
            input_bam=setup.input_bam,
            output_bam=one,
            config=setup.config_path,
            fasta=setup.fasta_path,
            add_ap="AP",
            add_tc="TC",
            jobs=1,
        )
    )
    run_annotate(
        AnnotateArgs(
            input_bam=setup.input_bam,
            output_bam=three,
            config=setup.config_path,
            fasta=setup.fasta_path,
            add_ap="AP",
            add_tc="TC",
            jobs=3,
        )
    )

    assert _qnames(one) == _qnames(three)
    assert "u1" in _qnames(three)
    assert get_bam_tags_as_string(one) == get_bam_tags_as_string(three)


def test_annotate_jobs_merge_tag_statistics(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.bam", tmp_path / "three.bam"

    def args(out: Path, jobs: int) -> AnnotateArgs:
        return AnnotateArgs(
            input_bam=setup.input_bam,
            output_bam=out,
            config=setup.config_path,
            fasta=setup.fasta_path,
            add_tc="TC",
            tc_stats=tmp_path / f"{jobs}.tc.parquet",
            jobs=jobs,
        )

    run_annotate(args(one, 1))
    run_annotate(args(three, 3))

    assert pl.read_parquet(tmp_path / "1.tc.parquet").equals(
        pl.read_parquet(tmp_path / "3.tc.parquet")
    )


def test_jobs_requires_an_index(tmp_path: Path) -> None:
    setup = _setup(tmp_path, index=False)
    assert setup.config_path is not None and setup.fasta_path is not None
    with pytest.raises(ValueError, match="index"):
        run_pileup(
            PileupArgs(
                input_bam=setup.input_bam,
                output=tmp_path / "x.parquet",
                fasta=setup.fasta_path,
                jobs=2,
            )
        )


def test_annotate_jobs_rejects_fastq_extraction(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    with pytest.raises(ValueError, match="jobs"):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=tmp_path / "x.bam",
                extract_left_softclip_fastq=tmp_path / "left.fq.gz",
                jobs=2,
            )
        )


def test_annotate_compression_level_writes_a_valid_bam(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    level_one, level_six = tmp_path / "one.bam", tmp_path / "six.bam"

    run_annotate(
        AnnotateArgs(
            input_bam=setup.input_bam,
            output_bam=level_one,
            config=setup.config_path,
            fasta=setup.fasta_path,
            add_tc="TC",
            compression_level=1,
        )
    )
    run_annotate(
        AnnotateArgs(
            input_bam=setup.input_bam,
            output_bam=level_six,
            config=setup.config_path,
            fasta=setup.fasta_path,
            add_tc="TC",
            compression_level=6,
        )
    )

    assert _qnames(level_one) == _qnames(level_six)
    assert get_bam_tags_as_string(level_one) == get_bam_tags_as_string(level_six)


def test_annotate_jobs_merge_with_cram_output(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.cram", tmp_path / "three.cram"

    for out, jobs in ((one, 1), (three, 3)):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=out,
                output_format="cram",
                fasta=setup.fasta_path,
                config=setup.config_path,
                add_tc="TC",
                jobs=jobs,
            )
        )

    one_q = pysam.AlignmentFile(str(one), "rc", reference_filename=str(setup.fasta_path))
    three_q = pysam.AlignmentFile(str(three), "rc", reference_filename=str(setup.fasta_path))
    with one_q, three_q:
        assert [r.query_name for r in one_q.fetch(until_eof=True)] == [
            r.query_name for r in three_q.fetch(until_eof=True)
        ]


def test_nb_stats_jobs_zero_fill_and_total_order(tmp_path: Path) -> None:
    """NB types are discovered per shard; the merge must zero-fill and keep ``total`` last."""
    setup = _setup(tmp_path)
    assert setup.config_path is not None and setup.fasta_path is not None
    one, three = tmp_path / "one.bam", tmp_path / "three.bam"

    for out, jobs in ((one, 1), (three, 3)):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=out,
                config=setup.config_path,
                fasta=setup.fasta_path,
                add_nb="NB",
                nb_stats=tmp_path / f"{jobs}.nb.parquet",
                jobs=jobs,
            )
        )

    left = pl.read_parquet(tmp_path / "1.nb.parquet")
    right = pl.read_parquet(tmp_path / "3.nb.parquet")
    assert left.equals(right)
    assert left["type"].n_unique() > 1  # the test exercises more than one NB type
    assert (left["count"] == 0).any()  # and the zero-filled cells


def test_tc_stats_partial_config_tolerates_empty_shards(tmp_path: Path) -> None:
    """A shard whose references declare no TC parameters must not block the merge."""
    setup = setup_env(
        tmp_path,
        {"seq1": {"tc_primer_start_len": 8, "tc_primer_end_len": 8}},
        HDR,
        _sam_records(),
        fasta=FASTA,
    )
    assert setup.config_path is not None
    pysam.index(str(setup.input_bam))
    one, three = tmp_path / "one.bam", tmp_path / "three.bam"

    for out, jobs in ((one, 1), (three, 3)):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=out,
                config=setup.config_path,
                add_tc="TC",
                tc_stats=tmp_path / f"{jobs}.tc.parquet",
                jobs=jobs,
            )
        )

    left = pl.read_parquet(tmp_path / "1.tc.parquet")
    right = pl.read_parquet(tmp_path / "3.tc.parquet")
    assert left.equals(right)


def test_error_stats_partial_config_tolerates_empty_shards(tmp_path: Path) -> None:
    """A shard with no error-configured reference writes empty tables; the merge still works."""
    setup = setup_env(
        tmp_path,
        {"seq1": {"error_primer_start_len": 5, "error_primer_end_len": 5}},
        HDR,
        _sam_records(),
        fasta=FASTA,
    )
    assert setup.config_path is not None and setup.fasta_path is not None
    pysam.index(str(setup.input_bam))
    one_dir, three_dir = tmp_path / "one", tmp_path / "three"
    one_dir.mkdir()
    three_dir.mkdir()

    for directory, jobs in ((one_dir, 1), (three_dir, 3)):
        run_error_stats(
            ErrorStatsArgs(
                input_bam=setup.input_bam,
                config=setup.config_path,
                fasta=setup.fasta_path,
                prefix=directory / "x",
                jobs=jobs,
            )
        )

    for table in _TABLES:
        left = pl.read_parquet(one_dir / f"x.{table}.parquet")
        right = pl.read_parquet(three_dir / f"x.{table}.parquet")
        assert left.equals(right), table


def test_annotate_jobs_validates_missing_config(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.fasta_path is not None
    with pytest.raises(ValueError, match="tc_primer"):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=tmp_path / "x.bam",
                add_tc="TC",
                jobs=3,
            )
        )


def test_jobs_below_one_raises(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert setup.fasta_path is not None
    with pytest.raises(ValueError, match="jobs"):
        run_pileup(
            PileupArgs(
                input_bam=setup.input_bam,
                output=tmp_path / "x.parquet",
                fasta=setup.fasta_path,
                jobs=0,
            )
        )


def test_non_lexicographic_header_keeps_row_order(tmp_path: Path) -> None:
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:seq1\tLN:28\n@SQ\tSN:seq2\tLN:26\n@SQ\tSN:seq10\tLN:30"
    refs = {"seq1": "ACGT" * 7, "seq2": "AC" * 13, "seq10": "ACGTACGTACGTACGTACGTACGTACGTAC"}
    sam = (
        _record("a1", "seq1", 1, *_read(refs["seq1"], 1, 28))
        + _record("a2", "seq2", 1, *_read(refs["seq2"], 1, 26))
        + _record("a3", "seq10", 1, *_read(refs["seq10"], 1, 30))
    )
    setup = setup_env(tmp_path, None, header, sam)
    pysam.index(str(setup.input_bam))
    one, three = tmp_path / "one.parquet", tmp_path / "three.parquet"

    for out, jobs in ((one, 1), (three, 3)):
        run_pileup(PileupArgs(input_bam=setup.input_bam, output=out, jobs=jobs))

    assert pl.read_parquet(one).equals(pl.read_parquet(three))


def test_compression_level_changes_the_file_size(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    sizes = {}
    for level in (0, 9):
        out = tmp_path / f"level{level}.bam"
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=out,
                add_tc="TC",
                config=setup.config_path,
                compression_level=level,
            )
        )
        sizes[level] = out.stat().st_size
    assert sizes[0] > sizes[9]

def test_nb_stats_total_row_is_last(tmp_path: Path) -> None:
    """A reference sorting after ``total`` must not displace the total rows at the end."""
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:seq1\tLN:28\n@SQ\tSN:u3\tLN:26"
    refs = {"seq1": "ACGT" * 7, "u3": "AC" * 13}
    sam = _record("b1", "seq1", 1, *_read(refs["seq1"], 1, 28)) + _record(
        "b2", "u3", 1, *_read(refs["u3"], 1, 26)
    )
    cfg = {"seq1": {"next_n": 5}, "u3": {"next_n": 5}}
    setup = setup_env(tmp_path, cfg, header, sam, fasta=refs)
    assert setup.config_path is not None and setup.fasta_path is not None
    pysam.index(str(setup.input_bam))

    for jobs in (1, 3):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=tmp_path / f"{jobs}.bam",
                config=setup.config_path,
                fasta=setup.fasta_path,
                add_nb="NB",
                nb_stats=tmp_path / f"{jobs}.nb.parquet",
                jobs=jobs,
            )
        )

    left = pl.read_parquet(tmp_path / "1.nb.parquet")
    right = pl.read_parquet(tmp_path / "3.nb.parquet")
    assert left.equals(right)
    assert right["seq_name"].to_list()[-1] == "total"


def test_ap_stats_partial_config_tolerates_empty_shards(tmp_path: Path) -> None:
    """A per-feature config on one reference: shards without AP refs write no part."""
    setup = setup_env(
        tmp_path,
        {
            "seq1": {
                "amp_primer_start_len": 8,
                "amp_primer_end_len": 8,
            }
        },
        HDR,
        _sam_records(),
        fasta=FASTA,
    )
    assert setup.config_path is not None and setup.fasta_path is not None
    pysam.index(str(setup.input_bam))

    for jobs in (1, 3):
        run_annotate(
            AnnotateArgs(
                input_bam=setup.input_bam,
                output_bam=tmp_path / f"{jobs}.bam",
                config=setup.config_path,
                fasta=setup.fasta_path,
                add_ap="AP",
                ap_stats=tmp_path / f"{jobs}.ap.parquet",
                jobs=jobs,
            )
        )

    assert pl.read_parquet(tmp_path / "1.ap.parquet").equals(
        pl.read_parquet(tmp_path / "3.ap.parquet")
    )

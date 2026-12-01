"""The pileup quality index on a real alignment of a reverse-strand read.

`tests/data/reverse_qual/` holds a 600 bp reference and a FASTQ of two 200 bp
reads: one from the forward strand and one from the reverse strand. The base at
index i of an original read has quality 5 + (i % 50). The alignment `aln.sam` was
made with minimap2 2.31-r1302:

    minimap2 -a --cs -t 1 ref.fa reads.fq > aln.sam

The reverse read carries its substitutions at cs offsets 79 and 169. In the SAM
record SEQ and QUAL are in reference order, as the cs tag is, so the base at cs
offset 79 has quality 25 and the base at cs offset 169 has quality 35. The
forward read carries substitutions at cs offsets 20 (quality 25) and 150
(quality 5). sam-tagger 0.10.0 reversed QUAL for `0x10` records and counted the
wrong one of the two reverse bases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pysam
import pytest
from pileup_oracle import run_reference_pileup
from polars.testing import assert_frame_equal

from sam_tagger.cli import PileupArgs
from sam_tagger.lib import run_pileup
from sam_tagger.stats.pileup_dense import aligned_qualities

FIXTURE = Path(__file__).parent / "data" / "reverse_qual"


def _bam(tmp_path: Path) -> tuple[Path, Path]:
    fasta = tmp_path / "ref.fa"
    fasta.write_bytes((FIXTURE / "ref.fa").read_bytes())
    pysam.faidx(str(fasta))
    bam = tmp_path / "aln.bam"
    with (
        pysam.AlignmentFile(str(FIXTURE / "aln.sam"), "r") as reader,
        pysam.AlignmentFile(str(bam), "wb", header=reader.header) as writer,
    ):
        for record in reader:
            writer.write(record)
    return bam, fasta


def _alt_positions(df: pl.DataFrame) -> list[int]:
    return df.filter(pl.col("alt") != pl.col("ref")).sort("pos")["pos"].to_list()


def test_the_fixture_stores_the_reverse_read_in_reference_order(tmp_path: Path) -> None:
    bam, _ = _bam(tmp_path)
    with pysam.AlignmentFile(str(bam), "rb") as reader:
        forward, reverse = list(reader.fetch(until_eof=True))
    assert (forward.flag, reverse.flag) == (0, 16)
    assert reverse.get_tag("cs") == ":79*gc:89*gc:30"
    seq, qualities = reverse.query_sequence, reverse.query_qualities
    assert seq is not None and qualities is not None
    qual = list(qualities)
    assert (seq[79], qual[79]) == ("C", 25)
    assert (seq[169], qual[169]) == ("C", 35)


@pytest.mark.parametrize(
    "min_base_qual, expected",
    [
        (0, [121, 251, 430, 520]),
        (10, [121, 430, 520]),
        (26, [520]),
        (30, [520]),
        (36, []),
    ],
)
def test_pileup_reads_the_quality_of_the_base_itself(
    tmp_path: Path, min_base_qual: int, expected: list[int]
) -> None:
    bam, fasta = _bam(tmp_path)
    dense = tmp_path / "dense.parquet"
    run_pileup(PileupArgs(input_bam=bam, output=dense, min_base_qual=min_base_qual, fasta=fasta))
    reference = tmp_path / "reference.parquet"
    run_reference_pileup(bam, reference, fasta=fasta, bed=None, min_base_qual=min_base_qual)
    dense_df, reference_df = pl.read_parquet(dense), pl.read_parquet(reference)
    assert _alt_positions(dense_df) == expected
    assert _alt_positions(reference_df) == expected
    assert_frame_equal(dense_df, reference_df, check_exact=True)
    strands = dense_df.filter(pl.col("alt") != pl.col("ref")).select("pos", "adf", "adr")
    for pos, adf, adr in strands.iter_rows():
        assert (adf, adr) == ((1, 0) if pos in (121, 251) else (0, 1))


def test_aligned_qualities_skips_the_leading_soft_clip() -> None:
    # SEQ and QUAL hold the soft-clipped bases, never the hard-clipped ones.
    assert aligned_qualities(
        np.arange(212, dtype=np.uint8), [(4, 9), (0, 200), (4, 3)]
    ).tolist() == (list(range(9, 212)))
    assert aligned_qualities(
        np.arange(207, dtype=np.uint8), [(5, 5), (4, 9), (0, 198)]
    ).tolist() == (list(range(9, 207)))
    assert aligned_qualities(np.arange(212, dtype=np.uint8), [(0, 200), (4, 12)]).tolist() == list(
        range(212)
    )

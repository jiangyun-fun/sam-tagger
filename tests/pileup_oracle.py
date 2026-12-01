"""Frozen reference for the pileup: the per-base Python collector.

This is `PileupStatsCollector` as of commit 35f14ac (0.9.0 plus the quality
index and BED fixes), with a new class name. Do not edit it to a new behavior,
apart from the dated corrections listed here:
`tests/test_pileup_differential.py` holds the dense implementation against it.
2026-12-01: it no longer reverses QUAL for `0x10` records, because SEQ, QUAL
and the cs tag are in reference order for both strands.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pysam
from loguru import logger

from sam_tagger.bed import Interval, parse_bed, position_in_intervals, read_overlaps_intervals
from sam_tagger.parquet_writer import write_df_to_parquet
from sam_tagger.processing import BAM_CHARD_CLIP, BAM_CSOFT_CLIP, CS_REGEX


@dataclass
class _PositionPileup:
    """Holds pileup statistics for a single position."""

    ref_base: str | None = None
    dp: int = 0
    # allele -> (forward_count, reverse_count, total_count)
    allele_counts: dict[str, list[int]] = field(default_factory=dict)

    def record_allele(self, allele: str, is_forward: bool) -> None:
        counts = self.allele_counts.get(allele)
        if counts is None:
            counts = [0, 0, 0]
            self.allele_counts[allele] = counts
        if is_forward:
            counts[0] += 1
        else:
            counts[1] += 1
        counts[2] += 1
        self.dp += 1


@dataclass
class _PileupStatsOutput:
    """Helper for writing pileup stats to Parquet."""

    data: list[tuple[str, int, str, str, int, int, int, int, float]] = field(default_factory=list)
    # (seq_name, pos, ref, alt, dp, adf, adr, ad, af)

    def add(
        self,
        seq_name: str,
        pos: int,
        ref_base: str,
        alt: str,
        dp: int,
        adf: int,
        adr: int,
        ad: int,
        af: float,
    ) -> None:
        self.data.append((seq_name, pos, ref_base, alt, dp, adf, adr, ad, af))

    def to_dataframe(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "seq_name": [d[0] for d in self.data],
                "pos": [d[1] for d in self.data],
                "ref": [d[2] for d in self.data],
                "alt": [d[3] for d in self.data],
                "dp": [d[4] for d in self.data],
                "adf": [d[5] for d in self.data],
                "adr": [d[6] for d in self.data],
                "ad": [d[7] for d in self.data],
                "af": [d[8] for d in self.data],
            },
            schema={
                "seq_name": pl.Utf8,
                "pos": pl.UInt32,
                "ref": pl.Utf8,
                "alt": pl.Utf8,
                "dp": pl.UInt64,
                "adf": pl.UInt64,
                "adr": pl.UInt64,
                "ad": pl.UInt64,
                "af": pl.Float64,
            },
        )

    def write_parquet(self, path: Path) -> None:
        write_df_to_parquet(self.to_dataframe(), path)


class PileupOracle:
    """Collects pileup statistics across all references from CS tags.

    Uses retro-fix algorithm:
    - 1-based ref cursor starting at read's start position
    - Matches: record ref, advance cursor
    - SNPs: record alt, advance cursor
    - Insertions: go back to anchor (ref_idx-1), remove ref, add ins alt, no advance
    - Deletions: go back to anchor (ref_idx-1), remove ref, add del alt, advance cursor
    """

    def __init__(
        self,
        min_base_qual: int,
        ref_names: list[str],
        ref_lengths: dict[str, int],
        faidx_reader: pysam.FastaFile | None = None,
        intervals: dict[str, list[Interval]] | None = None,
    ) -> None:
        self._stats_by_ref_pos: dict[str, dict[int, _PositionPileup]] = {}
        self._min_base_qual = min_base_qual
        self._all_refs = ref_names
        self._ref_lengths = ref_lengths
        self._faidx_reader = faidx_reader
        self._intervals = intervals

    def _read_overlaps_intervals(self, ref_name: str, read_start: int, read_end: int) -> bool:
        if self._intervals is None:
            return True
        chr_intervals = self._intervals.get(ref_name)
        if chr_intervals is None:
            return False
        return read_overlaps_intervals(read_start, read_end, chr_intervals)

    def _fetch_ref_base(self, ref_name: str, pos_0based: int) -> str:
        if self._faidx_reader is None:
            return "."
        try:
            seq = self._faidx_reader.fetch(ref_name, pos_0based, pos_0based + 1).upper()
            return seq if seq else "."
        except Exception as e:
            logger.warning("Failed to fetch reference base at {}:{} — {}", ref_name, pos_0based, e)
            return "."

    def tally_from_record(
        self,
        cs_tag: str,
        cigartuples: list[tuple[int, int]],
        record_pos: int,
        qual_scores: tuple[int, ...] | list[int] | Sequence[int],
        ref_name: str,
        is_reverse: bool,
        cs_regex: re.Pattern,
        qname: str,
        read_seq: bytes,
    ) -> None:
        # Check interval overlap
        ref_consuming_len = sum(length for op, length in cigartuples if op in (0, 2, 3, 7, 8))
        read_end = record_pos + ref_consuming_len
        if not self._read_overlaps_intervals(ref_name, record_pos, read_end):
            return

        is_forward = not is_reverse
        # cs starts at the first aligned base; QUAL keeps soft clips. SEQ, QUAL and cs
        # are in reference order for both strands (the 0x10 rule was corrected on 2026-12-01).
        qual = list(qual_scores)
        lead_clip = 0
        for op, length in cigartuples:
            if op == BAM_CSOFT_CLIP:
                lead_clip += length
            elif op != BAM_CHARD_CLIP:
                break
        qual = qual[lead_clip:]

        def passes_quality_filter(rp: int) -> bool:
            return rp < len(qual) and qual[rp] >= self._min_base_qual

        # Capture intervals for this chromosome
        chr_intervals = self._intervals.get(ref_name) if self._intervals else None

        # Fetch this read's reference span ONCE and index it in-memory, instead of
        # calling faidx.fetch() per base (the prior bottleneck — ~64% of pileup
        # time). Anchors at the very first op (cs not starting with ':') can fall
        # at record_pos-1 and miss the cache; refs shorter than the alignment also
        # miss at the tail. Both fall back to the original per-base fetch, so
        # output is identical.
        ref_span: str | None = None
        if self._faidx_reader is not None and read_end > record_pos:
            try:
                ref_span = self._faidx_reader.fetch(ref_name, record_pos, read_end).upper()
            except Exception as e:
                logger.warning(
                    "Failed to fetch ref span {}:{}-{} — {}",
                    ref_name,
                    record_pos,
                    read_end,
                    e,
                )
                ref_span = None

        def _base_at(pos_0based: int) -> str:
            if ref_span is not None:
                idx = pos_0based - record_pos
                if 0 <= idx < len(ref_span):
                    return ref_span[idx]
            return self._fetch_ref_base(ref_name, pos_0based)

        ref_stats = self._stats_by_ref_pos.setdefault(ref_name, {})

        # 1-BASED cursor
        ref_idx: int = record_pos + 1
        read_pos: int = 0

        clean = cs_tag.removeprefix("cs:Z:")
        ops = list(cs_regex.finditer(clean))

        for caps in ops:
            op_type = caps.group(1)
            val = caps.group(2)

            if op_type == ":":
                length = int(val)
                for i in range(length):
                    abs_ref_pos = ref_idx + i - 1  # convert 1-based to 0-based
                    if chr_intervals is not None and not position_in_intervals(
                        abs_ref_pos, chr_intervals
                    ):
                        continue
                    if passes_quality_filter(read_pos + i):
                        ref_base = _base_at(abs_ref_pos)
                        pos_stats = ref_stats.get(abs_ref_pos)
                        if pos_stats is None:
                            pos_stats = _PositionPileup()
                            ref_stats[abs_ref_pos] = pos_stats
                        if pos_stats.ref_base is None:
                            pos_stats.ref_base = ref_base
                        pos_stats.record_allele(ref_base, is_forward)
                ref_idx += length
                read_pos += length

            elif op_type == "*":
                if len(val) >= 2:
                    alt_base_char = val[1].upper()
                    abs_ref_pos = ref_idx - 1
                    in_scope = chr_intervals is None or position_in_intervals(
                        abs_ref_pos, chr_intervals
                    )
                    if in_scope and passes_quality_filter(read_pos):
                        pos_stats = ref_stats.get(abs_ref_pos)
                        if pos_stats is None:
                            pos_stats = _PositionPileup()
                            ref_stats[abs_ref_pos] = pos_stats
                        ref_base_char = val[0].upper()
                        pos_stats.ref_base = ref_base_char
                        pos_stats.record_allele(alt_base_char, is_forward)
                ref_idx += 1
                read_pos += 1

            elif op_type == "+":
                inserted_seq = val.upper()
                anchor_pos_1based = ref_idx - 1
                abs_ref_pos = anchor_pos_1based - 1

                in_scope = chr_intervals is None or position_in_intervals(
                    abs_ref_pos, chr_intervals
                )
                if in_scope and passes_quality_filter(read_pos):
                    pos_stats = ref_stats.get(abs_ref_pos)
                    if pos_stats is None:
                        pos_stats = _PositionPileup()
                        ref_stats[abs_ref_pos] = pos_stats

                    # Remove REF count
                    ref_key = _base_at(abs_ref_pos)
                    counts = pos_stats.allele_counts.get(ref_key)
                    if counts is not None:
                        if is_forward and counts[0] > 0:
                            counts[0] -= 1
                        elif not is_forward and counts[1] > 0:
                            counts[1] -= 1
                        if counts[2] > 0:
                            counts[2] -= 1
                        if pos_stats.dp > 0:
                            pos_stats.dp -= 1

                    # Add Insertion Alt
                    ins_key = f"+{inserted_seq}"
                    pos_stats.record_allele(ins_key, is_forward)

                read_pos += len(inserted_seq)
                # Do NOT advance ref_idx

            elif op_type == "-":
                deleted_seq = val.upper()
                del_len = len(deleted_seq)
                anchor_pos_1based = ref_idx - 1
                abs_ref_pos = anchor_pos_1based - 1

                in_scope = chr_intervals is None or position_in_intervals(
                    abs_ref_pos, chr_intervals
                )
                if in_scope and passes_quality_filter(read_pos):
                    pos_stats = ref_stats.get(abs_ref_pos)
                    if pos_stats is None:
                        pos_stats = _PositionPileup()
                        ref_stats[abs_ref_pos] = pos_stats

                    # Remove REF count
                    ref_key = _base_at(abs_ref_pos)
                    counts = pos_stats.allele_counts.get(ref_key)
                    if counts is not None:
                        if is_forward and counts[0] > 0:
                            counts[0] -= 1
                        elif not is_forward and counts[1] > 0:
                            counts[1] -= 1
                        if counts[2] > 0:
                            counts[2] -= 1
                        if pos_stats.dp > 0:
                            pos_stats.dp -= 1

                    # Add Deletion Alt
                    del_key = f"-{deleted_seq}"
                    pos_stats.record_allele(del_key, is_forward)

                # Advance ref_idx over the gap
                ref_idx += del_len
                # Do NOT advance read_pos

    def write_results(self, path: Path) -> None:
        logger.info("Writing pileup statistics to {}", path)
        pileup_stats = _PileupStatsOutput()

        sorted_refs = sorted(self._all_refs)

        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref_pos.get(seq_name)
            if ref_stats is None:
                continue

            sorted_positions = sorted(ref_stats.keys())
            for pos in sorted_positions:
                pos_stats = ref_stats[pos]
                sorted_alleles = sorted(pos_stats.allele_counts.keys())

                for allele in sorted_alleles:
                    counts = pos_stats.allele_counts[allele]
                    adf, adr, ad = counts[0], counts[1], counts[2]
                    dp = pos_stats.dp
                    af = ad / dp if dp > 0 else 0.0
                    ref_base = pos_stats.ref_base or "N"

                    pileup_stats.add(
                        seq_name,
                        pos + 1,  # Convert to 1-based
                        ref_base,
                        allele,
                        dp,
                        adf,
                        adr,
                        ad,
                        af,
                    )

        pileup_stats.write_parquet(path)
        logger.info("Pileup statistics successfully written.")


def run_reference_pileup(
    bam_path: Path,
    output: Path,
    *,
    fasta: Path | None = None,
    bed: Path | None = None,
    min_base_qual: int = 20,
) -> None:
    """The `run_pileup` record loop of commit 35f14ac, on the frozen collector."""
    intervals = parse_bed(bed) if bed is not None else None
    faidx_reader = pysam.FastaFile(str(fasta)) if fasta is not None else None
    bam_reader = pysam.AlignmentFile(str(bam_path), "rb")
    try:
        header_refs = [
            (name, bam_reader.get_reference_length(name))
            for name in (bam_reader.get_reference_name(i) for i in range(bam_reader.nreferences))
        ]
        collector = PileupOracle(
            min_base_qual=min_base_qual,
            ref_names=[name for name, _ in header_refs],
            ref_lengths=dict(header_refs),
            faidx_reader=faidx_reader,
            intervals=intervals,
        )
        for record in bam_reader.fetch(until_eof=True):
            if record.is_unmapped or record.is_secondary:
                continue
            cigar = record.cigartuples
            if cigar is None or not record.has_tag("cs"):
                continue
            collector.tally_from_record(
                str(record.get_tag("cs")),
                cigar,
                record.reference_start,
                record.query_qualities or (),
                bam_reader.get_reference_name(record.reference_id),
                record.is_reverse,
                CS_REGEX,
                record.query_name or "",
                (record.query_sequence or "").encode(),
            )
        collector.write_results(output)
    finally:
        bam_reader.close()
        if faidx_reader is not None:
            faidx_reader.close()

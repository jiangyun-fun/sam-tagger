"""Error statistics collection (8-file cs-tag error analysis).

Tally/write logic is unchanged from the tested port; only construction was
decoupled — ``ErrorStatsOutputPaths.from_args`` takes an ``ErrorStatsArgs``
(prefix or 8 explicit paths) instead of the old mega-``Cli``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from sam_tagger.cli import ErrorStatsArgs
from sam_tagger.config import ErrorParams
from sam_tagger.parquet_writer import (
    IndelCompositionStats,
    MismatchLongStats,
    PerRefCountsStats,
    PositionalErrorStats,
    RefSummaryStats,
    SingleDeletionStats,
)
from sam_tagger.processing import homopolymer_run_span


@dataclass(slots=True)
class _PositionalErrorCounts:
    insertions: int = 0
    smoothed_insertion: float | None = None
    deletions: int = 0
    smoothed_deletion: float | None = None
    mismatches: int = 0
    single_deletions: int = 0
    to_a: int = 0
    to_c: int = 0
    to_g: int = 0
    to_t: int = 0
    to_n: int = 0


@dataclass(slots=True)
class _PerReadCounts:
    total_reads: int = 0
    reads_with_insertion: int = 0
    reads_with_deletion: int = 0
    reads_with_mismatch: int = 0


@dataclass(slots=True)
class _PerBaseCounts:
    total_aligned_bases: int = 0
    insertions: int = 0
    deletions: int = 0
    mismatches: int = 0


@dataclass(slots=True)
class _PerRefErrorStats:
    positional_errors: dict[int, _PositionalErrorCounts] = field(default_factory=dict)
    # Difference array for per-position depth (samtools depth -J semantics):
    # `:`/`*`/`-` cover their span; `+` covers nothing. Not region-gated.
    depth_diff: dict[int, int] = field(default_factory=dict)
    # 5x5 ACGTN x ACGTN per strand (FLAG 0x10); the N-row (index 4) is
    # tallied but excluded from output
    mismatch_matrix_fwd: list[list[int]] = field(
        default_factory=lambda: [[0] * 5 for _ in range(5)]
    )
    mismatch_matrix_rev: list[list[int]] = field(
        default_factory=lambda: [[0] * 5 for _ in range(5)]
    )
    # Inner-region match observations per reference base (A,C,G,T) per
    # strand — the mismatch-table diagonal. Populated only with a
    # reference accessor.
    match_fwd: list[int] = field(default_factory=lambda: [0] * 4)
    match_rev: list[int] = field(default_factory=lambda: [0] * 4)
    insertion_summary: list[int] = field(default_factory=lambda: [0] * 5)
    deletion_summary: list[int] = field(default_factory=lambda: [0] * 5)
    per_read_summary: _PerReadCounts = field(default_factory=_PerReadCounts)
    per_base_summary: _PerBaseCounts = field(default_factory=_PerBaseCounts)


@dataclass
class ErrorStatsOutputPaths:
    error: Path
    mismatch: Path
    insertion: Path
    deletion: Path
    per_read: Path
    per_base: Path
    single_deletion: Path
    ref_summary: Path

    @classmethod
    def from_args(cls, args: ErrorStatsArgs) -> ErrorStatsOutputPaths:
        """Resolve the 8 output paths from either --prefix or 8 explicit paths."""
        if args.prefix is not None:
            prefix = args.prefix

            def _p(ext: str) -> Path:
                # Literal prefix semantics: append .{ext} verbatim. Dotted
                # stems (Sample.Ref) keep every segment; the old Path.stem
                # branch silently dropped the last dotted segment
                # (Sample.Ref -> Sample.error.parquet; found 2026-10-22).
                return Path(f"{prefix}.{ext}")

            return cls(
                error=_p("error.parquet"),
                mismatch=_p("mismatch.parquet"),
                insertion=_p("insertion.parquet"),
                deletion=_p("deletion.parquet"),
                per_read=_p("per_read.parquet"),
                per_base=_p("per_base.parquet"),
                single_deletion=_p("single_deletion.parquet"),
                ref_summary=_p("ref_summary.parquet"),
            )
        if all(
            [
                args.error_out,
                args.mismatch_out,
                args.insertion_out,
                args.deletion_out,
                args.per_read_out,
                args.per_base_out,
                args.single_deletion_out,
                args.ref_summary_out,
            ]
        ):
            return cls(
                error=args.error_out,  # type: ignore[arg-type]
                mismatch=args.mismatch_out,  # type: ignore[arg-type]
                insertion=args.insertion_out,  # type: ignore[arg-type]
                deletion=args.deletion_out,  # type: ignore[arg-type]
                per_read=args.per_read_out,  # type: ignore[arg-type]
                per_base=args.per_base_out,  # type: ignore[arg-type]
                single_deletion=args.single_deletion_out,  # type: ignore[arg-type]
                ref_summary=args.ref_summary_out,  # type: ignore[arg-type]
            )
        raise ValueError(
            "error-stats requires either --prefix or all eight output paths "
            "(--error-out, --mismatch-out, --insertion-out, --deletion-out, "
            "--per-read-out, --per-base-out, --single-deletion-out, "
            "--ref-summary-out)."
        )


def _base_to_idx(base: int) -> int | None:
    b = base | 0x20  # to lowercase
    if b == ord(b"a"):
        return 0
    if b == ord(b"c"):
        return 1
    if b == ord(b"g"):
        return 2
    if b == ord(b"t"):
        return 3
    if b == ord(b"n"):
        return 4
    return None


class ErrorStatsCollector:
    """Collects error statistics across all references from CS tags.

    ``get_ref_seq`` (optional) maps a reference name to its sequence. When set,
    deletions also accumulate ``smoothed_deletion``: each deleted base spreads
    1/run_len over the maximal same-base reference run containing it, clipped
    to the error inner region. Insertions get the same treatment in
    ``smoothed_insertion`` over the run beside the insertion gap. Without it,
    both smoothed columns stay null — the cs tag's ``:`` ops carry lengths
    only, so runs are unknowable without the reference.
    """

    def __init__(
        self,
        error_params_map: dict[str, ErrorParams],
        paths: ErrorStatsOutputPaths | None = None,
        get_ref_seq: Callable[[str], str | None] | None = None,
    ) -> None:
        self._stats_by_ref: dict[str, _PerRefErrorStats] = {}
        self._error_params_map = error_params_map
        self._paths = paths
        self._get_ref_seq = get_ref_seq
        self._ref_seq_cache: dict[str, str | None] = {}
        # Per-reference prefix counts (see _ref_prefix_counts); built lazily.
        self._ref_prefix: dict[str, list[list[int]]] = {}
        self._warned_ref_mismatch = False

    def per_base_counts(self, ref_name: str) -> tuple[int, int, int, int] | None:
        """Return ``(aligned_bases, mismatches, insertions, deletions)`` for a ref.

        ``None`` means no cs-carrying read mapped to this reference. Lets a caller
        (e.g. ``qc-summary``) reuse the error tally without writing the 7-file output.
        """
        ref_stats = self._stats_by_ref.get(ref_name)
        if ref_stats is None:
            return None
        s = ref_stats.per_base_summary
        return (s.total_aligned_bases, s.mismatches, s.insertions, s.deletions)

    @staticmethod
    def _get_or_create_pos(
        positional_errors: dict[int, _PositionalErrorCounts], key: int
    ) -> _PositionalErrorCounts:
        entry = positional_errors.get(key)
        if entry is None:
            entry = _PositionalErrorCounts()
            positional_errors[key] = entry
        return entry

    def _smooth_deletion(
        self,
        ref_stats: _PerRefErrorStats,
        ref_name: str,
        pos0: int,
        base: int,
        params: ErrorParams,
    ) -> None:
        """Spread 1/run_len over the homopolymer run containing a deleted base.

        No reference access (``_get_ref_seq`` unset) -> no-op, the column stays
        null. Mass landing outside the inner region is dropped, mirroring how
        plain per-position deletions clip.
        """
        if self._get_ref_seq is None:
            return
        if ref_name not in self._ref_seq_cache:
            self._ref_seq_cache[ref_name] = self._get_ref_seq(ref_name)
        ref_seq = self._ref_seq_cache[ref_name]
        if not ref_seq or not (0 <= pos0 < len(ref_seq)):
            return
        # cs tags carry lowercase bases; the fasta sequence is uppercased on fetch.
        base_ch = chr(base).lower()
        start0, end0 = homopolymer_run_span(ref_seq, pos0)
        run_len = end0 - start0
        if run_len <= 1 or ref_seq[pos0].lower() != base_ch:
            if ref_seq[pos0].lower() != base_ch and not self._warned_ref_mismatch:
                self._warned_ref_mismatch = True
                logger.warning(
                    "FASTA base at {}:{} disagrees with the cs-deleted base — "
                    "is --fasta the same reference the BAM was aligned to? "
                    "Further mismatches will pass silently.",
                    ref_name,
                    pos0 + 1,
                )
            entry = ref_stats.positional_errors.get(pos0 + 1)
            if entry is None:
                entry = self._get_or_create_pos(ref_stats.positional_errors, pos0 + 1)
            entry.smoothed_deletion = (entry.smoothed_deletion or 0.0) + 1.0
            return
        share = 1.0 / run_len
        for q in range(start0, end0):
            if params.inner_region_start <= q < params.inner_region_end:
                entry = self._get_or_create_pos(ref_stats.positional_errors, q + 1)
                entry.smoothed_deletion = (entry.smoothed_deletion or 0.0) + share

    def _smooth_insertion(
        self,
        ref_stats: _PerRefErrorStats,
        ref_name: str,
        op_pos: int,
        base: int,
        params: ErrorParams,
    ) -> None:
        """Spread 1/run_len over the homopolymer run beside an inserted base.

        The insertion sits in the gap before 0-based ``op_pos``. When the
        inserted base equals the reference base before the gap, that base's
        run is taken; else the base after the gap. Every gap of that run yields
        the same read, so the run's L+1 candidate gaps fold into its L positions
        and the mass stays inside the run. A run of length 1, or a base that
        matches neither neighbour, keeps 1.0 at the raw position. No reference
        access (``_get_ref_seq`` unset) -> no-op, the column stays null. Mass
        landing outside the inner region is dropped, as for deletions.
        """
        if self._get_ref_seq is None:
            return
        if ref_name not in self._ref_seq_cache:
            self._ref_seq_cache[ref_name] = self._get_ref_seq(ref_name)
        ref_seq = self._ref_seq_cache[ref_name]
        if not ref_seq:
            return
        base_ch = chr(base).lower()
        if op_pos - 1 >= 0 and ref_seq[op_pos - 1].lower() == base_ch:
            start0, end0 = homopolymer_run_span(ref_seq, op_pos - 1)
        elif op_pos < len(ref_seq) and ref_seq[op_pos].lower() == base_ch:
            start0, end0 = homopolymer_run_span(ref_seq, op_pos)
        else:
            start0, end0 = 0, 0
        run_len = end0 - start0
        if run_len <= 1:
            entry = self._get_or_create_pos(ref_stats.positional_errors, op_pos + 1)
            entry.smoothed_insertion = (entry.smoothed_insertion or 0.0) + 1.0
            return
        share = 1.0 / run_len
        for q in range(start0, end0):
            if params.inner_region_start <= q < params.inner_region_end:
                entry = self._get_or_create_pos(ref_stats.positional_errors, q + 1)
                entry.smoothed_insertion = (entry.smoothed_insertion or 0.0) + share

    @staticmethod
    def _bump_depth(ref_stats: _PerRefErrorStats, start: int, n: int) -> None:
        """Mark [start, start+n) as covered by one more read (difference array)."""
        if n <= 0:
            return
        d = ref_stats.depth_diff
        d[start] = d.get(start, 0) + 1
        d[start + n] = d.get(start + n, 0) - 1

    @staticmethod
    def _depth_array(ref_stats: _PerRefErrorStats, seq_len: int) -> list[int]:
        """Prefix-sum the difference array into per-position depth (0-based index)."""
        depth = [0] * seq_len
        keys = sorted(ref_stats.depth_diff)
        cur = 0
        for k_idx, k in enumerate(keys):
            nxt = keys[k_idx + 1] if k_idx + 1 < len(keys) else seq_len
            cur += ref_stats.depth_diff[k]
            for i in range(max(k, 0), min(nxt, seq_len)):
                depth[i] = cur
        return depth

    def _ref_prefix_counts(self, ref_name: str) -> list[list[int]] | None:
        """Per-base prefix counts over the (uppercased) reference sequence.

        ``pre[idx][n]`` = occurrences of base idx (a=0, c=1, g=2, t=3) in
        ``ref_seq[:n]``; O(4*seq_len) once per reference, then O(1) per
        ``:`` op. ``None`` when no reference accessor was given — match
        counting (the mismatch-table diagonal) is off in that mode.
        """
        if self._get_ref_seq is None:
            return None
        pre = self._ref_prefix.get(ref_name)
        if pre is None:
            if ref_name not in self._ref_seq_cache:
                self._ref_seq_cache[ref_name] = self._get_ref_seq(ref_name)
            seq = self._ref_seq_cache[ref_name] or ""
            pre = [[0] * (len(seq) + 1) for _ in range(4)]
            counts = [0, 0, 0, 0]
            base_to_i = {"A": 0, "C": 1, "G": 2, "T": 3}
            for n, ch in enumerate(seq):
                i = base_to_i.get(ch)
                if i is not None:
                    counts[i] += 1
                for b in range(4):
                    pre[b][n + 1] = counts[b]
            self._ref_prefix[ref_name] = pre
        return pre

    @staticmethod
    def _count_matches(
        match_row: list[int],
        pre: list[list[int]],
        start: int,
        end: int,
        params: ErrorParams,
    ) -> None:
        """Add inner-region match observations per base for a ``:`` run.

        ``pre`` comes from ``_ref_prefix_counts``; clamped to the fetched
        sequence length (a run longer than the fasta is a bad input, count
        what exists). Not region-gated runs clip to the inner region, the
        same gate mismatches use.
        """
        clip_start = max(start, params.inner_region_start)
        clip_end = min(end, params.inner_region_end, len(pre[0]) - 1)
        if clip_start >= clip_end:
            return
        for idx in range(4):
            delta = pre[idx][clip_end] - pre[idx][clip_start]
            if delta:
                match_row[idx] += delta

    def _get_or_create_ref_stats(self, ref_name: str) -> _PerRefErrorStats:
        ref_stats = self._stats_by_ref.get(ref_name)
        if ref_stats is None:
            ref_stats = _PerRefErrorStats()
            self._stats_by_ref[ref_name] = ref_stats
        return ref_stats

    def tally_from_parsed(
        self,
        parsed_ops: list[tuple[str, str]],
        record_pos: int,
        ref_name: str,
        qname: str,
        is_reverse: bool,
    ) -> None:
        """Tally errors from pre-parsed CS operations (avoids re-regexing).

        ``is_reverse`` is the record's FLAG 0x10 — it splits the
        mismatch-table counts into forward (``adf``) and reverse (``adr``).
        """
        params = self._error_params_map.get(ref_name)
        if params is None:
            return

        ref_stats = self._get_or_create_ref_stats(ref_name)
        matrix = ref_stats.mismatch_matrix_rev if is_reverse else ref_stats.mismatch_matrix_fwd
        match_row = ref_stats.match_rev if is_reverse else ref_stats.match_fwd

        current_pos = record_pos
        start_ref_pos = current_pos

        read_has_insertion = False
        read_has_deletion = False
        read_has_mismatch = False

        for op_type, val in parsed_ops:
            op_pos = current_pos

            is_in_error_region = (
                op_pos >= params.inner_region_start and op_pos < params.inner_region_end
            )

            if op_type == ":":
                self._bump_depth(ref_stats, op_pos, int(val))
                pre = self._ref_prefix_counts(ref_name)
                if pre is not None:
                    self._count_matches(
                        match_row, pre, op_pos, op_pos + int(val), params
                    )
                current_pos += int(val)

            elif op_type == "*":
                self._bump_depth(ref_stats, op_pos, 1)
                if is_in_error_region and len(val) >= 2:
                    ref_idx = _base_to_idx(ord(val[0]))
                    read_idx = _base_to_idx(ord(val[1]))
                    if ref_idx is not None and read_idx is not None:
                        matrix[ref_idx][read_idx] += 1
                        entry = self._get_or_create_pos(ref_stats.positional_errors, op_pos + 1)
                        entry.mismatches += 1
                        # Destination-base split of the mismatch above, a read-base
                        # N included: to_a+to_c+to_g+to_t+to_n == mismatches.
                        if read_idx == 0:
                            entry.to_a += 1
                        elif read_idx == 1:
                            entry.to_c += 1
                        elif read_idx == 2:
                            entry.to_g += 1
                        elif read_idx == 3:
                            entry.to_t += 1
                        elif read_idx == 4:
                            entry.to_n += 1
                        ref_stats.per_base_summary.mismatches += 1
                        read_has_mismatch = True
                current_pos += 1

            elif op_type == "+":
                if is_in_error_region:
                    bases = val.encode()
                    entry = self._get_or_create_pos(ref_stats.positional_errors, op_pos + 1)
                    entry.insertions += 1
                    ref_stats.per_base_summary.insertions += len(bases)
                    read_has_insertion = True
                    for base in bases:
                        idx = _base_to_idx(base)
                        if idx is not None:
                            ref_stats.insertion_summary[idx] += 1
                        self._smooth_insertion(ref_stats, ref_name, op_pos, base, params)

            elif op_type == "-":
                bases = val.encode()
                length = len(bases)
                self._bump_depth(ref_stats, op_pos, length)  # -J: deletions count as covered
                is_single_del = length == 1
                del_end_pos = op_pos + length
                overlap_start = max(op_pos, params.inner_region_start)
                overlap_end = min(del_end_pos, params.inner_region_end)
                has_overlap = overlap_start < overlap_end

                if has_overlap:
                    read_has_deletion = True
                    ref_stats.per_base_summary.deletions += length
                    for i, base in enumerate(bases):
                        pos_of_del = op_pos + i
                        if params.inner_region_start <= pos_of_del < params.inner_region_end:
                            entry = self._get_or_create_pos(
                                ref_stats.positional_errors, pos_of_del + 1
                            )
                            entry.deletions += 1
                            if is_single_del:
                                entry.single_deletions += 1
                            idx = _base_to_idx(base)
                            if idx is not None:
                                ref_stats.deletion_summary[idx] += 1
                            self._smooth_deletion(ref_stats, ref_name, pos_of_del, base, params)
                current_pos += length

        aligned_len = current_pos - start_ref_pos
        ref_stats.per_base_summary.total_aligned_bases += aligned_len

        ref_stats.per_read_summary.total_reads += 1
        if read_has_insertion:
            ref_stats.per_read_summary.reads_with_insertion += 1
        if read_has_deletion:
            ref_stats.per_read_summary.reads_with_deletion += 1
        if read_has_mismatch:
            ref_stats.per_read_summary.reads_with_mismatch += 1

    def write_results(self) -> None:
        if self._paths is None:
            raise ValueError(
                "ErrorStatsCollector.write_results requires output paths "
                "(construct with paths=...)."
            )
        logger.info("Writing all error statistics...")
        paths = self._paths  # narrowed to ErrorStatsOutputPaths by the guard above
        self._write_error_stats(paths)
        self._write_mismatch_stats(paths)
        self._write_insertion_stats(paths)
        self._write_deletion_stats(paths)
        self._write_per_read_stats(paths)
        self._write_per_base_stats(paths)
        self._write_single_deletion_stats(paths)
        self._write_ref_summary_stats(paths)
        logger.info("All error statistics successfully written.")

    def _write_error_stats(self, paths: ErrorStatsOutputPaths) -> None:
        logger.info("Writing positional error statistics to {}", paths.error)
        pos_stats = PositionalErrorStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        # null = smoothing unavailable (no --fasta); with a reference, eventless
        # positions read 0.0 like the integer columns.
        if self._get_ref_seq is None:

            def smoothed(v: float | None) -> float | None:
                return v
        else:

            def smoothed(v: float | None) -> float | None:
                return v if v is not None else 0.0

        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            seq_len = self._error_params_map[seq_name].seq_len
            depth = self._depth_array(ref_stats, seq_len)
            for i in range(1, seq_len + 1):
                counts = ref_stats.positional_errors.get(i, _PositionalErrorCounts())
                total = depth[i - 1]
                sm = smoothed(counts.smoothed_deletion)
                sm_rate = None if sm is None else (sm / total if total else 0.0)
                sm_ins = smoothed(counts.smoothed_insertion)
                sm_ins_rate = None if sm_ins is None else (sm_ins / total if total else 0.0)
                pos_stats.add(
                    seq_name,
                    i,
                    counts.insertions,
                    sm_ins,
                    counts.deletions,
                    sm,
                    counts.mismatches,
                    counts.to_a,
                    counts.to_c,
                    counts.to_g,
                    counts.to_t,
                    counts.to_n,
                    total,
                    (counts.insertions / total) if total else 0.0,
                    sm_ins_rate,
                    (counts.deletions / total) if total else 0.0,
                    sm_rate,
                    (counts.mismatches / total) if total else 0.0,
                    (counts.to_a / total) if total else 0.0,
                    (counts.to_c / total) if total else 0.0,
                    (counts.to_g / total) if total else 0.0,
                    (counts.to_t / total) if total else 0.0,
                    (counts.to_n / total) if total else 0.0,
                )
        pos_stats.write_parquet(paths.error)

    def _write_single_deletion_stats(self, paths: ErrorStatsOutputPaths) -> None:
        logger.info("Writing single deletion statistics to {}", paths.single_deletion)
        single_del_stats = SingleDeletionStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            seq_len = self._error_params_map[seq_name].seq_len
            for i in range(1, seq_len + 1):
                counts = ref_stats.positional_errors.get(i, _PositionalErrorCounts())
                single_del_stats.add(seq_name, i, counts.deletions, counts.single_deletions)
        single_del_stats.write_parquet(paths.single_deletion)

    def _write_ref_summary_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """One row per reference: depth evenness + worst positional error rate.

        ``max_min_rate`` = min depth / max depth over ALL reference positions
        (the ``error.parquet`` ``total`` depth universe, zeros included — an
        uncovered base pins it at 0.0; 0.0 too when no read covers the ref).
        ``max_error_rate`` = max over positions of
        max(insertion_rate, deletion_rate, mismatch_rate) — value-identical
        to the per-position ``*_rate`` columns of ``error.parquet``.
        """
        logger.info("Writing per-reference summary to {}", paths.ref_summary)
        ref_summary = RefSummaryStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            seq_len = self._error_params_map[seq_name].seq_len
            depth = self._depth_array(ref_stats, seq_len)
            max_depth = max(depth, default=0)
            min_depth = min(depth, default=0)
            max_min_rate = (min_depth / max_depth) if max_depth else 0.0
            max_error_rate = 0.0
            for pos, counts in ref_stats.positional_errors.items():
                if not 1 <= pos <= seq_len:
                    continue
                total = depth[pos - 1]
                worst = max(
                    (counts.insertions / total) if total else 0.0,
                    (counts.deletions / total) if total else 0.0,
                    (counts.mismatches / total) if total else 0.0,
                )
                if worst > max_error_rate:
                    max_error_rate = worst
            ref_summary.add(seq_name, max_min_rate, max_error_rate)
        ref_summary.write_parquet(paths.ref_summary)

    def _write_mismatch_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """Substitution/accuracy matrix cells: 16 dense rows per reference.

        ``adf``/``adr`` split each count by the reads' strand (FLAG 0x10) —
        forward and reverse supporting observations. The diagonal
        (ref == alt) carries inner-region match observations, also
        strand-split — null when no reference accessor was given (match
        counting off; the CLI always gives one). ``rate`` = (adf+adr) /
        the sequence's mismatch total, off-diagonal only, 0.0 on zero
        total. ``norm_rate`` = (adf+adr) / the row total (matches + all
        mismatches from that ref base, N read-base mismatches included in
        the denominator without a row of their own) — the conditional
        P(read base | ref base), the ref-composition bias removed; 0.0 on
        zero row total. A strand-balanced true substitution keeps
        ``adf ~ adr``; a strand-asymmetric one flags an artifact.
        """
        logger.info("Writing mismatch table to {}", paths.mismatch)
        mismatch_stats = MismatchLongStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        has_ref = self._get_ref_seq is not None
        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            m_total = ref_stats.per_base_summary.mismatches
            for ref_base, ref_idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
                fwd_row = ref_stats.mismatch_matrix_fwd[ref_idx]
                rev_row = ref_stats.mismatch_matrix_rev[ref_idx]
                row_total = (
                    ref_stats.match_fwd[ref_idx]
                    + ref_stats.match_rev[ref_idx]
                    + sum(fwd_row)
                    + sum(rev_row)
                )
                for alt_base, alt_idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
                    if ref_idx == alt_idx:
                        adf = ref_stats.match_fwd[ref_idx] if has_ref else None
                        adr = ref_stats.match_rev[ref_idx] if has_ref else None
                        rate = None
                    else:
                        adf = fwd_row[alt_idx]
                        adr = rev_row[alt_idx]
                        rate = ((adf + adr) / m_total) if m_total else 0.0
                    total = None if adf is None or adr is None else adf + adr
                    norm_rate = (
                        None
                        if total is None
                        else ((total / row_total) if row_total else 0.0)
                    )
                    mismatch_stats.add(seq_name, ref_base, alt_base, adf, adr, rate, norm_rate)
        mismatch_stats.write_parquet(paths.mismatch)

    def _write_insertion_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """One row per reference: inserted-base composition + rates.

        ``total`` = all inserted bases (N included); ``ins_a``..``ins_t``
        and their rates (count/total, inside the sequence) cover A/C/G/T.
        """
        logger.info("Writing insertion summary to {}", paths.insertion)
        typed = IndelCompositionStats("ins")
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            s = ref_stats.insertion_summary
            typed.add(
                seq_name, ref_stats.per_base_summary.insertions, s[0], s[1], s[2], s[3]
            )
        typed.write_parquet(paths.insertion)

    def _write_deletion_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """One row per reference: deleted-base composition + rates.

        ``total`` = all deleted bases (N included); ``del_a``..``del_t``
        and their rates (count/total, inside the sequence) cover A/C/G/T.
        """
        logger.info("Writing deletion summary to {}", paths.deletion)
        typed = IndelCompositionStats("del")
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            ref_stats = self._stats_by_ref.get(seq_name, default)
            s = ref_stats.deletion_summary
            typed.add(
                seq_name, ref_stats.per_base_summary.deletions, s[0], s[1], s[2], s[3]
            )
        typed.write_parquet(paths.deletion)

    def _write_per_read_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """One row per reference: read-level counts + rates vs tallied reads."""
        logger.info("Writing per_read statistics to {}", paths.per_read)
        typed = PerRefCountsStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            summary = self._stats_by_ref.get(seq_name, default).per_read_summary
            typed.add(
                seq_name,
                summary.total_reads,
                summary.reads_with_insertion,
                summary.reads_with_deletion,
                summary.reads_with_mismatch,
            )
        typed.write_parquet(paths.per_read)

    def _write_per_base_stats(self, paths: ErrorStatsOutputPaths) -> None:
        """One row per reference: base-level counts + rates vs aligned bases."""
        logger.info("Writing per_base statistics to {}", paths.per_base)
        typed = PerRefCountsStats()
        sorted_refs = sorted(self._error_params_map.keys())
        default = _PerRefErrorStats()
        for seq_name in sorted_refs:
            summary = self._stats_by_ref.get(seq_name, default).per_base_summary
            typed.add(
                seq_name,
                summary.total_aligned_bases,
                summary.insertions,
                summary.deletions,
                summary.mismatches,
            )
        typed.write_parquet(paths.per_base)

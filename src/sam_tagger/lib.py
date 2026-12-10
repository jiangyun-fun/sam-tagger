"""Per-subcommand orchestrators for sam-tagger.

Four independent entry points, each a focused single pass over the BAM:

- ``run_annotate``    — BAM -> tagged BAM (+ optional FASTQ + tag stats). Writes BAM.
- ``run_error_stats`` — BAM -> 8 cs-tag error Parquet files. Read-only.
- ``run_pileup``      — BAM -> pileup Parquet. Read-only.
- ``run_qc_summary``  — BAM -> one per-reference QC summary Parquet. Read-only.

Splitting the work across four commands means the BAM is re-read when a user
runs more than one, but each command has a fixed I/O contract (one output
shape) — making them clean, composable pipeline steps. The ``cs`` tag is
already on the BAM, so the re-reads are cheap.
"""

from __future__ import annotations

import gzip
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import pysam
from loguru import logger

from sam_tagger.bed import parse_bed
from sam_tagger.cli import AnnotateArgs, ErrorStatsArgs, PileupArgs, QcSummaryArgs
from sam_tagger.config import (
    AllConfigParams,
    build_params,
    load_config,
    parse_config,
)
from sam_tagger.parallel import (
    configure_worker_logging,
    merge_parquet,
    merge_simple_stats,
    merge_typed_stats,
    reference_shards,
    run_shards,
)
from sam_tagger.processing import (
    CS_REGEX,
    calculate_match_start_end,
    calculate_max_indel_lengths,
    calculate_ref_consuming_length_before_end_soft,
    calculate_soft_clip_lengths,
    check_amplicon_primers,
    count_errors_from_parsed,
    extract_sub_read_for_ref_region,
    fetch_next_n_bases,
    is_on_target_parsed,
    parse_cs_tag,
    resolve_subread_coords,
    sum_match_del_skip_cigar,
    write_fastq_entry,
)
from sam_tagger.stats.error_stats import ErrorStatsCollector, ErrorStatsOutputPaths
from sam_tagger.stats.length_dist import LengthDistCollector
from sam_tagger.stats.pileup_stats import PileupStatsCollector
from sam_tagger.stats.qc_summary import QcSummaryCollector
from sam_tagger.stats.tag_stats import StatsCollector

# --- shared helpers ---


def _open_reader(input_bam: Path) -> pysam.AlignmentFile:
    """Open an alignment reader; '-' means stdin (BAM). Files auto-detect BAM/CRAM/SAM."""
    path = str(input_bam)
    if path == "-":
        return pysam.AlignmentFile("-", "rb")  # stdin stays BAM
    return pysam.AlignmentFile(path)  # auto-detect BAM/CRAM/SAM by content


def _open_writer(
    output: Path,
    header: pysam.AlignmentHeader,
    fmt: str = "bam",
    fasta: Path | None = None,
    compression_level: int | None = None,
) -> pysam.AlignmentFile:
    """Open a BAM/CRAM/SAM writer preserving the input header; '-' means stdout.

    ``fmt`` selects the container (``bam``/``cram``/``sam``); CRAM requires a
    ``fasta`` reference to encode against. ``compression_level`` (0-9) applies
    to BAM output only; ``None`` keeps the pysam default.
    """
    if compression_level is not None and not 0 <= compression_level <= 9:
        raise ValueError(f"compression level must be 0-9 (got {compression_level})")
    if compression_level is not None and fmt != "bam":
        raise ValueError("compression level applies to BAM output only")
    dest = str(output)
    mode = {"bam": "wb", "cram": "wc", "sam": "w"}[fmt]
    if fmt == "cram":
        if fasta is None:
            raise ValueError("CRAM output requires --fasta (a reference to encode against).")
        return pysam.AlignmentFile(dest, mode, header=header, reference_filename=str(fasta))
    options = None if compression_level is None else [f"level={compression_level}"]
    return pysam.AlignmentFile(dest, mode, header=header, format_options=options)


# --- per-reference sharding helpers ---


def _header_ref_pairs(input_bam: Path) -> list[tuple[str, int]]:
    """(name, length) in header order; raises before any worker starts without an index."""
    with closing(_open_reader(input_bam)) as reader:
        _require_index(reader)
        return list(zip(reader.references, reader.lengths, strict=True))


def _header_ref_list(input_bam: Path) -> list[str]:
    return [name for name, _ in _header_ref_pairs(input_bam)]


def _check_jobs(jobs: int) -> None:
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1 (got {jobs})")


def _open_alignment(path: Path, fmt: str, fasta: Path | None) -> pysam.AlignmentFile:
    """Open a shard output for the merge; CRAM parts need the reference FASTA."""
    if fmt == "cram":
        if fasta is None:
            raise ValueError("CRAM shard merge requires --fasta")
        return pysam.AlignmentFile(str(path), "rb", reference_filename=str(fasta))
    return pysam.AlignmentFile(str(path), "rb")


def _require_index(reader: pysam.AlignmentFile) -> None:
    if not reader.has_index():
        raise ValueError(
            "jobs > 1 needs an index on the input BAM (samtools index); "
            "none was found"
        )


def _iter_records(
    reader: pysam.AlignmentFile,
    refs: list[str] | None,
    include_unmapped: bool = False,
):
    """Records of the whole file (``refs is None``) or of the shard, in file order.

    ``include_unmapped`` lets the last shard emit the coordinate-less records
    that no reference fetch returns; only ``annotate`` writes them through.
    """
    if refs is None:
        yield from reader.fetch(until_eof=True)
        return
    for name in refs:
        yield from reader.fetch(name)
    if include_unmapped:
        yield from reader.fetch("*")


def _load_params(
    config_path: Path | None,
    header_ref_lengths: dict[str, int],
    fasta: pysam.FastaFile | None,
    want_ap: bool,
    refs: list[str] | None,
) -> AllConfigParams:
    """Resolve the config for ``refs`` (all references when ``None``).

    A shard parses then filters the CSV before resolving, so AP needles are
    fetched for the shard's references only; validation still runs against
    the full header.
    """
    if refs is None:
        return load_config(config_path, header_ref_lengths, fasta=fasta, want_ap=want_ap)
    if config_path is None:
        return AllConfigParams()
    keep = set(refs)
    parsed = {name: entry for name, entry in parse_config(config_path).items() if name in keep}
    return build_params(parsed, header_ref_lengths, fasta=fasta, want_ap=want_ap)


def _header_refs(reader: pysam.AlignmentFile) -> list[tuple[str, int]]:
    """Return [(ref_name, seq_len), ...] for every reference in the BAM header."""
    out: list[tuple[str, int]] = []
    for tid in range(reader.nreferences):
        name = reader.get_reference_name(tid)
        out.append((name, reader.get_reference_length(name)))
    return out


class _HasCsTag(Protocol):
    """Structural type for the cs-tag check — accepts pysam records and test fakes."""

    def has_tag(self, tag: str) -> bool: ...


class _CsWatch:
    """Counts mapped reads lacking a ``cs`` tag; warns early + summarizes.

    ``needs_cs`` gates the whole thing (``False`` -> ``observe``/``summarize`` are
    no-ops), so a run that only uses CIGAR-based features (FL) stays silent.
    Warn-only — never aborts (FL still works without cs).
    """

    _EARLY_THRESHOLD = 1000
    _EARLY_FRAC = 0.5

    def __init__(self, *, needs_cs: bool) -> None:
        self._needs = needs_cs
        self._scanned = 0
        self._missing = 0
        self._warned = False

    def observe(self, record: _HasCsTag) -> None:
        """Call once per mapped record, before any cs-based work."""
        if not self._needs:
            return
        self._scanned += 1
        if not record.has_tag("cs"):
            self._missing += 1
        if (
            not self._warned
            and self._scanned >= self._EARLY_THRESHOLD
            and self._missing / self._scanned > self._EARLY_FRAC
        ):
            logger.warning(
                "{} of the first {} mapped reads lack a 'cs' tag — TC/EE/AP/error/pileup "
                "will be empty for them. Align with minimap2 --cs so reads carry the cs tag?",
                self._missing,
                self._scanned,
            )
            self._warned = True

    def summarize(self) -> None:
        """Call after the read loop."""
        if self._needs and self._missing > 0:
            logger.warning(
                "{} mapped read(s) lacked a 'cs' tag and were skipped for cs-based features.",
                self._missing,
            )


# ===========================================================================
# annotate
# ===========================================================================


def _validate_annotate_args(args: AnnotateArgs) -> None:
    """Fail fast on missing inputs that no config or shard can satisfy."""
    logger.info("Validating annotate arguments...")

    has_action = any([
        args.add_fl, args.add_ms, args.add_me, args.add_tc, args.add_ap,
        args.add_ss, args.add_es, args.add_dm, args.add_ee,
        args.add_il, args.add_dl, args.add_nb,
        args.fl_stats, args.tc_stats, args.ap_stats, args.nb_stats,
        args.extract_sub_reads_fastq,
        args.extract_left_softclip_fastq,
        args.extract_right_softclip_fastq,
    ])
    if not has_action:
        raise ValueError(
            "annotate: no action requested. Pass at least one --add-* tag, "
            "extraction, or --*-stats flag."
        )

    if args.output_format == "cram" and args.fasta is None:
        raise ValueError("annotate: --output-format cram requires --fasta.")

    if (args.add_ap is not None or args.ap_stats is not None) and args.fasta is None:
        raise ValueError(
            "annotate: --add-ap/--ap-stats require --fasta "
            "(AP needles are the reference windows)."
        )


def _validate_annotate_nb_fasta(args: AnnotateArgs) -> None:
    if (args.add_nb is not None or args.nb_stats is not None) and args.fasta is None:
        raise ValueError("annotate: --add-nb/--nb-stats require --fasta.")


def _validate_annotate_features(args: AnnotateArgs, cfg: AllConfigParams) -> None:
    """Fail fast when a requested feature has no resolved reference in the config."""
    if (args.add_tc is not None or args.tc_stats is not None) and cfg.tc is None:
        raise ValueError(
            "annotate: --add-tc/--tc-stats require a config with tc_primer_start_len "
            "and tc_primer_end_len."
        )
    if (args.add_ap is not None or args.ap_stats is not None) and cfg.ap is None:
        raise ValueError(
            "annotate: --add-ap/--ap-stats require a config with amp_primer_start_len "
            "and amp_primer_end_len."
        )
    if args.extract_sub_reads_fastq is not None and cfg.sub_read is None:
        raise ValueError(
            "annotate: --extract-sub-reads-fastq requires a config with subread_start "
            "and subread_end."
        )
    if (args.add_nb is not None or args.nb_stats is not None) and cfg.nb is None:
        raise ValueError("annotate: --add-nb/--nb-stats require a config with next_n.")


def _validate_annotate(
    args: AnnotateArgs, cfg: AllConfigParams, check_features: bool = True
) -> None:
    """Fail fast on missing inputs before any output file is created."""
    _validate_annotate_args(args)
    if check_features:
        _validate_annotate_features(args, cfg)
    _validate_annotate_nb_fasta(args)
    logger.info("Argument validation successful.")


def run_annotate(args: AnnotateArgs) -> None:
    """Single pass: add tags (+ extract FASTQ + tag stats), write output BAM."""
    _check_jobs(args.jobs)
    if args.jobs > 1:
        _run_annotate_sharded(args)
        return
    _process_annotate(args, None)


def _process_annotate(
    args: AnnotateArgs, refs: list[str] | None, include_unmapped: bool = False
) -> None:
    with ExitStack() as stack:
        bam_reader = stack.enter_context(closing(_open_reader(args.input_bam)))
        if refs is not None:
            _require_index(bam_reader)
        header_refs = _header_refs(bam_reader)
        full_ref_lengths = dict(header_refs)
        if refs is not None:
            keep = set(refs)
            header_refs = [pair for pair in header_refs if pair[0] in keep]
        ref_lengths = dict(header_refs)

        ap_requested = args.add_ap is not None or args.ap_stats is not None
        nb_requested = args.add_nb is not None or args.nb_stats is not None
        need_fasta = args.fasta is not None and (ap_requested or nb_requested)
        faidx_reader = (
            stack.enter_context(closing(pysam.FastaFile(str(args.fasta))))
            if need_fasta else None
        )
        cfg = _load_params(args.config, full_ref_lengths, faidx_reader, ap_requested, refs)
        # a shard's feature map may be empty for its references; the parent
        # validates presence from the config file once
        _validate_annotate(args, cfg, check_features=refs is None)

        logger.info("--- annotate: initialization ---")

        def _maybe_gzip(path: Path | None):
            return stack.enter_context(closing(gzip.open(path, "wt"))) if path else None

        fastq_writer = _maybe_gzip(args.extract_sub_reads_fastq)
        left_sc_writer = _maybe_gzip(args.extract_left_softclip_fastq)
        right_sc_writer = _maybe_gzip(args.extract_right_softclip_fastq)

        bam_writer = stack.enter_context(
            closing(
                _open_writer(
                    args.output_bam,
                    bam_reader.header,
                    args.output_format,
                    args.fasta,
                    args.compression_level,
                )
            )
        )
        stats = StatsCollector(args, cfg, [name for name, _ in header_refs])
        _annotate_loop(
            args, cfg, ref_lengths, bam_reader,
            _iter_records(bam_reader, refs, include_unmapped), bam_writer,
            faidx_reader, fastq_writer, left_sc_writer, right_sc_writer, stats,
        )
        logger.info("--- writing tag statistics ---")
        stats.write_results()

    logger.info("annotate complete. Output written to {}", args.output_bam)


_STAT_ATTRS = ("fl_stats", "tc_stats", "ap_stats", "nb_stats")


def _run_annotate_sharded(args: AnnotateArgs) -> None:
    """Run annotate on contiguous reference shards, then merge BAM and stats."""
    if (
        args.extract_sub_reads_fastq is not None
        or args.extract_left_softclip_fastq is not None
        or args.extract_right_softclip_fastq is not None
    ):
        raise ValueError(
            "annotate: jobs > 1 is not supported with FASTQ extraction "
            "(a per-read stream has no reference merge)"
        )
    _validate_annotate_args(args)
    pairs = _header_ref_pairs(args.input_bam)
    full_ref_lengths = dict(pairs)
    ap_requested = args.add_ap is not None or args.ap_stats is not None
    nb_requested = args.add_nb is not None or args.nb_stats is not None
    need_fasta = args.fasta is not None and (ap_requested or nb_requested)
    with ExitStack() as stack:
        faidx = (
            stack.enter_context(closing(pysam.FastaFile(str(args.fasta))))
            if need_fasta
            else None
        )
        cfg_full = _load_params(args.config, full_ref_lengths, faidx, ap_requested, None)
        _validate_annotate(args, cfg_full)
    shards = reference_shards([name for name, _ in pairs], args.jobs)
    with TemporaryDirectory(prefix="sam-tagger-jobs-") as tmp:
        tmp_dir = Path(tmp)
        for index, shard in enumerate(shards):
            logger.info(
                "annotate: shard {} of {} ({} references)",
                index + 1, len(shards), len(shard),
            )
        parts = [tmp_dir / f"shard{index}.bam" for index in range(len(shards))]
        expected_refs = {
            "fl_stats": sorted(full_ref_lengths),
            "tc_stats": sorted(cfg_full.tc) if cfg_full.tc is not None else [],
            "ap_stats": sorted(cfg_full.ap) if cfg_full.ap is not None else [],
            "nb_stats": sorted(cfg_full.nb) if cfg_full.nb is not None else [],
        }
        stat_specs: dict[str, tuple[list[Path], Path]] = {}
        for attr in _STAT_ATTRS:
            target = getattr(args, attr)
            if target is not None:
                stat_specs[attr] = (
                    [tmp_dir / f"shard{index}.{attr}.parquet" for index in range(len(shards))],
                    target,
                )
        tasks: list[tuple[AnnotateArgs, list[str], bool]] = []
        for index, (shard, part) in enumerate(zip(shards, parts, strict=True)):
            overrides: dict[str, object] = {"output_bam": part}
            for attr, (paths, _target) in stat_specs.items():
                overrides[attr] = paths[index]
            tasks.append((replace(args, **overrides), shard, index == len(shards) - 1))
        run_shards(_annotate_shard_worker, tasks)

        with closing(_open_alignment(parts[0], args.output_format, args.fasta)) as first:
            header = first.header
        dest = args.output_bam
        write_path = dest if str(dest) == "-" else dest.with_name(dest.name + ".tmp")
        with closing(
            _open_writer(
                write_path, header, args.output_format, args.fasta, args.compression_level
            )
        ) as writer:
            for part in parts:
                with closing(_open_alignment(part, args.output_format, args.fasta)) as reader:
                    for record in reader.fetch(until_eof=True):
                        writer.write(record)
        if write_path != dest:
            write_path.replace(dest)
        for attr, (paths, target) in stat_specs.items():
            if attr in ("ap_stats", "nb_stats"):
                merge_typed_stats(
                    paths, target, expected_refs[attr], with_total=attr == "nb_stats"
                )
            else:
                merge_simple_stats(paths, target, expected_refs[attr])


def _annotate_shard_worker(
    args: AnnotateArgs, refs: list[str], include_unmapped: bool
) -> None:
    configure_worker_logging(args.verbose)
    _process_annotate(args, refs, include_unmapped)


def _annotate_loop(
    args: AnnotateArgs,
    cfg: AllConfigParams,
    ref_lengths: dict[str, int],
    bam_reader: pysam.AlignmentFile,
    records,
    bam_writer: pysam.AlignmentFile,
    faidx_reader,
    fastq_writer,
    left_sc_writer,
    right_sc_writer,
    stats: StatsCollector,
) -> None:
    fl_active = args.add_fl is not None or args.fl_stats is not None
    # cs is only needed for TC/EE (AP uses the read seq; FL/NB don't need cs).
    watch = _CsWatch(needs_cs=any([args.add_tc, args.tc_stats, args.add_ee]))
    record_count = 0

    logger.info("Processing BAM records...")
    for record in records:
        record_count += 1
        if record_count % 50000 == 0:
            logger.info("Processed {} records...", record_count)

        if record.is_unmapped:
            bam_writer.write(record)
            continue

        if record.is_secondary:
            bam_writer.write(record)
            continue

        watch.observe(record)

        qname = record.query_name or ""
        ref_name = bam_reader.get_reference_name(record.reference_id)
        header_ref_len = ref_lengths[ref_name]
        cigar = record.cigartuples or []

        # --- FL tag (header ref length; needs no config) ---
        if fl_active and sum_match_del_skip_cigar(cigar) == header_ref_len:
            stats.record_fl(ref_name)
            if args.add_fl is not None:
                record.set_tag(args.add_fl, 1, "i")

        # --- cs-derived tags (TC, EE) ---
        cs_tag = record.get_tag("cs") if record.has_tag("cs") else None
        parsed_ops = None
        if cs_tag is not None:
            parsed_ops = parse_cs_tag(str(cs_tag))

            if cfg.tc is not None:
                tc_params = cfg.tc.get(ref_name)
                if tc_params is not None and is_on_target_parsed(
                    record.reference_start, parsed_ops,
                    tc_params.primer_start_len, tc_params.primer_end_len, tc_params.seq_len,
                ):
                    stats.record_tc(ref_name)
                    if args.add_tc is not None:
                        record.set_tag(args.add_tc, "on_target", "Z")

            if args.add_ee is not None:
                record.set_tag(args.add_ee, count_errors_from_parsed(parsed_ops), "i")

        # --- AP tag ---
        if cfg.ap is not None:
            ap_params = cfg.ap.get(ref_name)
            if ap_params is not None:
                read_seq = record.query_sequence
                if read_seq:
                    status = check_amplicon_primers(
                        cigar, read_seq.encode(), record.reference_start, ap_params
                    )
                    stats.record_ap(ref_name, status)
                    if args.add_ap is not None:
                        record.set_tag(args.add_ap, status, "Z")

        # --- NB tag ---
        if cfg.nb is not None and faidx_reader is not None:
            nb_n = cfg.nb.get(ref_name)
            if nb_n is not None and record.reference_end is not None:
                fetched = fetch_next_n_bases(
                    record.reference_end, header_ref_len, ref_name, nb_n, faidx_reader
                )
                stats.record_nb(ref_name, fetched if fetched is not None else "")
                if args.add_nb is not None and fetched is not None:
                    record.set_tag(args.add_nb, fetched, "Z")

        # --- IL / DL tags (HI/HD removed: =IL>0 / =DL>0) ---
        if args.add_il is not None or args.add_dl is not None:
            max_ins, max_del = calculate_max_indel_lengths(cigar)
            if args.add_il is not None:
                record.set_tag(args.add_il, max_ins, "i")
            if args.add_dl is not None:
                record.set_tag(args.add_dl, max_del, "i")

        # --- MS / ME tags (1-based read positions) ---
        if args.add_ms is not None or args.add_me is not None:
            match_start, match_end = calculate_match_start_end(cigar)
            if match_start > 0:
                if args.add_ms is not None:
                    record.set_tag(args.add_ms, match_start, "i")
                if args.add_me is not None:
                    record.set_tag(args.add_me, match_end, "i")

        # --- SS / ES tags (SP removed: =SS+1) ---
        start_soft_len, end_soft_len = calculate_soft_clip_lengths(cigar)
        if args.add_ss is not None:
            record.set_tag(args.add_ss, start_soft_len, "i")
        if args.add_es is not None:
            record.set_tag(args.add_es, end_soft_len, "i")

        # --- DM tag ---
        if args.add_dm is not None:
            record.set_tag(
                args.add_dm, calculate_ref_consuming_length_before_end_soft(cigar), "i"
            )

        # --- soft-clip FASTQ extraction ---
        if left_sc_writer is not None and start_soft_len > 0:
            seq = record.query_sequence
            qual = record.query_qualities
            if seq and qual:
                write_fastq_entry(
                    left_sc_writer, qname,
                    seq[:start_soft_len].encode(), list(qual[:start_soft_len]),
                )
        if right_sc_writer is not None and end_soft_len > 0:
            seq = record.query_sequence
            qual = record.query_qualities
            if seq and qual:
                start_idx = len(seq) - end_soft_len
                write_fastq_entry(
                    right_sc_writer, qname,
                    seq[start_idx:].encode(), list(qual[start_idx:]),
                )

        # --- sub-read FASTQ extraction ---
        if fastq_writer is not None and cfg.sub_read is not None:
            unresolved = cfg.sub_read.get(ref_name)
            if unresolved is not None:
                resolved = resolve_subread_coords(unresolved.start, unresolved.end, header_ref_len)
                if resolved is not None:
                    start_0, end_0 = resolved
                    seq = record.query_sequence
                    qual = record.query_qualities
                    if seq and qual:
                        result = extract_sub_read_for_ref_region(
                            cigar, seq.encode(), list(qual), record.reference_start, start_0, end_0
                        )
                        if result is not None:
                            sub_seq, sub_qual = result
                            if sub_seq:
                                write_fastq_entry(fastq_writer, qname, sub_seq, sub_qual)

        bam_writer.write(record)

    logger.info("Processed {} records.", record_count)
    watch.summarize()


# ===========================================================================
# error-stats
# ===========================================================================


_ERROR_TABLES = (
    "error",
    "mismatch",
    "insertion",
    "deletion",
    "per_read",
    "per_base",
    "single_deletion",
    "ref_summary",
)

_ERROR_SORT_KEYS = {
    "error": ("seq_name", "position"),
    "single_deletion": ("seq_name", "position"),
    "mismatch": ("seq_name", "ref", "alt"),
}


def run_error_stats(args: ErrorStatsArgs) -> None:
    """Single pass: tally cs-tag errors and write 8 Parquet files (read-only)."""
    _check_jobs(args.jobs)
    if args.jobs > 1:
        _run_error_stats_sharded(args)
        return
    _process_error_stats(args, None)


def _run_error_stats_sharded(args: ErrorStatsArgs) -> None:
    """Run error-stats on reference shards; each shard writes only its refs."""
    pairs = _header_ref_pairs(args.input_bam)
    cfg_full = _load_params(args.config, dict(pairs), None, False, None)
    if cfg_full.error is None:
        raise ValueError(
            "error-stats: config has no error_primer_start_len / error_primer_end_len entries."
        )
    shards = reference_shards([name for name, _ in pairs], args.jobs)
    targets = ErrorStatsOutputPaths.from_args(args)
    with TemporaryDirectory(prefix="sam-tagger-jobs-") as tmp:
        tmp_dir = Path(tmp)
        parts: dict[str, list[Path]] = {
            name: [tmp_dir / f"shard{index}.{name}.parquet" for index in range(len(shards))]
            for name in _ERROR_TABLES
        }
        tasks: list[tuple[ErrorStatsArgs, list[str]]] = []
        for index, shard in enumerate(shards):
            overrides: dict[str, object] = {"prefix": None}
            for name in _ERROR_TABLES:
                overrides[f"{name}_out"] = parts[name][index]
            tasks.append((replace(args, **overrides), shard))
        run_shards(_error_stats_shard_worker, tasks)
        for name in _ERROR_TABLES:
            sort_by = _ERROR_SORT_KEYS.get(name, ("seq_name",))
            merge_parquet(parts[name], getattr(targets, name), sort_by)


def _error_stats_shard_worker(args: ErrorStatsArgs, refs: list[str]) -> None:
    configure_worker_logging(args.verbose)
    _process_error_stats(args, refs)


def _process_error_stats(args: ErrorStatsArgs, refs: list[str] | None) -> None:
    bam_reader = _open_reader(args.input_bam)
    try:
        if refs is not None:
            _require_index(bam_reader)
        header_refs = _header_refs(bam_reader)
        cfg = _load_params(args.config, dict(header_refs), None, False, refs)
        error_map = cfg.error
        if error_map is None:
            if refs is None:
                raise ValueError(
                    "error-stats: config has no error_primer_start_len / "
                    "error_primer_end_len entries."
                )
            # a shard whose references declare no error parameters writes empty tables
            error_map = {}
        paths = ErrorStatsOutputPaths.from_args(args)
        faidx_reader = pysam.FastaFile(str(args.fasta))

        def _get_ref_seq(name: str) -> str | None:
            return faidx_reader.fetch(name).upper()

        collector = ErrorStatsCollector(error_map, paths, get_ref_seq=_get_ref_seq)

        logger.info("Processing BAM records for error statistics...")
        watch = _CsWatch(needs_cs=True)
        record_count = 0
        for record in _iter_records(bam_reader, refs):
            record_count += 1
            if record.is_unmapped or record.is_secondary:
                continue
            watch.observe(record)
            if not record.has_tag("cs"):
                continue
            parsed = parse_cs_tag(str(record.get_tag("cs")))
            ref_name = bam_reader.get_reference_name(record.reference_id)
            collector.tally_from_parsed(
                parsed, record.reference_start, ref_name, record.query_name or "",
                record.is_reverse,
            )

        logger.info("Processed {} records.", record_count)
        watch.summarize()
        collector.write_results()
        faidx_reader.close()
    finally:
        bam_reader.close()

    logger.info("error-stats complete. Wrote 8 Parquet files (prefix/paths as given).")


# ===========================================================================
# pileup
# ===========================================================================


def run_pileup(args: PileupArgs) -> None:
    """Single pass: tally per-position pileup and write one Parquet (read-only)."""
    _check_jobs(args.jobs)
    if args.jobs > 1:
        _run_pileup_sharded(args)
        return
    _process_pileup(args, None)


def _run_pileup_sharded(args: PileupArgs) -> None:
    """Run the pileup on reference shards and merge the per-shard Parquet."""
    shards = reference_shards(_header_ref_list(args.input_bam), args.jobs)
    with TemporaryDirectory(prefix="sam-tagger-jobs-") as tmp:
        tmp_dir = Path(tmp)
        parts = [tmp_dir / f"shard{index}.parquet" for index in range(len(shards))]
        run_shards(
            _pileup_shard_worker,
            [
                (replace(args, output=part), shard)
                for shard, part in zip(shards, parts, strict=True)
            ],
        )
        merge_parquet(parts, args.output, ("seq_name", "pos", "alt"))


def _pileup_shard_worker(args: PileupArgs, refs: list[str]) -> None:
    configure_worker_logging(args.verbose)
    _process_pileup(args, refs)


def _process_pileup(args: PileupArgs, refs: list[str] | None) -> None:
    intervals = None
    if args.intervals is not None:
        logger.info("Parsing BED intervals from: {}", args.intervals)
        intervals = parse_bed(args.intervals)
        total = sum(len(v) for v in intervals.values())
        logger.info("Loaded {} intervals across {} chromosomes", total, len(intervals))

    faidx_reader = pysam.FastaFile(str(args.fasta)) if args.fasta is not None else None

    bam_reader = _open_reader(args.input_bam)
    try:
        if refs is not None:
            _require_index(bam_reader)
        header_refs = _header_refs(bam_reader)
        if refs is not None:
            keep = set(refs)
            header_refs = [pair for pair in header_refs if pair[0] in keep]
        ref_names = [name for name, _ in header_refs]
        ref_lengths = dict(header_refs)

        logger.info("Initializing pileup statistics with min_base_qual={}", args.min_base_qual)
        collector = PileupStatsCollector(
            min_base_qual=args.min_base_qual,
            ref_names=ref_names,
            ref_lengths=ref_lengths,
            faidx_reader=faidx_reader,
            intervals=intervals,
        )

        logger.info("Processing BAM records for pileup statistics...")
        watch = _CsWatch(needs_cs=True)
        record_count = 0
        for record in _iter_records(bam_reader, refs):
            record_count += 1
            if record.is_unmapped or record.is_secondary:
                continue
            watch.observe(record)
            cigar = record.cigartuples
            if cigar is None or not record.has_tag("cs"):
                continue
            ref_name = bam_reader.get_reference_name(record.reference_id)
            collector.tally_from_record(
                str(record.get_tag("cs")),
                cigar,
                record.reference_start,
                record.query_qualities,
                ref_name,
                record.is_reverse,
                CS_REGEX,
            )

        logger.info("Processed {} records.", record_count)
        watch.summarize()
        collector.write_results(args.output)
    finally:
        bam_reader.close()
        if faidx_reader is not None:
            faidx_reader.close()

    logger.info("pileup complete. Output written to {}", args.output)


# ===========================================================================
# qc-summary
# ===========================================================================


def run_qc_summary(args: QcSummaryArgs) -> None:
    """Single pass: emit one per-reference QC summary Parquet row (read-only).

    Joins FL (always, header length), TC + per-base error (need cs + config), and
    AP (need config + ``--fasta`` — the needles are reference windows) into one
    row per BAM-header reference. With no ``--config``, only
    ``total_reads``/``fl``/``fl_rate`` are populated.
    """
    _check_jobs(args.jobs)
    if args.jobs > 1:
        _run_qc_summary_sharded(args)
        return
    _process_qc_summary(args, None)


def _run_qc_summary_sharded(args: QcSummaryArgs) -> None:
    """Run qc-summary on reference shards and merge both Parquet outputs."""
    shards = reference_shards(_header_ref_list(args.input_bam), args.jobs)
    with TemporaryDirectory(prefix="sam-tagger-jobs-") as tmp:
        tmp_dir = Path(tmp)
        parts = [tmp_dir / f"shard{index}.parquet" for index in range(len(shards))]
        ld_parts = (
            [tmp_dir / f"shard{index}.ld.parquet" for index in range(len(shards))]
            if args.length_dist_out is not None
            else None
        )
        tasks: list[tuple[QcSummaryArgs, list[str]]] = []
        for index, (shard, part) in enumerate(zip(shards, parts, strict=True)):
            overrides: dict[str, object] = {"output": part}
            if ld_parts is not None:
                overrides["length_dist_out"] = ld_parts[index]
            tasks.append((replace(args, **overrides), shard))
        run_shards(_qc_summary_shard_worker, tasks)
        merge_parquet(parts, args.output, ("seq_name",))
        if ld_parts is not None:
            assert args.length_dist_out is not None
            merge_parquet(ld_parts, args.length_dist_out, ("seq_name", "metric", "value"))


def _qc_summary_shard_worker(args: QcSummaryArgs, refs: list[str]) -> None:
    configure_worker_logging(args.verbose)
    _process_qc_summary(args, refs)


def _process_qc_summary(args: QcSummaryArgs, refs: list[str] | None) -> None:
    bam_reader = _open_reader(args.input_bam)
    faidx_reader = (
        pysam.FastaFile(str(args.fasta))
        if (args.config is not None and args.fasta is not None)
        else None
    )
    try:
        if refs is not None:
            _require_index(bam_reader)
        header_refs = _header_refs(bam_reader)
        full_ref_lengths = dict(header_refs)
        ref_lengths = (
            {name: full_ref_lengths[name] for name in refs}
            if refs is not None
            else full_ref_lengths
        )
        cfg = _load_params(
            args.config, full_ref_lengths, faidx_reader, args.config is not None, refs
        )
        error_collector = ErrorStatsCollector(cfg.error) if cfg.error is not None else None
        qc = QcSummaryCollector(ref_lengths, tc_params=cfg.tc)
        length_dist = (
            LengthDistCollector(args.length_dist_out) if args.length_dist_out is not None else None
        )

        logger.info("Processing BAM records for QC summary...")
        watch = _CsWatch(needs_cs=(cfg.tc is not None or cfg.error is not None))
        record_count = 0
        for record in _iter_records(bam_reader, refs):
            if record.is_unmapped or record.is_secondary:
                continue
            record_count += 1
            watch.observe(record)
            ref_name = bam_reader.get_reference_name(record.reference_id)
            cigar = record.cigartuples or []
            qc.tally_total(ref_name)
            qc.tally_strand(ref_name, record.is_reverse)
            if length_dist is not None and not record.is_supplementary:
                length_dist.tally(
                    ref_name,
                    record.query_length,
                    calculate_ref_consuming_length_before_end_soft(cigar),
                )
            if sum_match_del_skip_cigar(cigar) == ref_lengths[ref_name]:
                qc.tally_fl(ref_name)

            cs_tag = record.get_tag("cs") if record.has_tag("cs") else None
            if cs_tag is not None:
                parsed_ops = parse_cs_tag(str(cs_tag))
                if cfg.tc is not None:
                    tc_params = cfg.tc.get(ref_name)
                    if tc_params is not None and is_on_target_parsed(
                        record.reference_start,
                        parsed_ops,
                        tc_params.primer_start_len,
                        tc_params.primer_end_len,
                        tc_params.seq_len,
                    ):
                        qc.tally_on_target(ref_name)
                if error_collector is not None:
                    error_collector.tally_from_parsed(
                        parsed_ops, record.reference_start, ref_name,
                        record.query_name or "", record.is_reverse,
                    )

            if cfg.ap is not None:
                ap_params = cfg.ap.get(ref_name)
                if ap_params is not None:
                    read_seq = record.query_sequence
                    if read_seq:
                        status = check_amplicon_primers(
                            cigar, read_seq.encode(), record.reference_start, ap_params
                        )
                        qc.tally_ap(ref_name, status)

        logger.info("Processed {} records.", record_count)
        watch.summarize()
        if length_dist is not None:
            length_dist.write_results()
        qc.write_results(args.output, error_collector)
    finally:
        bam_reader.close()
        if faidx_reader is not None:
            faidx_reader.close()

    logger.info("qc-summary complete. Output written to {}", args.output)

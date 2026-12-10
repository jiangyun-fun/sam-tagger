"""Per-reference process sharding shared by the four subcommands.

``--jobs N`` splits the header reference list into contiguous, balanced
shards, runs one forked process per shard, and merges the shard outputs in
the single-process row order. Contiguous shards keep ``annotate`` shard BAMs
in coordinate order, so their records concatenate unchanged.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from sam_tagger.parquet_writer import write_df_to_parquet


def reference_shards(ref_names: Sequence[str], jobs: int) -> list[list[str]]:
    """Split ``ref_names`` into at most ``jobs`` contiguous, balanced shards."""
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1 (got {jobs})")
    names = list(ref_names)
    if not names:
        return []
    count = min(jobs, len(names))
    base, extra = divmod(len(names), count)
    shards: list[list[str]] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        shards.append(names[start : start + size])
        start += size
    return shards


def run_shards(target: Callable[..., None], tasks: Sequence[tuple[Any, ...]]) -> None:
    """Run one worker process per task; raise when any child exits non-zero.

    Uses the ``spawn`` context: a fresh interpreter per worker carries no
    inherited file handles or capture state (a forked worker deadlocks under
    pytest's stdout capture). Arguments are plain dataclasses and paths.
    """
    if not tasks:
        return
    if len(tasks) == 1:
        target(*tasks[0])
        return
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=target, args=task) for task in tasks]
    for process in processes:
        process.start()
    exit_codes: list[int | None] = []
    for process in processes:
        process.join()
        exit_codes.append(process.exitcode)
    failed = [code for code in exit_codes if code not in (0, None)]
    if failed:
        raise RuntimeError(f"{len(failed)} shard(s) failed with exit codes {failed}")


def configure_worker_logging(verbose: int) -> None:
    """Apply the CLI verbosity inside a worker process (spawn starts a fresh interpreter)."""
    from sam_tagger.cli import _configure_logging

    _configure_logging(verbose)


def _existing(parts: Sequence[Path]) -> list[Path]:
    return [part for part in parts if part.exists()]


def _atomic_write(df: pl.DataFrame, output: Path) -> None:
    """Write beside the target and rename, so an interrupted run leaves no partial output."""
    tmp = output.with_name(output.name + ".tmp")
    write_df_to_parquet(df, tmp)
    tmp.replace(output)


def merge_parquet(parts: Sequence[Path], output: Path, sort_by: Sequence[str]) -> None:
    """Concatenate shard tables and write them in the single-run row order."""
    existing = _existing(parts)
    if not existing:
        raise FileNotFoundError(f"no shard output exists for {output}")
    frames = [pl.read_parquet(part) for part in existing]
    _atomic_write(pl.concat(frames).sort(list(sort_by)), output)


def merge_simple_stats(parts: Sequence[Path], output: Path, refs: Sequence[str]) -> None:
    """Sum counts per reference across shards over the expected reference set (FL/TC)."""
    frames = [pl.read_parquet(part) for part in _existing(parts)]
    summed = (
        pl.concat(frames)
        .group_by("seq_name")
        .agg(pl.col("count").sum().cast(pl.UInt64))
        if frames
        else pl.DataFrame(schema={"seq_name": pl.Utf8, "count": pl.UInt64})
    )
    grid = pl.DataFrame({"seq_name": list(refs)}, schema={"seq_name": pl.Utf8})
    merged = (
        grid.join(summed, on="seq_name", how="left")
        .with_columns(pl.col("count").fill_null(0).cast(pl.UInt64))
        .sort("seq_name")
    )
    _atomic_write(merged, output)


def merge_typed_stats(
    parts: Sequence[Path],
    output: Path,
    refs: Sequence[str],
    with_total: bool,
) -> None:
    """Rebuild the global (seq_name, type) grid over the expected references.

    A shard only knows the types its own reads produced, and a configured
    reference with no observations writes no rows at all, so both the
    references and the types come from the union of the expected set and the
    shard tables. The grid is zero-filled; the ``total`` row (NB) is
    recomputed and emitted last, after the sorted references.
    """
    frames = [pl.read_parquet(part) for part in _existing(parts)]
    body = (
        pl.concat(frames).filter(pl.col("seq_name") != "total")
        if frames
        else pl.DataFrame(schema={"seq_name": pl.Utf8, "type": pl.Utf8, "count": pl.UInt64})
    )
    types = sorted(body["type"].unique().to_list()) if body.height else []
    expected_refs = sorted(set(refs) | set(body["seq_name"].unique().to_list()))
    grid = pl.DataFrame(
        {
            "seq_name": [ref for ref in expected_refs for _ in types],
            "type": [type_name for _ in expected_refs for type_name in types],
        },
        schema={"seq_name": pl.Utf8, "type": pl.Utf8},
    )
    summed = body.group_by(["seq_name", "type"]).agg(pl.col("count").sum())
    merged = (
        grid.join(summed, on=["seq_name", "type"], how="left")
        .with_columns(pl.col("count").fill_null(0).cast(pl.UInt64))
        .sort(["seq_name", "type"])
    )
    if with_total:
        totals = (
            merged.group_by("type")
            .agg(pl.col("count").sum().cast(pl.UInt64))
            .with_columns(pl.lit("total").alias("seq_name"))
            .select("seq_name", "type", "count")
            .sort("type")
        )
        merged = pl.concat([merged, totals])
    _atomic_write(merged, output)

"""Basecalling self-consistency, homopolymer accuracy, and genomic alignment metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import edlib
import numpy as np
import pysam

from ncs.basecalling.dorado import BasecalledRead

_CIGAR_TOKEN_RE = re.compile(r"(\d+)([=XIDMHS])")


def phred_mean_qscore(quals: np.ndarray) -> float:
    """ONT probability-averaged Phred Q-score ``-10 log10(mean(10^(-q/10)))``."""
    arr = np.asarray(quals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mean_err = float(np.mean(np.power(10.0, -arr / 10.0)))
    return float(-10.0 * np.log10(max(mean_err, 1e-12)))


@dataclass(frozen=True)
class SelfConsistencyStats:
    """Pairwise comparison between a reconstructed read's basecall and the raw read's basecall."""

    read_id: str
    ref_len: int
    query_len: int
    length_ratio: float
    edit_distance: int
    matches: int
    mismatches: int
    insertions: int
    deletions: int
    identity: float  # M / (M + X + I + D)
    gap_compressed_identity: float  # M / (M + X + n_indel_events)
    mismatch_rate: float
    insertion_rate: float
    deletion_rate: float
    raw_qscore: float
    recon_qscore: float
    delta_qscore: float
    hp_total: int  # reference homopolymer runs of length >= min_hp
    hp_exact_rate: float  # fraction of ref homopolymers called with exact length
    hp_mae: float  # mean absolute length error (bp) on ref homopolymers


@dataclass(frozen=True)
class AlignmentStats:
    """Genomic alignment metrics for a single basecalled read against a reference assembly."""

    read_id: str
    mapped: bool
    ref_name: str
    mapq: int
    query_len: int
    aligned_query_len: int
    aligned_ref_len: int
    query_coverage: float
    matches: int
    mismatches: int
    insertions: int
    deletions: int
    identity: float  # M / (M + X + I + D)
    gap_compressed_identity: float  # M / (M + X + n_indel_events)
    mismatch_rate: float
    insertion_rate: float
    deletion_rate: float
    qscore: float
    hp_total: int
    hp_exact_rate: float
    hp_mae: float


def _homopolymer_runs(seq: str, min_len: int = 4) -> list[tuple[int, int, str]]:
    """Return ``(start, end, base)`` intervals for all homopolymer runs of length >= ``min_len``."""
    runs: list[tuple[int, int, str]] = []
    n = len(seq)
    i = 0
    while i < n:
        ch = seq[i]
        j = i + 1
        while j < n and seq[j] == ch:
            j += 1
        if j - i >= min_len and ch in "ACGT":
            runs.append((i, j, ch))
        i = j
    return runs


def _homopolymer_accuracy_from_cigar(
    ref_seq: str,
    query_seq: str,
    cigar_ops: list[tuple[int, str]],
    min_hp: int = 4,
) -> tuple[int, float, float]:
    """Compute homopolymer exact-length match rate and MAE over ``ref_seq`` runs >= ``min_hp``.

    Maps every reference position to its aligned query bases via the alignment CIGAR path
    (ops in ``{'=', 'X', 'M', 'I', 'D', 'S', 'H'}``), then counts how many matching base
    calls the query produced within each reference homopolymer span (including any
    insertions of the same base immediately inside the run).
    """
    runs = _homopolymer_runs(ref_seq, min_len=min_hp)
    if not runs:
        return 0, float("nan"), float("nan")

    # Build mapping: for each ref index r, store count of aligned query bases matching ref_seq[r]
    # and insertions right after ref index r.
    r_len = len(ref_seq)
    ref_matched_same = np.zeros(r_len, dtype=np.int32)
    ref_ins_same = np.zeros(r_len + 1, dtype=np.int32)
    ref_pos = 0
    qry_pos = 0

    for length, op in cigar_ops:
        if op in ("=", "X", "M"):
            for _ in range(length):
                if ref_pos < r_len and qry_pos < len(query_seq):
                    if query_seq[qry_pos] == ref_seq[ref_pos]:
                        ref_matched_same[ref_pos] = 1
                ref_pos += 1
                qry_pos += 1
        elif op == "I":
            # Insertion between ref_pos - 1 and ref_pos; attribute same-base insertions
            # to the adjacent homopolymer base if either side matches.
            for _ in range(length):
                if qry_pos < len(query_seq):
                    b = query_seq[qry_pos]
                    if ref_pos > 0 and ref_pos <= r_len and ref_seq[ref_pos - 1] == b:
                        ref_ins_same[ref_pos - 1] += 1
                    elif ref_pos < r_len and ref_seq[ref_pos] == b:
                        ref_ins_same[ref_pos] += 1
                qry_pos += 1
        elif op == "D":
            ref_pos += length
        elif op == "S":
            qry_pos += length
        # 'H' consumes neither query_sequence nor ref_seq

    exact = 0
    abs_err_sum = 0.0
    for start, end, _base in runs:
        true_len = end - start
        called_len = int(np.sum(ref_matched_same[start:end]) + np.sum(ref_ins_same[start:end]))
        err = abs(called_len - true_len)
        if err == 0:
            exact += 1
        abs_err_sum += float(err)

    total = len(runs)
    return total, exact / total, abs_err_sum / total


def evaluate_self_consistency(
    raw_read: BasecalledRead,
    recon_read: BasecalledRead | None,
    min_hp: int = 4,
) -> SelfConsistencyStats:
    """Compare a reconstructed read's basecall against the raw full-rate basecall via global NW."""
    ref_seq = raw_read.sequence.upper()
    ref_len = len(ref_seq)
    if recon_read is None or len(recon_read.sequence) == 0:
        return SelfConsistencyStats(
            read_id=raw_read.read_id,
            ref_len=ref_len,
            query_len=0,
            length_ratio=0.0,
            edit_distance=ref_len,
            matches=0,
            mismatches=0,
            insertions=0,
            deletions=ref_len,
            identity=0.0,
            gap_compressed_identity=0.0,
            mismatch_rate=0.0,
            insertion_rate=0.0,
            deletion_rate=1.0,
            raw_qscore=raw_read.mean_qscore,
            recon_qscore=0.0,
            delta_qscore=-raw_read.mean_qscore,
            hp_total=len(_homopolymer_runs(ref_seq, min_hp)),
            hp_exact_rate=0.0,
            hp_mae=float(min_hp),
        )

    qry_seq = recon_read.sequence.upper()
    qry_len = len(qry_seq)

    # Note: edlib cigar convention: 'I' = insertion to target (ref) i.e. query has extra base,
    # 'D' = deletion from target (ref) i.e. ref has extra base — matches standard SAM/BAM!
    res = edlib.align(qry_seq, ref_seq, mode="NW", task="path")
    cigar_str = res["cigar"] or ""
    ops = [(int(n_str), op) for n_str, op in _CIGAR_TOKEN_RE.findall(cigar_str)]

    matches = sum(n for n, op in ops if op == "=")
    mismatches = sum(n for n, op in ops if op == "X")
    insertions = sum(n for n, op in ops if op == "I")
    deletions = sum(n for n, op in ops if op == "D")
    n_indels = sum(1 for _, op in ops if op in ("I", "D"))

    denom = max(matches + mismatches + insertions + deletions, 1)
    gc_denom = max(matches + mismatches + n_indels, 1)

    hp_total, hp_exact, hp_mae = _homopolymer_accuracy_from_cigar(
        ref_seq, qry_seq, ops, min_hp=min_hp
    )

    return SelfConsistencyStats(
        read_id=raw_read.read_id,
        ref_len=ref_len,
        query_len=qry_len,
        length_ratio=qry_len / max(ref_len, 1),
        edit_distance=int(res["editDistance"]),
        matches=matches,
        mismatches=mismatches,
        insertions=insertions,
        deletions=deletions,
        identity=matches / denom,
        gap_compressed_identity=matches / gc_denom,
        mismatch_rate=mismatches / denom,
        insertion_rate=insertions / denom,
        deletion_rate=deletions / denom,
        raw_qscore=raw_read.mean_qscore,
        recon_qscore=recon_read.mean_qscore,
        delta_qscore=recon_read.mean_qscore - raw_read.mean_qscore,
        hp_total=hp_total,
        hp_exact_rate=hp_exact,
        hp_mae=hp_mae,
    )


# pysam cigartuples operation codes
_PYSAM_OP_MAP = {
    0: "M",
    1: "I",
    2: "D",
    3: "N",
    4: "S",
    5: "H",
    7: "=",
    8: "X",
}


def evaluate_alignment_bam(
    aligned_bam_path: str | Path,
    reference_fasta: str | Path | None = None,
    min_hp: int = 4,
) -> dict[str, AlignmentStats]:
    """Compute per-read alignment identity, error breakdown, and homopolymer accuracy from BAM.

    Requires ``--eqx`` CIGAR operations (``=`` and ``X``) as emitted by ``run_dorado_aligner``.
    If ``reference_fasta`` is supplied (indexed or uncompressed/bgzipped), also computes
    homopolymer accuracy directly against the aligned genomic reference sequence.
    """
    fasta_handle = pysam.FastaFile(str(reference_fasta)) if reference_fasta is not None else None
    results: dict[str, AlignmentStats] = {}
    try:
        with pysam.AlignmentFile(str(aligned_bam_path), "rb", check_sq=False) as bam:
            for rec in bam.fetch(until_eof=True):
                if rec.is_secondary or rec.is_supplementary:
                    continue
                rid = str(rec.query_name)
                seq = (rec.query_sequence or "").upper()
                qlen = len(seq)
                quals = (
                    np.asarray(rec.query_qualities, dtype=np.uint8)
                    if rec.query_qualities is not None
                    else np.zeros(qlen, dtype=np.uint8)
                )
                qscore = phred_mean_qscore(quals)

                if rec.is_unmapped or rec.cigartuples is None:
                    if rid not in results:
                        results[rid] = AlignmentStats(
                            read_id=rid,
                            mapped=False,
                            ref_name="*",
                            mapq=0,
                            query_len=qlen,
                            aligned_query_len=0,
                            aligned_ref_len=0,
                            query_coverage=0.0,
                            matches=0,
                            mismatches=0,
                            insertions=0,
                            deletions=0,
                            identity=0.0,
                            gap_compressed_identity=0.0,
                            mismatch_rate=0.0,
                            insertion_rate=0.0,
                            deletion_rate=0.0,
                            qscore=qscore,
                            hp_total=0,
                            hp_exact_rate=float("nan"),
                            hp_mae=float("nan"),
                        )
                    continue

                ops = [
                    (length, _PYSAM_OP_MAP[code])
                    for code, length in rec.cigartuples
                    if code in _PYSAM_OP_MAP
                ]
                matches = sum(n for n, op in ops if op == "=")
                mismatches = sum(n for n, op in ops if op == "X")
                insertions = sum(n for n, op in ops if op == "I")
                deletions = sum(n for n, op in ops if op == "D")
                n_indels = sum(1 for _, op in ops if op in ("I", "D"))

                # Fallback if aligner produced 'M' instead of '=/X'
                if matches == 0 and mismatches == 0 and any(op == "M" for _, op in ops):
                    nm = int(rec.get_tag("NM")) if rec.has_tag("NM") else 0
                    m_tot = sum(n for n, op in ops if op == "M")
                    mismatches = max(0, nm - insertions - deletions)
                    matches = max(0, m_tot - mismatches)

                denom = max(matches + mismatches + insertions + deletions, 1)
                gc_denom = max(matches + mismatches + n_indels, 1)
                aligned_qlen = int(rec.query_alignment_length)
                aligned_rlen = int(rec.reference_length or 0)
                ref_name = str(rec.reference_name or "*")

                hp_total = 0
                hp_exact = float("nan")
                hp_mae = float("nan")
                if fasta_handle is not None and ref_name != "*" and aligned_rlen > 0:
                    ref_slice = fasta_handle.fetch(
                        ref_name, rec.reference_start, rec.reference_end
                    ).upper()
                    # pysam returns rec.query_sequence already reverse-complemented to ref strand
                    hp_total, hp_exact, hp_mae = _homopolymer_accuracy_from_cigar(
                        ref_slice, seq, ops, min_hp=min_hp
                    )

                cand = AlignmentStats(
                    read_id=rid,
                    mapped=True,
                    ref_name=ref_name,
                    mapq=int(rec.mapping_quality),
                    query_len=qlen,
                    aligned_query_len=aligned_qlen,
                    aligned_ref_len=aligned_rlen,
                    query_coverage=aligned_qlen / max(qlen, 1),
                    matches=matches,
                    mismatches=mismatches,
                    insertions=insertions,
                    deletions=deletions,
                    identity=matches / denom,
                    gap_compressed_identity=matches / gc_denom,
                    mismatch_rate=mismatches / denom,
                    insertion_rate=insertions / denom,
                    deletion_rate=deletions / denom,
                    qscore=qscore,
                    hp_total=hp_total,
                    hp_exact_rate=hp_exact,
                    hp_mae=hp_mae,
                )
                prev = results.get(rid)
                if prev is None or (not prev.mapped) or (cand.matches > prev.matches):
                    results[rid] = cand
    finally:
        if fasta_handle is not None:
            fasta_handle.close()
    return results

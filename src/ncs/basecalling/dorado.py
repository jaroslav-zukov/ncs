"""Wrapper around Oxford Nanopore's Dorado CLI basecaller and aligner."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pysam


@dataclass(frozen=True)
class BasecalledRead:
    """Parsed basecall output for a single ONT read."""

    read_id: str
    sequence: str
    qualities: np.ndarray  # uint8 Phred scores (0..93)
    mean_qscore: float  # probability-averaged Phred Q-score (ONT standard)
    dorado_qs: float | None  # Dorado's own 'qs' tag when present


def find_dorado_binary(explicit_path: str | Path | None = None) -> Path:
    """Locate the Dorado executable via explicit path, ``DORADO_BIN``, ``PATH``, or ``~/tools``."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_bin = os.environ.get("DORADO_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("dorado")
    if which_bin:
        candidates.append(Path(which_bin))
    tools_dir = Path.home() / "tools"
    if tools_dir.exists():
        for match in sorted(tools_dir.glob("dorado-*/bin/dorado"), reverse=True):
            candidates.append(match)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Dorado binary not found. Set DORADO_BIN or install into ~/tools/dorado-*/bin/dorado."
    )


def ensure_dorado_model(
    model_name: str,
    models_dir: str | Path,
    dorado_bin: str | Path | None = None,
) -> Path:
    """Ensure a Dorado basecalling model is downloaded locally and return its directory.

    Tries ``dorado download`` first and falls back to ONT's official CDN archive
    (required for 4 kHz R10.4.1 ``v4.1.0`` models on Dorado >= 2.0).
    """
    import urllib.request
    import zipfile

    mdir = Path(models_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    model_path = mdir / model_name
    if model_path.is_dir() and any(model_path.iterdir()):
        return model_path

    exe = find_dorado_binary(dorado_bin)
    cmd = [
        str(exe),
        "download",
        "--model",
        model_name,
        "--models-directory",
        str(mdir),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode == 0 and model_path.is_dir() and any(model_path.iterdir()):
        return model_path

    # Direct CDN zip fallback for archived 4 kHz models (e.g. @v4.1.0)
    cdn_url = f"https://cdn.oxfordnanoportal.com/software/analysis/dorado/{model_name}.zip"
    zip_path = mdir / f"{model_name}.zip"
    urllib.request.urlretrieve(cdn_url, zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(mdir)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not model_path.is_dir():
        raise RuntimeError(f"Model download completed but directory missing: {model_path}")
    return model_path


def run_dorado_basecaller(
    pod5_path: str | Path,
    model_path: str | Path,
    output_bam: str | Path,
    *,
    device: str = "cpu",
    batchsize: int | None = None,
    chunksize: int | None = None,
    emit_moves: bool = False,
    dorado_bin: str | Path | None = None,
) -> Path:
    """Run ``dorado basecaller`` on ``pod5_path`` and write an unaligned BAM file."""
    exe = find_dorado_binary(dorado_bin)
    out_path = Path(output_bam)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "basecaller",
        "--device",
        device,
    ]
    if batchsize is not None:
        cmd.extend(["--batchsize", str(batchsize)])
    if chunksize is not None:
        cmd.extend(["--chunksize", str(chunksize)])
    if emit_moves:
        cmd.append("--emit-moves")
    cmd.extend([str(model_path), str(pod5_path)])

    with out_path.open("wb") as bam_fh:
        proc = subprocess.run(cmd, stdout=bam_fh, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Dorado basecaller failed (rc={proc.returncode}):\n{err_msg}")
    return out_path


def run_dorado_aligner(
    reference_path: str | Path,
    input_bam: str | Path,
    output_bam: str | Path,
    *,
    threads: int = 2,
    mm2_opts: str = "-x map-ont --secondary no -I 2G",
    dorado_bin: str | Path | None = None,
) -> Path:
    """Run ``dorado aligner`` (built-in minimap2 with ``--eqx``) to align basecalls to a genome."""
    exe = find_dorado_binary(dorado_bin)
    out_path = Path(output_bam)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "aligner",
        "--threads",
        str(threads),
        "--mm2-opts",
        mm2_opts,
        str(reference_path),
        str(input_bam),
    ]
    with out_path.open("wb") as bam_fh:
        proc = subprocess.run(cmd, stdout=bam_fh, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Dorado aligner failed (rc={proc.returncode}):\n{err_msg}")
    return out_path


def run_dorado_aligner_dir(
    reference_path: str | Path,
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    threads: int = 2,
    mm2_opts: str = "-x map-ont --secondary no -I 2G",
    dorado_bin: str | Path | None = None,
) -> Path:
    """Align a folder of BAM files against ``reference_path`` in one single index pass."""
    exe = find_dorado_binary(dorado_bin)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "aligner",
        "--threads",
        str(threads),
        "--mm2-opts",
        mm2_opts,
        "--output-dir",
        str(out_dir),
        str(reference_path),
        str(input_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Dorado batch aligner failed (rc={proc.returncode}):\n{err_msg}")
    return out_dir


def run_minimap2_align_bams(
    reference_fasta: str | Path,
    bam_by_slug: dict[str, Path],
    output_bam: str | Path,
    *,
    threads: int = 2,
    index_batch_size: str = "1G",
) -> Path:
    """Align all condition BAMs in ONE single low-RAM minimap2 pass with exact ``--eqx`` CIGARs.

    Encodes query names as ``{slug}::{read_id}`` into a temporary FASTQ, runs
    ``minimap2 -ax map-ont --eqx --secondary=no -I <batch> --split-prefix ...``,
    and converts the resulting SAM into a compressed BAM via pysam.
    """
    mm2 = shutil.which("minimap2")
    if mm2 is None:
        raise FileNotFoundError("minimap2 not found on PATH")

    out_path = Path(output_bam)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fq = out_path.with_suffix(".combined.fastq")
    split_prefix = out_path.with_suffix(".mm2split")

    n_written = 0
    with tmp_fq.open("w", encoding="utf-8") as fq:
        for slug, bam_path in bam_by_slug.items():
            if not bam_path.exists():
                continue
            with pysam.AlignmentFile(str(bam_path), "rb", check_sq=False) as bam:
                for rec in bam.fetch(until_eof=True):
                    if rec.is_secondary or rec.is_supplementary:
                        continue
                    seq = rec.query_sequence or ""
                    if not seq:
                        continue
                    qual_str = (
                        pysam.qualities_to_qualitystring(rec.query_qualities)
                        if rec.query_qualities is not None
                        else "!" * len(seq)
                    )
                    fq.write(f"@{slug}::{rec.query_name}\n{seq}\n+\n{qual_str}\n")
                    n_written += 1

    if n_written == 0:
        raise RuntimeError("No basecalled reads found to align with minimap2.")

    cmd = [
        mm2,
        "-ax",
        "map-ont",
        "--eqx",
        "--secondary=no",
        "-I",
        index_batch_size,
        "--split-prefix",
        str(split_prefix),
        "-t",
        str(threads),
        str(reference_fasta),
        str(tmp_fq),
    ]
    tmp_sam = out_path.with_suffix(".sam")
    try:
        with tmp_sam.open("wb") as sam_fh:
            proc = subprocess.run(cmd, stdout=sam_fh, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"minimap2 failed (rc={proc.returncode}):\n{err_msg}")
        with (
            pysam.AlignmentFile(str(tmp_sam), "r") as sam_in,
            pysam.AlignmentFile(str(out_path), "wb", header=sam_in.header) as bam_out,
        ):
            for rec in sam_in.fetch(until_eof=True):
                bam_out.write(rec)
    finally:
        for p in [tmp_fq, tmp_sam, *out_path.parent.glob(f"{split_prefix.name}*")]:
            if p.exists():
                p.unlink()
    return out_path


def _prob_mean_qscore(quals: np.ndarray) -> float:
    """ONT probability-averaged Phred Q-score: ``-10 * log10(mean(10^(-q/10)))``."""
    if len(quals) == 0:
        return 0.0
    errs = np.power(10.0, -np.asarray(quals, dtype=np.float64) / 10.0)
    mean_err = float(np.mean(errs))
    if mean_err <= 0.0:
        return 60.0
    return float(-10.0 * np.log10(mean_err))


def parse_bam_reads(bam_path: str | Path) -> dict[str, BasecalledRead]:
    """Read primary/unaligned records from a Dorado BAM file into a dict keyed by ``read_id``."""
    out: dict[str, BasecalledRead] = {}
    with pysam.AlignmentFile(str(bam_path), "rb", check_sq=False) as bam:
        for rec in bam.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            rid = str(rec.query_name)
            seq = rec.query_sequence or ""
            quals = (
                np.asarray(rec.query_qualities, dtype=np.uint8)
                if rec.query_qualities is not None
                else np.zeros(len(seq), dtype=np.uint8)
            )
            qs_tag = float(rec.get_tag("qs")) if rec.has_tag("qs") else None
            out[rid] = BasecalledRead(
                read_id=rid,
                sequence=seq,
                qualities=quals,
                mean_qscore=_prob_mean_qscore(quals),
                dorado_qs=qs_tag,
            )
    return out

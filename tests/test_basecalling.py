"""Unit tests for POD5 round-trip I/O and basecalling evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pod5

from ncs.basecalling import (
    BasecalledRead,
    evaluate_self_consistency,
    phred_mean_qscore,
    picoamps_to_adc_int16,
    write_raw_subset_pod5,
    write_reconstructed_pod5,
)
from ncs.config import CLIVEOME_POD5_PATH


def test_pod5_roundtrip_bit_exact_and_reconstructed_write(tmp_path: Path) -> None:
    """Writing unmodified signal_pa via picoamps_to_adc_int16 reproduces int16 counts identically."""
    src = CLIVEOME_POD5_PATH
    assert src.exists(), f"Missing {src}"

    with pod5.Reader(src) as reader:
        rec = next(reader.reads())
        rid = str(rec.read_id)
        orig_adc = np.array(rec.signal, copy=True)
        orig_pa = np.array(rec.signal_pa, copy=True)
        cal = rec.calibration

    roundtrip_adc = picoamps_to_adc_int16(orig_pa, cal)
    assert np.array_equal(roundtrip_adc, orig_adc)

    # Test raw subset writer
    subset_path = tmp_path / "subset.pod5"
    n_written = write_raw_subset_pod5(src, subset_path, [rid])
    assert n_written == 1
    with pod5.Reader(subset_path) as r_sub:
        rec_sub = next(r_sub.reads())
        assert str(rec_sub.read_id) == rid
        assert np.array_equal(rec_sub.signal, orig_adc)

    # Test reconstructed writer with perturbed signal
    perturbed_pa = orig_pa + 1.5
    recon_path = tmp_path / "recon.pod5"
    n_recon = write_reconstructed_pod5(src, recon_path, {rid: perturbed_pa})
    assert n_recon == 1
    with pod5.Reader(recon_path) as r_rec:
        rec_out = next(r_rec.reads())
        assert str(rec_out.read_id) == rid
        assert rec_out.calibration == cal
        assert np.max(np.abs(rec_out.signal_pa - perturbed_pa)) <= abs(cal.scale)


def test_self_consistency_and_homopolymer_metrics() -> None:
    """Verify exact identity, indel breakdown, Phred mean Q, and homopolymer accuracy."""
    # Sequence with two homopolymers: AAAA (len 4) and TTTTT (len 5)
    ref_seq = "CGATAAAACGTACGTTTTTGC"
    raw = BasecalledRead(
        read_id="r1",
        sequence=ref_seq,
        qualities=np.full(len(ref_seq), 20, dtype=np.uint8),
        mean_qscore=phred_mean_qscore(np.full(len(ref_seq), 20, dtype=np.uint8)),
        dorado_qs=20.0,
    )
    assert np.isclose(raw.mean_qscore, 20.0, atol=1e-6)

    # Exact match -> identity 1.0, hp_exact 1.0, hp_mae 0.0
    perfect = evaluate_self_consistency(raw, raw, min_hp=4)
    assert perfect.identity == 1.0
    assert perfect.gap_compressed_identity == 1.0
    assert perfect.edit_distance == 0
    assert perfect.hp_total == 2
    assert perfect.hp_exact_rate == 1.0
    assert perfect.hp_mae == 0.0

    # Delete 1 T from TTTTT -> AAAA exact (err 0), TTTTT called as TTTT (err 1) -> hp_exact=0.5, mae=0.5
    qry_seq = "CGATAAAACGTACGTTTTGC"
    recon = BasecalledRead(
        read_id="r1",
        sequence=qry_seq,
        qualities=np.full(len(qry_seq), 17, dtype=np.uint8),
        mean_qscore=phred_mean_qscore(np.full(len(qry_seq), 17, dtype=np.uint8)),
        dorado_qs=17.0,
    )
    stats = evaluate_self_consistency(raw, recon, min_hp=4)
    assert stats.deletions == 1
    assert stats.insertions == 0
    assert stats.mismatches == 0
    assert np.isclose(stats.identity, 20 / 21)
    assert np.isclose(stats.delta_qscore, -3.0, atol=1e-6)
    assert stats.hp_total == 2
    assert np.isclose(stats.hp_exact_rate, 0.5)
    assert np.isclose(stats.hp_mae, 0.5)


def test_alignment_bam_and_genomic_homopolymers(tmp_path: Path) -> None:
    """Verify BAM alignment parser (--eqx CIGAR) and genomic homopolymer scoring."""
    import pysam

    from ncs.basecalling import evaluate_alignment_bam

    ref_seq = "ACGTAAAAATGCTTTTTGCA"  # AAAAA (5) and TTTTT (5)
    fasta_path = tmp_path / "mini_ref.fasta"
    fasta_path.write_text(f">contig1\n{ref_seq}\n", encoding="utf-8")

    bam_path = tmp_path / "mini.bam"
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "contig1", "LN": len(ref_seq)}]}
    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as out_bam:
        # Read 1: exact match except 1 T deleted from TTTTT -> 19 matches, 1 deletion
        r1 = pysam.AlignedSegment()
        r1.query_name = "read_mapped"
        r1.query_sequence = "ACGTAAAAATGCTTTTGCA"
        r1.flag = 0
        r1.reference_id = 0
        r1.reference_start = 0
        r1.mapping_quality = 60
        r1.cigar = [(7, 16), (2, 1), (7, 3)]  # 16=1D3=
        r1.query_qualities = pysam.qualitystring_to_array("I" * len(r1.query_sequence))
        out_bam.write(r1)

        # Read 2: unmapped
        r2 = pysam.AlignedSegment()
        r2.query_name = "read_unmapped"
        r2.query_sequence = "ACGTACGT"
        r2.flag = 4
        r2.reference_id = -1
        r2.reference_start = -1
        r2.mapping_quality = 0
        r2.query_qualities = pysam.qualitystring_to_array("5" * 8)
        out_bam.write(r2)

    stats = evaluate_alignment_bam(bam_path, reference_fasta=fasta_path, min_hp=4)
    assert stats["read_mapped"].mapped is True
    assert stats["read_mapped"].mapq == 60
    assert stats["read_mapped"].matches == 19
    assert stats["read_mapped"].deletions == 1
    assert np.isclose(stats["read_mapped"].identity, 19 / 20)
    assert stats["read_mapped"].hp_total == 2
    assert np.isclose(stats["read_mapped"].hp_exact_rate, 0.5)
    assert np.isclose(stats["read_mapped"].hp_mae, 0.5)
    assert stats["read_unmapped"].mapped is False
    assert stats["read_unmapped"].identity == 0.0


def test_dorado_model_loader_tensor_export_and_crf_loss(tmp_path: Path) -> None:
    """Verify exact PyTorch DoradoCRFModel loading, .tensor save/load, and differentiable CRF NLL."""
    import torch

    from ncs.basecalling import (
        DoradoCRFModel,
        compress_and_upsample_stream,
        crf_sequence_nll_loss,
        dorado_normalize_signal,
        load_dorado_tensor,
        log_partition_crf,
        save_dorado_tensor,
    )
    from ncs.config import DORADO_MODELS_DIR

    # Test .tensor archive round-trip independently of downloaded models
    t_orig = torch.randn(4, 3, dtype=torch.float32)
    t_path = tmp_path / "dummy.tensor"
    save_dorado_tensor(t_orig, t_path)
    t_loaded = load_dorado_tensor(t_path)
    assert torch.allclose(t_orig, t_loaded, atol=0.0)

    # Test analog front-end compress + upsample shape preservation
    sig = 90.0 + 20.0 * np.sin(np.linspace(0, 8 * np.pi, 1000))
    for fe in ("fir_linear", "fir_cubic", "bessel_linear", "iad_linear"):
        y_up = compress_and_upsample_stream(sig, q=3, frontend=fe)
        assert y_up.shape == sig.shape
        assert np.isfinite(y_up).all()
    normed = dorado_normalize_signal(sig)
    assert normed.dtype == np.float32
    assert abs(float(np.median(normed))) < 1.0

    # Test exact differentiable Bonito/Dorado CRF log-partition & NLL gradient flow
    scores = torch.randn(20, 2, 4**4, requires_grad=True)  # state_len=3 -> 256 scores
    log_z = log_partition_crf(scores, state_len=3, n_base=4, blank_score=2.0)
    assert log_z.shape == (2,)
    assert torch.isfinite(log_z).all()

    targets = torch.tensor([[1, 2, 3, 4, 1, 2], [4, 3, 2, 1, 4, 0]], dtype=torch.long)
    lengths = torch.tensor([6, 5], dtype=torch.long)
    loss = crf_sequence_nll_loss(scores, targets, lengths, state_len=3, n_base=4, blank_score=2.0)
    assert float(loss.item()) >= 0.0
    loss.backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
    assert float(scores.grad.abs().sum().item()) > 0.0

    # If fast@v4.1.0 is downloaded locally, test exact model load + export round-trip
    fast_dir = DORADO_MODELS_DIR / "dna_r10.4.1_e8.2_400bps_fast@v4.1.0"
    if fast_dir.is_dir():
        model = DoradoCRFModel.from_dorado_dir(fast_dir)
        x = torch.randn(1, 1, 250)
        stem, logits = model(x)
        assert stem.shape == (1, 96, 50)
        assert logits.shape == (50, 1, 256)
        exp_dir = model.export_dorado_dir(tmp_path / fast_dir.name)
        model2 = DoradoCRFModel.from_dorado_dir(exp_dir)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)

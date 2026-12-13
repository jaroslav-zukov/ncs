"""Native PyTorch loader and Dorado ``.tensor`` exporter for Bonito/Dorado CRF models.

Parses a Dorado model directory (``config.toml`` + TorchScript ``*.tensor`` archives,
e.g. ``dna_r10.4.1_e8.2_400bps_fast@v4.1.0`` or ``hac@v4.1.0``), constructs the exact
differentiable PyTorch Conv1D-stem -> alternating-direction LSTM -> LinearCRF architecture,
and exports fine-tuned weights back into a genuine C++ Dorado model directory.
"""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _TensorArchive(nn.Module):
    """Single-parameter module matching Dorado's TorchScript ``*.tensor`` archive schema."""

    def __init__(self, tensor: torch.Tensor) -> None:
        super().__init__()
        self.register_parameter("0", nn.Parameter(tensor.detach().cpu().contiguous()))


def load_dorado_tensor(path: str | Path) -> torch.Tensor:
    """Load a single float32 tensor from a Dorado ``*.tensor`` TorchScript archive."""
    mod = torch.jit.load(str(path), map_location="cpu")
    params = dict(mod.named_parameters())
    if params:
        return next(iter(params.values())).detach().clone()
    buffers = dict(mod.named_buffers())
    if buffers:
        return next(iter(buffers.values())).detach().clone()
    raise RuntimeError(f"No parameter or buffer found in Dorado tensor archive: {path}")


def save_dorado_tensor(tensor: torch.Tensor, path: str | Path) -> None:
    """Save a tensor in Dorado's exact ``*.tensor`` TorchScript archive format."""
    holder = _TensorArchive(tensor.to(dtype=torch.float32))
    scripted = torch.jit.script(holder)
    scripted.save(str(path))


def dorado_normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Apply Dorado's per-read robust quantile/MAD standardization.

    Matches Dorado's default DNA R10.4.1 quantile scaling (q20/q90 with
    shift_multiplier=0.51, scale_multiplier=0.53) which centers ionic currents
    near zero with unit scale prior to ``conv0``.
    """
    arr = np.asarray(signal, dtype=np.float32)
    qa, qb = np.quantile(arr, [0.2, 0.9])
    shift = max(10.0, 0.51 * (qa + qb))
    scale = max(1.0, 0.53 * (qb - qa))
    return (arr - float(shift)) / float(scale)


@dataclass(frozen=True)
class DoradoModelSpec:
    """Parsed architectural specification from a Dorado ``config.toml``."""

    model_dir: Path
    config: dict[str, Any]
    conv_indices: tuple[int, ...]
    rnn_indices: tuple[int, ...]
    bottleneck_index: int | None
    crf_index: int
    total_stride: int
    state_len: int
    n_base: int
    blank_score: float
    crf_clamp: tuple[float, float]


class DoradoCRFModel(nn.Module):
    """Exact differentiable PyTorch mirror of a Dorado/Bonito CRF basecaller.

    Supports both ``fast@v4.1.0`` (3 Conv + 5 LSTM(96) + LinearCRF) and
    ``hac@v4.1.0`` (3 Conv + 5 LSTM(384) + Linear(384->128) + LinearCRF).
    BatchNorm parameters are already folded into the exported ``conv.weight``
    and ``conv.bias`` tensors in Dorado models.
    """

    def __init__(self, spec: DoradoModelSpec) -> None:
        super().__init__()
        self.spec = spec
        sublayers = spec.config["encoder"]["sublayers"]

        self.convs = nn.ModuleList()
        self.conv_clamps: list[tuple[float, float] | None] = []
        self.conv_tensor_ids: list[int] = []

        self.rnns = nn.ModuleList()
        self.rnn_reverse: list[bool] = []
        self.rnn_tensor_ids: list[int] = []

        self.bottleneck: nn.Linear | None = None
        self.bottleneck_tensor_id: int | None = None
        self.crf_linear: nn.Linear | None = None
        self.crf_tensor_id: int = spec.crf_index

        # In Dorado's numbered tensor convention, only parameterized/structural encoder
        # sublayers increment the prefix index (clamps do not increment; permute increments!).
        tensor_idx = 0
        for i, layer in enumerate(sublayers):
            ltype = layer["type"]
            if ltype == "convolution":
                conv = nn.Conv1d(
                    in_channels=int(layer["insize"]),
                    out_channels=int(layer["size"]),
                    kernel_size=int(layer["winlen"]),
                    stride=int(layer["stride"]),
                    padding=int(layer["padding"]),
                    bias=bool(layer.get("bias", True)),
                )
                self.convs.append(conv)
                self.conv_tensor_ids.append(tensor_idx)
                nxt = sublayers[i + 1] if i + 1 < len(sublayers) else None
                if nxt is not None and nxt["type"] == "clamp":
                    self.conv_clamps.append((float(nxt["min"]), float(nxt["max"])))
                else:
                    self.conv_clamps.append(None)
                tensor_idx += 1
            elif ltype == "permute":
                tensor_idx += 1
            elif ltype == "lstm":
                rnn = nn.LSTM(
                    input_size=int(layer["insize"]),
                    hidden_size=int(layer["size"]),
                    num_layers=1,
                    bias=bool(layer.get("bias", True)),
                    bidirectional=False,
                )
                self.rnns.append(rnn)
                self.rnn_reverse.append(bool(layer.get("reverse", 0)))
                self.rnn_tensor_ids.append(tensor_idx)
                tensor_idx += 1
            elif ltype == "linear":
                in_f = int(layer["in_features"])
                out_f = int(layer["out_features"])
                self.bottleneck = nn.Linear(in_f, out_f, bias=bool(layer.get("bias", True)))
                self.bottleneck_tensor_id = tensor_idx
                tensor_idx += 1
            elif ltype == "linearcrfencoder":
                in_f = int(layer["insize"])
                n_base = int(layer["n_base"])
                state_len = int(layer["state_len"])
                out_f = n_base ** (state_len + 1)
                self.crf_linear = nn.Linear(in_f, out_f, bias=bool(layer.get("bias", False)))
                self.crf_tensor_id = tensor_idx
                tensor_idx += 1
            # 'clamp' does not consume a tensor index in Dorado's Bonito export

        assert self.crf_linear is not None, "Missing linearcrfencoder in config.toml"

    @classmethod
    def from_dorado_dir(cls, model_dir: str | Path) -> DoradoCRFModel:
        """Load a pre-trained Dorado model directory into an exact PyTorch ``DoradoCRFModel``."""
        mdir = Path(model_dir)
        with (mdir / "config.toml").open("rb") as fh:
            cfg = tomllib.load(fh)

        sublayers = cfg["encoder"]["sublayers"]
        total_stride = 1
        conv_ids: list[int] = []
        rnn_ids: list[int] = []
        bottleneck_id: int | None = None
        crf_id = -1
        state_len = int(cfg.get("global_norm", {}).get("state_len", 3))
        n_base = 4
        blank_score = 2.0
        crf_clamp = (-5.0, 5.0)

        t_idx = 0
        for i, layer in enumerate(sublayers):
            ltype = layer["type"]
            if ltype == "convolution":
                conv_ids.append(t_idx)
                total_stride *= int(layer["stride"])
                t_idx += 1
            elif ltype == "permute":
                t_idx += 1
            elif ltype == "lstm":
                rnn_ids.append(t_idx)
                t_idx += 1
            elif ltype == "linear":
                bottleneck_id = t_idx
                t_idx += 1
            elif ltype == "linearcrfencoder":
                crf_id = t_idx
                n_base = int(layer["n_base"])
                state_len = int(layer["state_len"])
                blank_score = float(layer.get("blank_score", 2.0))
                nxt = sublayers[i + 1] if i + 1 < len(sublayers) else None
                if nxt is not None and nxt["type"] == "clamp":
                    crf_clamp = (float(nxt["min"]), float(nxt["max"]))
                t_idx += 1

        spec = DoradoModelSpec(
            model_dir=mdir,
            config=cfg,
            conv_indices=tuple(conv_ids),
            rnn_indices=tuple(rnn_ids),
            bottleneck_index=bottleneck_id,
            crf_index=crf_id,
            total_stride=total_stride,
            state_len=state_len,
            n_base=n_base,
            blank_score=blank_score,
            crf_clamp=crf_clamp,
        )
        model = cls(spec)
        model._load_weights_from_dir(mdir)
        return model

    def _load_weights_from_dir(self, mdir: Path) -> None:
        with torch.no_grad():
            for conv, tid in zip(self.convs, self.conv_tensor_ids):
                conv.weight.copy_(load_dorado_tensor(mdir / f"{tid}.conv.weight.tensor"))
                if conv.bias is not None:
                    conv.bias.copy_(load_dorado_tensor(mdir / f"{tid}.conv.bias.tensor"))

            for rnn, tid in zip(self.rnns, self.rnn_tensor_ids):
                rnn.weight_ih_l0.copy_(load_dorado_tensor(mdir / f"{tid}.rnn.weight_ih_l0.tensor"))
                rnn.weight_hh_l0.copy_(load_dorado_tensor(mdir / f"{tid}.rnn.weight_hh_l0.tensor"))
                if rnn.bias:
                    rnn.bias_ih_l0.copy_(load_dorado_tensor(mdir / f"{tid}.rnn.bias_ih_l0.tensor"))
                    rnn.bias_hh_l0.copy_(load_dorado_tensor(mdir / f"{tid}.rnn.bias_hh_l0.tensor"))

            if self.bottleneck is not None and self.bottleneck_tensor_id is not None:
                tid = self.bottleneck_tensor_id
                self.bottleneck.weight.copy_(load_dorado_tensor(mdir / f"{tid}.linear.weight.tensor"))
                bias_p = mdir / f"{tid}.linear.bias.tensor"
                if self.bottleneck.bias is not None and bias_p.exists():
                    self.bottleneck.bias.copy_(load_dorado_tensor(bias_p))

            assert self.crf_linear is not None
            self.crf_linear.weight.copy_(
                load_dorado_tensor(mdir / f"{self.crf_tensor_id}.linear.weight.tensor")
            )
            crf_bias_p = mdir / f"{self.crf_tensor_id}.linear.bias.tensor"
            if self.crf_linear.bias is not None and crf_bias_p.exists():
                self.crf_linear.bias.copy_(load_dorado_tensor(crf_bias_p))

    def forward_stem(self, x: torch.Tensor) -> torch.Tensor:
        """Run the 3-layer convolutional front-end stem.

        Parameters
        ----------
        x:
            Normalized signal tensor of shape ``(B, 1, L)``.

        Returns
        -------
        torch.Tensor
            Stem feature map of shape ``(B, C_stem, L // total_stride)``.
        """
        h = x
        for conv, clamp_range in zip(self.convs, self.conv_clamps):
            h = F.silu(conv(h))
            if clamp_range is not None:
                h = torch.clamp(h, min=clamp_range[0], max=clamp_range[1])
        return h

    def forward_backbone_and_crf(self, stem_feats: torch.Tensor) -> torch.Tensor:
        """Run the 5-layer alternating-direction LSTM stack and LinearCRF head.

        Parameters
        ----------
        stem_feats:
            Tensor of shape ``(B, C_stem, T)`` from ``forward_stem``.

        Returns
        -------
        torch.Tensor
            Clamped CRF transition scores of shape ``(T, B, n_base^(state_len + 1))``.
        """
        # Permute (B, C, T) -> (T, B, C)
        h = stem_feats.permute(2, 0, 1).contiguous()
        for rnn, is_rev in zip(self.rnns, self.rnn_reverse):
            if is_rev:
                h_rev = torch.flip(h, dims=[0])
                out, _ = rnn(h_rev)
                h = torch.flip(out, dims=[0])
            else:
                h, _ = rnn(h)
        if self.bottleneck is not None:
            h = torch.tanh(self.bottleneck(h))
        assert self.crf_linear is not None
        scores = self.crf_linear(h)
        lo, hi = self.spec.crf_clamp
        return torch.clamp(scores, min=lo, max=hi)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(stem_feats, crf_scores)`` for input ``(B, 1, L)``."""
        stem = self.forward_stem(x)
        scores = self.forward_backbone_and_crf(stem)
        return stem, scores

    def export_dorado_dir(
        self,
        output_dir: str | Path,
        *,
        override_conv_strides: tuple[int, ...] | None = None,
    ) -> Path:
        """Export current PyTorch weights into a native C++ Dorado model directory."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        src_cfg = self.spec.model_dir / "config.toml"
        dst_cfg = out_dir / "config.toml"
        if override_conv_strides is None:
            shutil.copy2(src_cfg, dst_cfg)
        else:
            # Update stride lines in config.toml in order of convolution sublayers
            lines = src_cfg.read_text(encoding="utf-8").splitlines()
            conv_seen = 0
            new_lines: list[str] = []
            for ln in lines:
                if ln.strip().startswith("stride =") and conv_seen < len(override_conv_strides):
                    new_lines.append(f"stride = {int(override_conv_strides[conv_seen])}")
                    conv_seen += 1
                else:
                    new_lines.append(ln)
            dst_cfg.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        for conv, tid in zip(self.convs, self.conv_tensor_ids):
            save_dorado_tensor(conv.weight, out_dir / f"{tid}.conv.weight.tensor")
            if conv.bias is not None:
                save_dorado_tensor(conv.bias, out_dir / f"{tid}.conv.bias.tensor")

        for rnn, tid in zip(self.rnns, self.rnn_tensor_ids):
            save_dorado_tensor(rnn.weight_ih_l0, out_dir / f"{tid}.rnn.weight_ih_l0.tensor")
            save_dorado_tensor(rnn.weight_hh_l0, out_dir / f"{tid}.rnn.weight_hh_l0.tensor")
            if rnn.bias:
                save_dorado_tensor(rnn.bias_ih_l0, out_dir / f"{tid}.rnn.bias_ih_l0.tensor")
                save_dorado_tensor(rnn.bias_hh_l0, out_dir / f"{tid}.rnn.bias_hh_l0.tensor")

        if self.bottleneck is not None and self.bottleneck_tensor_id is not None:
            tid = self.bottleneck_tensor_id
            save_dorado_tensor(self.bottleneck.weight, out_dir / f"{tid}.linear.weight.tensor")
            if self.bottleneck.bias is not None:
                save_dorado_tensor(self.bottleneck.bias, out_dir / f"{tid}.linear.bias.tensor")

        assert self.crf_linear is not None
        save_dorado_tensor(self.crf_linear.weight, out_dir / f"{self.crf_tensor_id}.linear.weight.tensor")
        if self.crf_linear.bias is not None:
            save_dorado_tensor(self.crf_linear.bias, out_dir / f"{self.crf_tensor_id}.linear.bias.tensor")

        return out_dir

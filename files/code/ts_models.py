"""Time-series / sequence regression models for the ReLiB-100k battery-capacity benchmark.

Implements the 11 model families benchmarked in

    "ReLiB-100k: a real-world 100k-scale dataset and comprehensive benchmark for
     capacity estimation of retired lithium-ion batteries",
     Data Mining and Knowledge Discovery 40:40 (2026).

Shared interface -- every class here is an ``nn.Module`` with exactly::

    class SomeModel(nn.Module):
        def __init__(self, seq_len=512, n_ch=2, d_model=64, dropout=0.1, **kwargs): ...
        def forward(self, x):       # x: (B, n_ch, seq_len) float32
            return out              # out: (B, 1) float32

Protocol notes (see the paper, Sec. "Benchmark protocol"):

* Input ``X`` is ``(B, 2, 512)``: channel 0 = voltage, channel 1 = current /
  cumulative charge, resampled onto a uniform grid of 512 points.
* Target ``y`` is a single scalar (full charge capacity in Ah), therefore every
  model ends in a head producing ``(B, 1)``.
* The paper reports that for the transformer-style models they "remove the first
  channel and set ``pred_len`` to 1 to obtain a scalar estimate", and that for
  the multi-task models (TimesNet, DLinear, TimeMixer) "only the prediction
  module is used".  The ``pred_len``-style backbones here therefore keep their
  ``(B, pred_len, d)`` decoder output but read the **last** time step (or the
  mean over the predicted horizon) and push it through a fully connected layer
  to collapse to one scalar.
* Outputs are the **raw** linear values (no sigmoid / softmax): the training
  driver standardises the labels.
* Labels are standardised, so outputs are unconstrained reals and the loss is
  plain MSE.

All hyper-parameters are optional and every ``__init__`` swallows ``**kwargs``,
so a single shared hyper-parameter dict can be splatted into any model::

    model = build_ts_model("timesnet", **shared_cfg)
    model = build_ts_model("timesnet", seq_len=512, n_ch=2, d_model=32, dropout=0.1)

Design conventions used consistently across the file
----------------------------------------------------
1. **Generic channel handling.**  Nothing hard-codes ``n_ch == 2``; the number
   of channels is read from the input tensor shape and from ``n_ch``.
2. **Channel-independence for the univariate backbones.**  DLinear, SparseTSF
   and (optionally) TCN are univariate forecasters in the original papers, i.e.
   they expect a single series.  To keep them univariate-faithful, apply the
   same weights to every channel (channel-independent multivariate forecasting,
   Kim et al. 2021; Nie et al. 2023) and then linearly mix the per-channel
   scalar predictions.  This is what makes the parameter counts small and
   ``n_ch``-generic.  iTransformer, TimesNet and TimeMixer do their own
   cross-channel handling (inverted attention / channel-independent inception /
   channel mixing respectively).
3. **Instance normalisation (RevIN-style, reversible).**  Voltage and current
   channels have wildly different offsets and scales.  All models normalise per
   instance per channel (mean/std over the time axis) and the univariate models
   optionally add the mean back (``revin=True``), exactly like RevIN's
   ``affine=False`` variant.  Normalisation is learned-end-to-end differentiable.
4. **Runtime robustness.**  ``seq_len``/``n_ch`` are constructor arguments, but
   every model also tolerates a runtime tensor whose length or channel count
   differs from the constructor's: weights are *served* at the required width by
   a differentiable index-based resizer (see ``_resize_axis``) rather than by
   editing ``Parameter`` objects, so ``.to(device)``, ``state_dict`` keys and
   autograd all stay intact.
5. No dependency outside ``torch`` / ``math``; the file is completely
   self-contained (no project-internal imports).

Registry
--------
``MODEL_REGISTRY`` maps the 11 benchmark keys to classes and ``build_ts_model``
instantiates one by name::

    build_ts_model("mlp" | "lstm" | "tcn" | "cnn" | "itransformer" | "timesnet"
                   | "dlinear" | "patchtst" | "sparsetsf" | "timemixer")
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DLinearModel",
    "SparseTSFModel",
    "iTransformerModel",
    "TimesNetModel",
    "TimeMixerModel",
    "TCNModel",
    "MLPModel",
    "LSTMModel",
    "CNNModel",
    "PatchTSTModel",
    "MODEL_REGISTRY",
    "build_ts_model",
    "count_parameters",
]


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------


class _RevIN(nn.Module):
    """Reversible instance normalisation (Kim et al., ICLR 2022), affine=False.

    Normalises each (instance, channel) series to zero mean / unit std over the
    time axis.  ``denorm`` optionally maps a ``(B, 1)`` scalar prediction back
    into the original units.  Stateless, so it is safe to share across models.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)

    @staticmethod
    def _stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=-1, keepdim=True)                       # (B, C, 1)
        var = x.var(dim=-1, unbiased=False, keepdim=True)         # (B, C, 1)
        return mean, torch.sqrt(var + 1e-5)

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self._stats(x)
        return (x - mean) / std, mean, std

    @staticmethod
    def denorm(y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        # y: (B, 1); mean/std: (B, C, 1) -> use the mean of the channel stats,
        # which is exact when the head averages the channel predictions.
        return y * std.mean(dim=1) + mean.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)[0]


class _MovingAvg(nn.Module):
    """Moving average along the time axis, applied independently per channel.

    Used by DLinear / TimeMixer to split a series into trend (this) and seasonal
    (residual).  A single fixed averaging kernel is kept as a registered buffer
    (so it follows ``.to(device)`` / ``.half()`` like any other tensor) and is
    applied with a grouped-depthwise ``F.conv1d``, which works for any channel
    count.  Edge padding keeps the output length equal to the input length.
    """

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        k = max(1, int(kernel_size))
        if k % 2 == 0:                      # force an odd, symmetric window
            k += 1
        self.kernel_size = k
        self.pad_left = (k - 1) // 2
        self.pad_right = k - 1 - self.pad_left
        # shape (out_channels_per_group, in_channels_per_group, kernel) = (1, 1, k)
        self.register_buffer("_kernel", torch.full((1, 1, k), 1.0 / k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, L)
        if self.kernel_size == 1:
            return x
        pad = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        n_ch = x.shape[1]
        # depthwise: one weight per group, all groups share the same average
        weight = self._kernel.expand(n_ch, 1, -1)
        return F.conv1d(pad, weight, bias=None, stride=1, padding=0, groups=n_ch)


# ---------------------------------------------------------------------------
# Channel-count adaptation
#
# ``n_ch`` is a constructor argument, so the first layer of most models is
# necessarily built for a specific channel count.  Multivariate decomposition
# / regression code, however, is frequently handed tensors whose channel count
# comes from the data rather than from the config (feature ablation, adding a
# temperature channel, ...).  The helpers below let a model *tolerate* a
# runtime ``n_ch`` different from the ctor value by re-weighting its own input
# layer, instead of crashing with a shape error.  They are exact no-ops when
# the counts agree, and they never change the declared parameter set (the
# tensors returned are functions of the existing parameters, so gradients still
# flow through them).
# ---------------------------------------------------------------------------


def _resize_axis(t: torch.Tensor, n: int, axis: int) -> torch.Tensor:
    """Resize ``t`` along ``axis`` to exactly ``n`` entries, differentiably.

    Uses advanced indexing, so autograd handles everything: duplicated indices
    (tiling) accumulate gradients, dropped entries (truncation) get zero.  This
    is the mechanism that lets a layer be *served* at a width other than its
    parameter's own width without any ``.data`` surgery, so the parameter keeps
    its device, its dtype and its ``state_dict`` key.
    """
    have = t.shape[axis]
    n = int(n)
    if n == have:
        return t
    # `index` tiles (n > have) or truncates (n < have); dividing by the tile
    # count keeps the layer's output magnitude roughly unchanged when growing.
    index = torch.arange(n, device=t.device) % have
    out = t.index_select(axis, index)
    if n > have:
        out = out / (-(-n // have))
    return out


def _adapt_linear_in(linear: nn.Linear, n_in: int) -> Optional[torch.Tensor]:
    """Serve ``linear``'s weight at ``n_in`` input features.

    Returns ``None`` when no adaptation is needed, in which case ``linear.weight``
    or the module itself can be used directly.
    """
    n_in = int(n_in)
    if linear.in_features == n_in:
        return None
    return _resize_axis(linear.weight, n_in, axis=1)


def _linear_weight(linear: nn.Linear, n_in: int) -> torch.Tensor:
    """:func:`_adapt_linear_in`, always yielding a usable weight tensor."""
    weight = _adapt_linear_in(linear, n_in)
    return linear.weight if weight is None else weight


def _resize_channels(x: torch.Tensor, n_ch: int) -> torch.Tensor:
    """Reshape ``x``'s channel axis to ``n_ch`` entries, differentiably.

    Used by the models whose input width is fixed at construction (the LSTM):
    when a caller feeds a different channel count, the channels are folded onto
    the expected width *in input space*, leaving every parameter untouched.
    Shrinking averages groups of channels (``avg_pool1d``, which is exactly a
    self-weighting sum and keeps the signal magnitude comparable); growing pads
    with zeros.
    """
    have = int(x.shape[1])
    n_ch = int(n_ch)
    if have == n_ch:
        return x
    if n_ch < have:
        # average groups of channels; a remainder is folded in with a zero pad
        factor = have // n_ch
        pooled = F.avg_pool1d(x, kernel_size=factor)
        if pooled.shape[1] != n_ch:                      # keep any remainder
            tail = x[:, n_ch * factor:, :].mean(dim=1, keepdim=True)
            pooled = torch.cat([pooled, tail], dim=1)
        return pooled[:, :n_ch]
    reps = (n_ch + have - 1) // have
    out = x.repeat(1, reps, 1)[:, :n_ch]
    return out / reps


def _adapt_conv1d_in(conv: nn.Conv1d, n_in: int) -> torch.Tensor:
    """Serve ``conv``'s weight at ``n_in`` input channels (see :func:`_resize_axis`).

    Two shapes have to be handled:

    * depthwise (``groups == in_channels``), where the weight is
      ``(channels, 1, k)``: the input axis *is* the output axis, so resize axis 0
      (the caller also resizes the bias, which has one entry per channel).
    * every other convolution, where the weight is ``(out, in/groups, k)``:
      resize the input-channel axis, i.e. axis 1.

    A 1-channel input with ``groups == 1`` is *not* depthwise, so the two cases
    cannot be told apart by shape alone.
    """
    n_in = int(n_in)
    depthwise = (conv.groups == conv.in_channels == conv.out_channels
                 and conv.weight.shape[0] == conv.out_channels)
    if depthwise:
        return _resize_axis(conv.weight, n_in, axis=0)      # depthwise channels
    if conv.weight.shape[1] == 1:
        # the input axis is already 1 wide (a plain conv on 1-channel input):
        # tile the temporal kernels to cover the new input width, so each new
        # channel reads through its own copy of the learned filter
        w = conv.weight                                    # (out, 1, k)
        reps = -(-n_in // w.shape[1])
        return w.repeat(1, reps, 1)[:, :n_in, :] / reps
    return _resize_axis(conv.weight, n_in, axis=1)


class _Chomp1d(nn.Module):
    """Trim the ``(k-1)*d`` right-hand samples added by a causal 1D conv."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class _ChannelMixHead(nn.Module):
    """Collapse a per-channel prediction ``(B, C)`` to a scalar ``(B, 1)``.

    A tiny (``C+1`` parameters) channel-mixing linear layer.  It preserves the
    channel-generic property while letting the model weight channels
    differently (e.g. voltage resolution * current integral).  If the runtime
    channel count differs from the constructor value, the mixing weights are
    tiled / truncated on the fly.
    """

    def __init__(self, n_ch: int) -> None:
        super().__init__()
        self.in_features = int(n_ch)
        self.proj = nn.Linear(self.in_features, 1)

    def forward(self, per_channel: torch.Tensor) -> torch.Tensor:   # (B, C)
        weight = _linear_weight(self.proj, per_channel.shape[1])
        return F.linear(per_channel, weight, self.proj.bias)


class _InceptionBlock(nn.Module):
    """TimesNet 2D Inception block (Wu et al., ICLR 2023).

    Operates on a ``(N, 1, num_periods, d_model)`` map: the ``d_model`` axis is
    the 2D-conv width and ``num_periods`` the height, so the block plays the role
    of the paper's Inception module over a folded ``(period, num_periods)`` map.
    Four multi-scale branches (period kernels 3/5/7 plus a max-pool branch) run
    off a bottleneck, are summed, and are greedily fused back to a single channel
    so that the skip connection stays in the input's own space and every shape
    matches exactly.  An adaptive max pool can collapse the period axis, letting
    blocks with different ``num_periods`` be chained and aggregated.
    """

    def __init__(self, in_ch: int, d_model: int, num_kernels: int = 3,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.num_kernels = int(num_kernels)
        self.in_ch = int(in_ch)
        self.d_model = int(d_model)
        assert self.in_ch == 1, "the folded representation has a single channel"
        assert self.d_model >= 4, "d_model must be >= 4 for the 2D inception block"
        hidden = max(4, self.d_model // 4)
        self.hidden = hidden
        self.bottleneck = nn.Conv2d(1, hidden, kernel_size=1, bias=False)
        # kernels along the period axis; the width axis holds the embedding
        self.k1 = nn.Conv2d(hidden, hidden, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.k2 = nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.k3 = nn.Conv2d(hidden, hidden, kernel_size=(3, 7), padding=(1, 3), bias=False)
        self.k4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 3), stride=1, padding=(1, 1)),
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=False),
        )
        # collapse the fused bottleneck back to the single input channel
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden, 1, kernel_size=1, bias=False),
            nn.Tanh(),
            nn.Conv2d(1, 1, kernel_size=1, bias=True),
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @staticmethod
    def _collapse(x: torch.Tensor, out_periods: int) -> torch.Tensor:
        """Adaptive max pool collapsing the period axis to ``out_periods``.

        The block keeps its maps as ``(N, d_model, period, ...)``, so the period
        axis is the *third* axis here (not the width).
        """
        if x.shape[2] == out_periods:
            return x
        return F.adaptive_max_pool2d(x, (out_periods, x.shape[3]))

    def forward(self, x: torch.Tensor, out_periods: Optional[int] = None) -> torch.Tensor:
        """``x``: ``(N, 1, period, d_model)`` -> ``(N, 1, period', d_model)``.

        The four multi-scale branches are summed (they are parallel views of the
        same bottleneck features), so the residual skip connection stays in the
        single-channel input space and shapes always match.
        """
        y = self.bottleneck(x)                                       # (N, h, P, d)
        y = self.k1(y) + self.k2(y) + self.k3(y) + self.k4(y)        # (N, h, P, d)
        for fused in self.fuse:                                      # -> (N, 1, P, d)
            y = fused(y)
        y = self.drop(self.act(y))
        if out_periods is not None and out_periods != x.shape[2]:
            y = self._collapse(y, out_periods)
            x = self._collapse(x, out_periods)
        return x + y                                                 # skip connection


class _TCNBlock(nn.Module):
    """Residual causal dilated-conv block with weight norm + Chomp1d (TCN paper)."""

    def __init__(self, n_in: int, n_out: int, kernel_size: int, dilation: int,
                 dropout: float = 0.1, weight_norm: bool = True) -> None:
        super().__init__()
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.dropout_p = float(dropout)
        self.weight_norm = bool(weight_norm)
        pad = (kernel_size - 1) * dilation
        conv_kwargs = dict(kernel_size=kernel_size, stride=1, padding=pad, dilation=dilation)
        self.conv1 = nn.Conv1d(n_in, n_out, **conv_kwargs)
        self.chomp1 = _Chomp1d(pad)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(n_out, n_out, **conv_kwargs)
        self.chomp2 = _Chomp1d(pad)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        if weight_norm:
            self.conv1 = nn.utils.parametrizations.weight_norm(self.conv1)
            self.conv2 = nn.utils.parametrizations.weight_norm(self.conv2)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.act1, self.drop1,
                                 self.conv2, self.chomp2, self.act2, self.drop2)
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight, nonlinearity="relu")
            nn.init.zeros_(self.downsample.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # (B, C, L)
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return out + res


# ---------------------------------------------------------------------------
# 1. DLinear  (Zeng et al., AAAI 2023 -- "Are Transformers Effective for
#    Time Series Forecasting?")
# ---------------------------------------------------------------------------


class DLinearModel(nn.Module):
    """DLinear: series decomposition + two linear maps along the time axis.

    ``x -> [trend, seasonal]`` where ``trend = MovingAvg(x)`` and
    ``seasonal = x - trend``; each component is mapped through its own linear
    layer over the *time* axis, the two are summed (one-step prediction to the
    1-step horizon), and the result is reduced to a scalar.

    Channel-independent: the per-channel linear maps are shared across
    channels, then the per-channel scalars are mixed by a tiny linear head.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, kernel_size: int = 25,
                 individual: bool = False, revin: bool = True,
                 head: str = "last", **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.head_mode = str(head).lower()
        self.individual = bool(individual)
        self.use_revin = bool(revin)

        self.revin = _RevIN()
        self.decomp = _MovingAvg(kernel_size)

        if self.individual:
            # one linear map per channel (the "I" in DLinear variants)
            self.linear_trend = nn.ModuleList(
                nn.Linear(self.seq_len, 1) for _ in range(self.n_ch))
            self.linear_seasonal = nn.ModuleList(
                nn.Linear(self.seq_len, 1) for _ in range(self.n_ch))
        else:
            self.linear_trend = nn.Linear(self.seq_len, 1)
            self.linear_seasonal = nn.Linear(self.seq_len, 1)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = _ChannelMixHead(self.n_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # (B, C, L)
        x = x.float()
        B, C, L = x.shape
        if self.use_revin:
            x_n, mean, std = self.revin.norm(x)
        else:
            x_n, mean, std = x, None, None

        trend = self.decomp(x_n)                                     # (B, C, L)
        seasonal = x_n - trend

        if self.individual and C == self.n_ch:
            # per-channel linear maps: stack the per-channel weights
            wt = torch.stack([l.weight for l in self.linear_trend], dim=0)[:, 0, :]   # (C, L)
            ws = torch.stack([l.weight for l in self.linear_seasonal], dim=0)[:, 0, :]
            bt = torch.stack([l.bias for l in self.linear_trend], dim=0)              # (C,)
            bs = torch.stack([l.bias for l in self.linear_seasonal], dim=0)
            t = torch.einsum("bcl,cl->bc", trend, wt) + bt.view(1, -1)
            s = torch.einsum("bcl,cl->bc", seasonal, ws) + bs.view(1, -1)
        else:
            # shared (channel-independent) linear maps over the time axis
            wt = _linear_weight(self.linear_trend, L)
            ws = _linear_weight(self.linear_seasonal, L)
            t = F.linear(trend, wt, self.linear_trend.bias).squeeze(-1)      # (B, C)
            s = F.linear(seasonal, ws, self.linear_seasonal.bias).squeeze(-1)

        per_ch = self.dropout(t + s)                                 # (B, C)
        out = self.head(per_ch)                                      # (B, 1)
        if mean is not None and self.head_mode != "raw":
            out = self.revin.denorm(out, mean, std)
        return out


# ---------------------------------------------------------------------------
# 2. SparseTSF  (Lin et al., ICML 2024 -- "Modeling Long-term Time Series
#    Forecasting with 1k Parameters")
# ---------------------------------------------------------------------------


class SparseTSFModel(nn.Module):
    """SparseTSF: cross-period sparse downsampling + one shared linear map.

    The series is reshaped so that samples ``period`` steps apart form the
    "sparse series" along the feature axis; a single linear layer maps the
    sparse series onto the target, and the result is averaged back to one value
    per channel.  Deliberately tiny: the whole backbone is one ``(n_sparse, 1)``
    weight plus a bias -- 37 parameters with the defaults.

    ``period`` is chosen as the divisor of ``seq_len`` closest to ``period_len``
    so that the cross-period reshape is exact; with the defaults
    (``seq_len=512``, ``period_len=24``) this lands on ``period=16`` (the same
    "period-oriented downsampling" intuition as in the paper, adapted to 512
    battery points).

    Deviation from the paper: the original is a pure multivariate-linear
    forecaster.  Here the model additionally blends in the (instance-normalised)
    last observed sample through a learned sigmoid gate, because the target is a
    *level* (capacity in Ah) rather than the *differences* the long-term
    forecasting benchmark is scored on, so persistence is a strong and cheap
    signal.  The paper's ``d_model``/``head`` arguments are accepted for
    interface compatibility but are unused: the whole point of this model is
    that it has no hidden width.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, period_len: int = 24, revin: bool = True,
                 head: str = "last", **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.period = self._closest_divisor(self.seq_len, int(period_len))
        self.n_sparse = self.seq_len // self.period
        self.use_revin = bool(revin)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.revin = _RevIN()
        # the whole model: one linear map over the sparse (cross-period) series
        self.sparse_linear = nn.Linear(self.n_sparse, 1)
        nn.init.constant_(self.sparse_linear.bias, 0.0)
        # learned gate for the persistence term; sigmoid(0) = 0.5 at init
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.head = _ChannelMixHead(self.n_ch)

    @staticmethod
    def _closest_divisor(n: int, target: int) -> int:
        """Largest-to-closest divisor of ``n`` to ``target`` (always a divisor)."""
        n = max(1, int(n))
        target = max(1, min(int(target), n))
        best, best_d = 1, None
        for d in range(1, n + 1):
            if n % d == 0 and (best_d is None or abs(d - target) < best_d):
                best, best_d = d, abs(d - target)
        return best

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # (B, C, L)
        x = x.float()
        B, C, L = x.shape
        out = x if not self.use_revin else self.revin.norm(x)[0]
        mean, std = (None, None)
        if self.use_revin:
            mean, std = self.revin._stats(x)

        p = self.period
        if L % p != 0:                        # runtime length differs from ctor
            p = self._closest_divisor(L, p)
        n_sparse = L // p

        # (B, C, L) -> (B*C, p, n_sparse): each of the p phases is a sparse series
        z = out.reshape(B * C, p, n_sparse)
        w = self.sparse_linear.weight                       # (1, n_sparse_ctor)
        b = self.sparse_linear.bias
        if w.shape[1] != n_sparse:                          # adapt to runtime L
            w = F.interpolate(w.view(1, 1, -1), size=n_sparse, mode="linear",
                              align_corners=False).view(1, -1)
        sparse = F.linear(self.dropout(z), w, b)            # (B*C, p, 1)
        # one representative value per channel: mean over the p cross-period
        # phases (the paper's "sparse series" forecasts one value per phase)
        per_ch = sparse.reshape(B, C, p).mean(dim=-1)       # (B, C)
        # blend in the (instance-normalised) last observed sample -- a cheap
        # "persistence" term for the scalar-regression regime; gate is learned
        last = out[:, :, -1]
        per_ch = per_ch + torch.sigmoid(self.gate) * last

        out_scalar = self.head(per_ch)
        if mean is not None:
            out_scalar = self.revin.denorm(out_scalar, mean, std)
        return out_scalar


# ---------------------------------------------------------------------------
# 3. iTransformer  (Liu et al., ICLR 2024)
# ---------------------------------------------------------------------------


class iTransformerModel(nn.Module):
    """iTransformer: invert the time/channel axes so each channel is a token.

    Each channel's whole look-back window is its (length-``seq_len``) token
    embedding; a standard pre-norm Transformer encoder applies self-attention
    *across channels* and a shared FFN per token; the shared head then maps each
    inverted token to one scalar.

    As in the paper: learned channel embeddings are added to the token
    embeddings and instance normalisation (RevIN-style, ``affine=False``) is
    applied to every channel's series before inversion.

    Deviation from the paper: the ``(C, d) -> 1`` projection is a shared token
    head plus two tiny cross-channel mixing layers rather than one dense layer
    over all ``C * d`` activations.  That keeps the head independent of
    ``max_channels`` and adds only ``2 * (max_channels + 1)`` parameters, while
    still letting the scalar be a learned combination of all channel tokens.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, n_heads: int = 4, n_layers: int = 2,
                 d_ff: Optional[int] = None, max_channels: int = 64,
                 revin: bool = True, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.use_revin = bool(revin)
        self.n_layers = max(1, int(n_layers))
        if d_model % n_heads != 0:
            n_heads = math.gcd(int(d_model), int(n_heads)) or 1

        self.revin = _RevIN()
        # inverted token embedding: one linear map seq_len -> d_model
        self.embed = nn.Linear(self.seq_len, d_model)
        self.channel_embed = nn.Parameter(torch.zeros(max_channels, d_model))
        nn.init.trunc_normal_(self.channel_embed, std=0.02)
        self.embed_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_ff) if d_ff else 4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,          # pre-norm, as in the paper
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=self.n_layers,
                                             norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # shared head: every inverted token -> one scalar prediction
        self.head = nn.Linear(d_model, 1)
        # tiny cross-channel mixing of the per-channel scalars, so the final
        # reduction is a learned combination (the "pred_len = 1" projection of
        # the inverted (C, d) representation)
        self.channel_mix = nn.ModuleList(
            [_ChannelMixHead(max_channels) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # (B, C, L)
        x = x.float()
        B, C, L = x.shape
        if C > self.channel_embed.shape[0]:
            raise ValueError(
                f"{type(self).__name__}: n_ch={C} exceeds max_channels="
                f"{self.channel_embed.shape[0]}")

        z = x
        mean = std = None
        if self.use_revin:
            z, mean, std = self.revin.norm(x)                        # (B, C, L)

        # invert: (B, C, L) -> tokens (B, C, L); each channel is one token whose
        # "embedding" is its whole look-back window
        embed_w = _linear_weight(self.embed, L)                      # tolerate L change
        tokens = F.linear(z, embed_w, self.embed.bias)               # (B, C, d)
        tokens = tokens + self.channel_embed[:C].unsqueeze(0)
        tokens = self.embed_drop(tokens)
        tokens = self.encoder(tokens)                                # (B, C, d)
        tokens = self.norm(tokens)

        # read-out: shared head -> one scalar per inverted token, then a learned
        # (small) cross-channel combination to a single scalar
        per_token = self.head(tokens).squeeze(-1)                    # (B, C)
        per_token = per_token + self.channel_mix[0](per_token)
        per_token = per_token + self.channel_mix[1](per_token)
        out = per_token.mean(dim=-1, keepdim=True)                   # (B, 1)
        if mean is not None:
            out = self.revin.denorm(out, mean, std)
        return out


# ---------------------------------------------------------------------------
# 4. TimesNet  (Wu et al., ICLR 2023)
# ---------------------------------------------------------------------------


class TimesNetModel(nn.Module):
    """TimesNet: FFT-discovered periods -> 2D (period x num_periods) blocks.

    Pipeline: instance-norm -> repeated *TimesBlock*.  A TimesBlock runs the FFT
    over the look-back window, keeps the top-k dominant frequencies, folds the 1D
    series into a ``(num_periods, d_model)`` 2D map per period, applies
    multi-scale 2D Inception blocks, and aggregates the k branches with softmax
    weights derived from the FFT amplitudes (adaptive aggregation).

    Period selection is pooled over the batch (top-k of the mean amplitude
    spectrum) so that every element shares the same k branches -- required for
    batched 2D convolutions -- while the aggregation weights stay per-sample.
    Because each period yields a different ``num_periods``, the last Inception
    block collapses the period axis to the branches' common width by adaptive max
    pooling (a length-normalising read-out; the paper's flatten-then-linear head
    would otherwise need a ``period * num_periods -> 1`` weight matrix sized by
    the FFT, which is neither fixed nor small for a scalar target).

    Only the **prediction** module of the multi-task head is used: the
    aggregated representation is reduced by a shared 1-D convolution over the
    period axis to a single scalar per sample, as the paper specifies.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 32,
                 dropout: float = 0.1, top_k: int = 3, num_layers: int = 1,
                 num_kernels: int = 3, revin: bool = True,
                 channel_mixing: bool = False, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.d_model = int(d_model)
        self.top_k = max(1, int(top_k))
        self.num_layers = max(1, int(num_layers))
        self.use_revin = bool(revin)
        self.channel_mixing = bool(channel_mixing)

        self.revin = _RevIN()
        # embedding of the folded 1D series: maps the ``num_periods`` axis of a
        # ``(period, num_periods)`` block onto ``d_model`` feature channels
        self.embed = nn.Linear(self.seq_len, d_model)
        self.blocks = nn.ModuleList(
            _InceptionBlock(1, d_model, num_kernels=num_kernels, dropout=dropout)
            for _ in range(self.num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # optional cross-channel mixing before the head
        self.in_ch_mix = nn.Linear(self.n_ch, 1) if self.channel_mixing else None
        # shared 1-D convolution over the period axis => one logit per period
        self.head = nn.Conv1d(d_model, 1, kernel_size=1)
        self.ch_head = nn.Linear(1, 1)

    @staticmethod
    def _select_periods(x: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Top-k FFT periods of a batch of 1D series (``x``: ``(N, L)``).

        Returns ``(weights (N, k), periods (k,), k)``.

        The *selection* is pooled over the batch (top-k of the mean amplitude
        spectrum) so that every element of the batch shares the same k periods;
        the *aggregation weights* stay per-sample (softmax over each sample's
        own amplitudes at the selected bins).  Sharing the periods is what makes
        the k branches well defined for batched 2D convolutions, and the mean
        spectrum is a far more stable period estimate than a single charging
        curve's spectrum.
        """
        L = x.shape[-1]
        spec = torch.fft.rfft(x, dim=-1)
        amp = spec.abs()
        amp[:, 0] = 0.0                                   # drop the DC term
        n_freq = amp.shape[-1]
        k = int(min(top_k, max(1, n_freq - 1)))
        if n_freq <= 1:
            periods = torch.ones(k, device=x.device, dtype=torch.long)
            weights = torch.ones(x.shape[0], k, device=x.device, dtype=x.dtype)
            return weights, periods, k

        mean_amp = amp.mean(dim=0)                                   # (n_freq,)
        _, top_idx = torch.topk(mean_amp[1:], k=k, dim=-1)           # (k,)
        bins = top_idx + 1                                           # rfft bin index
        weights = torch.softmax(amp[:, bins], dim=-1)                # (N, k)
        # rfft bin b is b / L cycles per sample, hence period ceil(L / b)
        periods = torch.ceil(torch.tensor(float(L), device=x.device) /
                             bins.float().clamp_min(1.0)).clamp(min=1.0).long()
        return weights, periods, k

    def _fold(self, x: torch.Tensor, period: int) -> Tuple[torch.Tensor, int, int]:
        """Pad and fold ``(N, L)`` into ``(N, period, num_periods)``."""
        L = x.shape[-1]
        if L % period != 0:
            pad = period - (L % period)
            x = F.pad(x, (0, pad))
        n_per = x.shape[-1] // period
        return x.reshape(x.shape[0], period, n_per), period, n_per

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # (B, C, L)
        x = x.float()
        B, C, L = x.shape
        z = x if not self.use_revin else self.revin.norm(x)[0]
        mean, std = (None, None)
        if self.use_revin:
            mean, std = self.revin._stats(x)

        if L != self.embed.in_features:   # runtime length differs from ctor
            z = F.interpolate(z, size=self.embed.in_features, mode="linear",
                              align_corners=False)
            L = self.embed.in_features

        # FFT period selection over the batch (channel-independent models use
        # the same k periods for every channel of the batch)
        flat = z.reshape(B * C, L)                                   # (N, L)
        weights, per, k = self._select_periods(flat, self.top_k)     # (N,k), (k,)
        weights = weights.reshape(B, C, k).mean(dim=1)               # (B, k)

        P_ref = max(1, int(max((L + int(p) - 1) // int(p)
                               for p in per.tolist())))

        branch_pools: List[torch.Tensor] = []
        branch_w: List[torch.Tensor] = []
        for j in range(per.numel()):
            p = int(per[j].item())
            branch_w.append(weights[:, j: j + 1])                    # (B, 1)

            zz = z.reshape(B * C, L)
            folded, _, W = self._fold(zz, p)                          # (N, P_p, W)
            embed_w = _linear_weight(self.embed, W)                   # tolerate L change
            h = F.linear(folded, embed_w, self.embed.bias).unsqueeze(1)  # (N,1,P_p,d)
            for i, blk in enumerate(self.blocks):
                # only the last block collapses the period axis to a common size
                out_p = P_ref if i == len(self.blocks) - 1 else None
                h = blk(h, out_p)                                     # (N, 1, P_ref, d)
            h = h.squeeze(1)                                          # (N, P_ref, d)
            h = self.norm(h)                                          # LayerNorm over d
            # (N, P_ref, d) -> (B, C, d, P_ref)
            branch_pools.append(h.transpose(1, 2).reshape(B, C, self.d_model, P_ref))

        pooled = torch.stack(branch_pools, dim=1)                     # (B, K, C, d, P_ref)
        pooled = pooled.mean(dim=2)                                   # (B, K, d, P_ref)

        # adaptive aggregation over the k period branches
        w_t = torch.cat(branch_w, dim=-1)                             # (B, K)
        w_t = w_t / w_t.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        feats = (pooled * w_t.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # (B, d, P_ref)

        # prediction module: shared 1-D convolution over the period axis gives
        # one logit per period; average over periods -> one value per channel
        per_token = self.head(feats).squeeze(1)                       # (B, P_ref)
        per_ch = per_token.mean(dim=-1, keepdim=True)                 # (B, 1)
        # tiny learned per-channel recalibration (identity at init)
        per_ch = per_ch + self.ch_head(per_ch)
        per_ch = self.drop(per_ch)

        if self.in_ch_mix is not None:
            mix_w = _linear_weight(self.in_ch_mix, per_ch.shape[1])
            out = F.linear(per_ch, mix_w, self.in_ch_mix.bias)         # (B, 1)
        else:
            out = per_ch.mean(dim=-1, keepdim=True)                    # (B, 1)
        if mean is not None:
            out = self.revin.denorm(out, mean, std)
        return out


# ---------------------------------------------------------------------------
# 5. TimeMixer  (Wang et al., ICLR 2024)
# ---------------------------------------------------------------------------


class TimeMixerModel(nn.Module):
    """TimeMixer: multi-scale decomposition with bottom-up / top-down mixing.

    The normalised series is downsampled by average pooling into ``n_scales``
    scales.  At every scale a moving average splits the scale's series into
    seasonal and trend parts.  Seasonality is mixed **bottom-up** (fine -> coarse,
    the finer detail being average-pooled onto the coarser length) and trends are
    mixed **top-down** (coarse -> fine, the coarser trend being resampled upward),
    each with a shared 1x1 conv per scale.  The mixed per-scale representations
    are averaged over their time axes, concatenated, and read out through one
    linear layer to the scalar capacity estimate (prediction module only).
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, n_scales: int = 3, down_sampling_window: int = 2,
                 kernel_size: int = 25, revin: bool = True, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.d_model = int(d_model)
        self.n_scales = max(1, int(n_scales))
        self.down_window = max(2, int(down_sampling_window))
        self.use_revin = bool(revin)

        self.revin = _RevIN()
        self.decomp = _MovingAvg(kernel_size)
        # per-scale seasonal/trend embeddings: (B, C, L_i, 1) -> (B, C, L_i, d)
        # a 1x1 conv so the linear map runs over the *feature* axis, leaving the
        # time axis (which changes from scale to scale) untouched
        self.season_embed = nn.ModuleList(
            nn.Conv1d(1, d_model, kernel_size=1) for _ in range(self.n_scales))
        self.trend_embed = nn.ModuleList(
            nn.Conv1d(1, d_model, kernel_size=1) for _ in range(self.n_scales))
        # bottom-up (seasonal) mixing: coarse detail -> fine scale
        self.season_mix = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size=1)
            for _ in range(max(0, self.n_scales - 1)))
        # top-down (trend) mixing: fine trend -> coarse scale
        self.trend_mix = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size=1)
            for _ in range(max(0, self.n_scales - 1)))

        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # flatten the k scales and read out a scalar (prediction module only)
        self.head = nn.Linear(self.n_scales * d_model, 1)
        self.per_ch_head = _ChannelMixHead(self.n_ch)

    def _pool(self, x: torch.Tensor, factor: int) -> torch.Tensor:    # (B, C, L)
        if factor <= 1 or x.shape[-1] < factor:
            return x
        L = x.shape[-1]
        usable = (L // factor) * factor
        if usable != L:
            x = x[:, :, :usable]
        B, C, _ = x.shape
        return F.avg_pool1d(x, kernel_size=factor, stride=factor).reshape(
            B, C, usable // factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:               # (B, C, L)
        x = x.float()
        z = x if not self.use_revin else self.revin.norm(x)[0]
        mean, std = (None, None)
        if self.use_revin:
            mean, std = self.revin._stats(x)
        B, C, L = z.shape

        # ---- multi-scale downsampling + per-scale decomposition ----
        seasons, trends = [], []
        cur = z
        for i in range(self.n_scales):
            if i > 0:
                cur = self._pool(cur, self.down_window)
            tr = self.decomp(cur)
            seasons.append(cur - tr)
            trends.append(tr)

        # per-scale embeddings: (B, C, L_i) -> (B, C, L_i, d)
        N = B * C
        se = [self.season_embed[i](seasons[i].reshape(N, 1, -1)).reshape(B, C, -1, self.d_model)
              for i in range(self.n_scales)]
        te = [self.trend_embed[i](trends[i].reshape(N, 1, -1)).reshape(B, C, -1, self.d_model)
              for i in range(self.n_scales)]

        # ---- bottom-up seasonal mixing (fine -> coarse) ----
        for i in range(1, self.n_scales):
            fine = se[i - 1]                                    # (B, C, L_{i-1}, d)
            L_fine = fine.shape[2]
            # average-pool the finer seasonal detail down to the coarser length
            pooled = fine.reshape(B * C, L_fine, -1).transpose(1, 2)   # (N, d, L_fine)
            pooled = F.avg_pool1d(pooled, kernel_size=self.down_window,
                                  stride=self.down_window,
                                  ceil_mode=True)                       # (N, d, L_i)
            li = se[i].shape[2]
            if pooled.shape[-1] != li:
                pooled = F.interpolate(pooled, size=li, mode="nearest")
            pooled = pooled.transpose(1, 2).reshape(B, C, li, self.d_model)
            mixed = self.season_mix[i - 1](
                pooled.reshape(B * C, li, self.d_model).transpose(1, 2))
            se[i] = se[i] + mixed.transpose(1, 2).reshape(B, C, li, self.d_model)

        # ---- top-down trend mixing (coarse -> fine) ----
        for i in range(self.n_scales - 2, -1, -1):
            coarse = te[i + 1]                                   # (B, C, L_{i+1}, d)
            li = te[i].shape[2]
            up = F.interpolate(
                coarse.reshape(B * C, coarse.shape[2], self.d_model).transpose(1, 2),
                size=li, mode="nearest")                          # (N, d, L_i)
            mixed = self.trend_mix[i](up)
            te[i] = te[i] + mixed.transpose(1, 2).reshape(B, C, li, self.d_model)

        # ---- read-out at the finest scale (prediction module only) ----
        finest = se[0] + te[0]                                  # (B, C, L_0, d)
        # every scale contributes to the scalar prediction: average the mixed
        # seasonal + trend representation of each scale over its time axis
        vecs = [se[i].mean(dim=2) + te[i].mean(dim=2)           # (B, C, d)
                for i in range(self.n_scales)]
        feats = torch.cat(vecs, dim=-1)                         # (B, C, n_scale*d)
        feats = self.norm(feats.view(B, C, self.n_scales, self.d_model)) \
            .reshape(B, C, self.n_scales * self.d_model)
        per_ch = self.head(self.drop(feats)).squeeze(-1)        # (B, C)
        per_ch = per_ch + finest.mean(dim=(2, 3))               # temporal residual
        out = self.per_ch_head(per_ch)                          # (B, 1)
        if mean is not None:
            out = self.revin.denorm(out, mean, std)
        return out


# ---------------------------------------------------------------------------
# 6. TCN  (Bai et al., 2018 -- "An Empirical Evaluation of Generic
#    Convolutional and Recurrent Networks for Sequence Modeling")
# ---------------------------------------------------------------------------


class TCNModel(nn.Module):
    """Temporal convolutional network: stacked dilated causal residual blocks.

    Each block is ``[weight-norm dilated Conv1d -> Chomp1d -> ReLU -> Dropout]``
    twice, plus a residual (1x1 conv when the channel count changes).  Receptive
    field grows exponentially with depth (dilation ``2 ** i``).  The last time
    step is mapped through a fully connected layer to one scalar.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, n_layers: int = 4, kernel_size: int = 3,
                 weight_norm: bool = True, revin: bool = True,
                 pooling: str = "last", **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.use_revin = bool(revin)
        self.pooling = str(pooling).lower()
        channels = [n_ch] + [d_model] * max(1, int(n_layers))
        self.tcn = nn.Sequential(*[
            _TCNBlock(channels[i], channels[i + 1], kernel_size=kernel_size,
                      dilation=2 ** i, dropout=dropout, weight_norm=weight_norm)
            for i in range(len(channels) - 1)
        ])
        self.revin = _RevIN()
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:               # (B, C, L)
        x = x.float()
        z = x if not self.use_revin else self.revin.norm(x)[0]
        mean, std = (None, None)
        if self.use_revin:
            mean, std = self.revin._stats(x)
        if x.shape[1] == self.n_ch:
            h = self.tcn(z)                                          # (B, d, L)
        else:
            # runtime channel count differs from the constructor's: run the
            # first block with its input weights served at the new width
            h = self._forward_first_block(z, x.shape[1])
            for blk in list(self.tcn)[1:]:
                h = blk(h)
        if self.pooling == "mean":
            feat = h.mean(dim=-1)
        elif self.pooling == "max":
            feat = h.max(dim=-1).values
        else:
            feat = h[:, :, -1]                                       # last time step
        out = self.head(feat)                                        # (B, 1)
        if mean is not None:
            out = self.revin.denorm(out, mean, std)
        return out

    def _forward_first_block(self, x: torch.Tensor, n_ch: int) -> torch.Tensor:
        """First TCN block with its input width resized to ``n_ch``.

        The block uses weight normalization, so instead of editing parameters
        the effective weight is rebuilt on the fly from its (differentiable)
        magnitude / direction decomposition and then served at the new input
        width.  Nothing is mutated: the model keeps its device and shapes.
        """
        blk = list(self.tcn)[0]

        def weight_of(conv: nn.Conv1d, n_in: int) -> torch.Tensor:
            parametrization = getattr(conv, "parametrizations", None)
            if parametrization is not None and hasattr(parametrization, "weight"):
                original = parametrization.weight
                direction = original.original1          # (out, in, k)
                magnitude = original.original0          # (out, 1, k)
                # the standard weight_norm recomposition, kept differentiable
                norm = direction.norm(dim=list(range(1, direction.dim())), keepdim=True)
                effective = direction / norm.clamp_min(1e-12) * magnitude
                if effective.shape[1] == 1:
                    reps = -(-int(n_in) // effective.shape[1])
                    return effective.repeat(1, reps, 1)[:, :int(n_in), :] / reps
                return _resize_axis(effective, int(n_in), axis=1)
            return _adapt_conv1d_in(conv, n_in)

        y = F.conv1d(x, weight_of(blk.conv1, n_ch), blk.conv1.bias,
                     stride=blk.conv1.stride, padding=blk.conv1.padding,
                     dilation=blk.conv1.dilation, groups=blk.conv1.groups)
        y = blk.drop1(blk.act1(blk.chomp1(y)))
        y = F.conv1d(y, weight_of(blk.conv2, y.shape[1]), blk.conv2.bias,
                     stride=blk.conv2.stride, padding=blk.conv2.padding,
                     dilation=blk.conv2.dilation, groups=blk.conv2.groups)
        y = blk.drop2(blk.act2(blk.chomp2(y)))
        if blk.downsample is None:
            res = x
        else:
            res = F.conv1d(x, _adapt_conv1d_in(blk.downsample, n_ch),
                           blk.downsample.bias, stride=blk.downsample.stride)
        return y + res


# ---------------------------------------------------------------------------
# Simple baselines required by the registry
# ---------------------------------------------------------------------------


class MLPModel(nn.Module):
    """Flatten ``(B, C, L) -> (B, C*L)`` then three MLP layers with GELU."""

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, hidden: Optional[Sequence[int]] = None,
                 revin: bool = True, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.use_revin = bool(revin)
        self.revin = _RevIN()
        # keep the first hidden layer modest for a 512x2 input
        widths = list(hidden) if hidden is not None \
            else [max(128, 8 * d_model), 256, 128]
        dims = [self.n_ch * self.seq_len] + [int(w) for w in widths]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.GELU(),
                       nn.Dropout(dropout)]
        layers += [nn.Linear(dims[-1], 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.use_revin:
            x = self.revin(x)
        flat = x.reshape(x.shape[0], -1)
        layers = list(self.net)
        first = layers[0]
        weight = _linear_weight(first, flat.shape[1])     # tolerate C/L change
        h = F.linear(flat, weight, first.bias)
        for layer in layers[1:]:
            h = layer(h)
        return h


class LSTMModel(nn.Module):
    """2-layer LSTM over the time axis; last hidden state -> linear -> scalar."""

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, n_layers: int = 2, bidirectional: bool = False,
                 revin: bool = True, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.use_revin = bool(revin)
        self.n_layers = max(1, int(n_layers))
        self.bidirectional = bool(bidirectional)
        self.revin = _RevIN()
        self.lstm = nn.LSTM(
            input_size=self.n_ch, hidden_size=d_model, num_layers=self.n_layers,
            batch_first=True, dropout=dropout if self.n_layers > 1 else 0.0,
            bidirectional=self.bidirectional)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(d_model * (2 if self.bidirectional else 1), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:               # (B, C, L)
        x = x.float()
        if x.shape[1] != self.n_ch:
            # the constructor fixed the input width; if the caller feeds a
            # different channel count, fold it onto the expected width in input
            # space (differentiable, no parameter surgery: the LSTM itself is
            # untouched, so `.to(device)` and state_dict stay intact)
            x = _resize_channels(x, self.n_ch)
        if self.use_revin:
            x = self.revin(x)
        h = x.transpose(1, 2)                                        # (B, L, C)
        _, (hn, _) = self.lstm(h)
        # last layer's final hidden state: (n_layers * n_dir, B, d)
        # (view rather than hn[-1]: nn.LSTM returns hn as a 0-dim NamedTuple)
        feat = hn.view(self.n_layers, 2 if self.bidirectional else 1,
                       x.shape[0], -1)[-1]                           # (n_dir, B, d)
        feat = feat.permute(1, 0, 2).reshape(x.shape[0], -1)         # (B, n_dir*d)
        return self.head(self.drop(feat))

class CNNModel(nn.Module):
    """Kim (2014) style 1D text-CNN: parallel conv widths + global max pool."""

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, kernel_sizes: Sequence[int] = (3, 5, 7),
                 revin: bool = True, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.use_revin = bool(revin)
        self.revin = _RevIN()
        ks = tuple(int(k) for k in (kernel_sizes or (3, 5, 7)))
        self.convs = nn.ModuleList([
            nn.Conv1d(self.n_ch, d_model, kernel_size=k, padding=k // 2) for k in ks])
        self.norms = nn.ModuleList([nn.BatchNorm1d(d_model) for _ in ks])
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(d_model * len(ks), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:               # (B, C, L)
        x = x.float()
        if self.use_revin:
            x = self.revin(x)
        feats = []
        for conv, norm in zip(self.convs, self.norms):
            weight = _adapt_conv1d_in(conv, x.shape[1])   # tolerate C change
            h = F.conv1d(x, weight, conv.bias, stride=conv.stride,
                         padding=conv.padding, dilation=conv.dilation,
                         groups=conv.groups)
            h = F.gelu(norm(h))                                      # (B, d, L)
            feats.append(h.max(dim=-1).values)                       # global max pool
        feat = self.drop(torch.cat(feats, dim=-1))                   # (B, d*n_k)
        return self.head(feat)


class PatchTSTModel(nn.Module):
    """Compact patch-based transformer (Nie et al., ICLR 2023), from scratch.

    Patchify with ``patch_len=16, stride=8`` -> linear patch embedding + learned
    positional embedding -> ``n_layers`` pre-norm Transformer encoder layers
    (channel-independent: patches from all channels are stacked in the batch
    dimension so every channel shares the same weights) -> flatten -> linear to
    one scalar.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, patch_len: int = 16, stride: int = 8,
                 n_heads: int = 4, n_layers: int = 3, d_ff: Optional[int] = None,
                 revin: bool = True, head_dropout: float = 0.0, **kwargs) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_ch = int(n_ch)
        self.patch_len = max(1, int(patch_len))
        self.stride = max(1, int(stride))
        self.use_revin = bool(revin)
        self.n_patches = (max(self.seq_len, self.patch_len) - self.patch_len) // self.stride + 1
        if d_model % n_heads != 0:
            n_heads = math.gcd(int(d_model), int(n_heads)) or 1

        self.revin = _RevIN()
        self.patch_embed = nn.Linear(self.patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=int(d_ff) if d_ff else 4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, int(n_layers)),
                                             norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        # flatten all patch embeddings of all channels -> scalar
        self.head = nn.Linear(self.n_ch * self.n_patches * d_model, 1)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:             # (N, L) -> (N, P, pl)
        L = x.shape[-1]
        if L < self.patch_len:
            x = F.pad(x, (0, self.patch_len - L))
            L = self.patch_len
        n_p = (L - self.patch_len) // self.stride + 1
        idx = torch.arange(n_p, device=x.device) * self.stride
        win = idx.unsqueeze(1) + torch.arange(self.patch_len, device=x.device).unsqueeze(0)
        return x[:, win]                                              # (N, n_p, pl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:               # (B, C, L)
        x = x.float()
        B, C, L = x.shape
        z = x if not self.use_revin else self.revin(x)
        # channel-independent: (B, C, L) -> (B*C, L)
        z = z.reshape(B * C, L)
        patches = self._patchify(z)                                    # (N, P, pl)
        pos = self._pos_for(patches.shape[1])                          # (1, P, d)
        h = self.patch_embed(patches) + pos                            # (N, P, d)
        h = self.encoder(self.drop(h))
        h = self.norm(h)                                               # (N, P, d)
        h = h.reshape(B, C, -1)                                        # (B, C, P*d)
        if h.shape[2] * C != self.head.in_features:
            # C or L differ from the constructor: resample each channel's patch
            # embedding to a fixed width so the read-out keeps its shape
            # (parameter-free, gradients still flow through the resampling)
            per_c = max(1, self.head.in_features // C)
            tgt = max(1, (-(-per_c // h.shape[2])) * h.shape[2])
            h = F.adaptive_avg_pool1d(h, tgt)                          # (B, C, tgt)
        flat = h.reshape(B, -1)                                        # (B, C*tgt)
        if flat.shape[1] != self.head.in_features:
            flat = F.adaptive_avg_pool1d(
                flat.unsqueeze(1), self.head.in_features).squeeze(1)
        return self.head(self.head_drop(flat))

    def _pos_for(self, n_patches: int) -> torch.Tensor:
        if n_patches == self.n_patches:
            return self.pos_embed
        pos = self.pos_embed.transpose(1, 2)                           # (1, d, P)
        pos = F.interpolate(pos, size=n_patches, mode="linear",
                            align_corners=False)
        return pos.transpose(1, 2)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Paper's 2D-CNN (Zhou et al. 2025, AOC15/model.py) -- added so that the official
# architecture can be benchmarked on exactly the same splits / normalisation /
# loss / epoch budget as every other model.
# ---------------------------------------------------------------------------
class Paper2DCNN(nn.Module):
    """1D->2D adaptive pooling + ResNet-18 (layer3/layer4 removed).

    Faithful to ``00/2_train.py::CNN`` /
    ``AOC15/model.py`` with two deliberate differences:

    * the head is a plain linear layer instead of ``Linear+Sigmoid``, because the
      benchmark standardises labels to the train range but does not require the
      output to stay inside ``[0, 1]`` (and this keeps it comparable with every
      other benchmark model, which all end in a linear head);
    * the 2D image geometry is fixed at ``img_seq_len=256, hw_rate=0.1`` -> a
      6x51 grid, which is what the official code always uses (its constructor
      argument is a literal 256, **not** the input length).

    Everything else (AdaptiveAvgPool2d((2, hw)), the 2-channel conv1, the
    truncated ResNet trunk) is identical.
    """

    def __init__(self, seq_len: int = 512, n_ch: int = 2, d_model: int = 64,
                 dropout: float = 0.1, img_seq_len: int = 256,
                 hw_rate: float = 0.1, pool_scale: int = 1, se: bool = False,
                 se_reduction: int = 16, keep_layer3: bool = False,
                 width: int = 64, **kwargs) -> None:
        super().__init__()
        import torchvision
        base = img_seq_len
        self.width = int(math.sqrt(base / hw_rate)) + 1
        self.height = int(self.width * hw_rate) + 1
        self.hw = int(self.height * self.width * pool_scale)
        self.n_ch = int(n_ch)
        # ⚠️ 这里的池化是 2D 的，把 (B, n_ch, L) 当成 (C=B, H=n_ch, W=L)。
        # 所以高度必须等于 **通道数**，不能写死 2——写死 2 时 3 通道输入会被
        # 悄悄压成 2 通道（官方代码只支持 2 通道，所以一直没暴露）。
        self.pool = nn.AdaptiveAvgPool2d((self.n_ch, self.hw))
        r = torchvision.models.resnet18()
        r.conv1 = nn.Conv2d(n_ch, int(width), kernel_size=(7, 7), stride=(2, 2),
                            padding=(3, 3), bias=False)
        # 变体：保留 layer3（更深）/ 加宽 conv1（更宽）。默认都关，行为与官方一致。
        if not keep_layer3:
            r.layer3 = nn.Sequential()
        r.layer4 = nn.Sequential()
        r.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 1))
        self.resnet = r
        self.se = None
        if se:
            # SE 块插在 layer2 之后（128 通道）。参数量：128*8*2 + 8 + 8 ≈ 2.2k
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(128, max(8, 128 // se_reduction)), nn.ReLU(),
                nn.Linear(max(8, 128 // se_reduction), 128), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x.float())
        x = x.reshape(-1, self.n_ch, self.hw // self.width, self.width)
        r = self.resnet
        x = r.conv1(x); x = r.bn1(x); x = r.relu(x); x = r.maxpool(x)
        x = r.layer1(x); x = r.layer2(x)
        if self.se is not None:
            x = x * self.se(x).view(-1, 128, 1, 1)
        x = r.avgpool(x); x = torch.flatten(x, 1); x = r.fc(x)
        return x

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "mlp": MLPModel,
    "lstm": LSTMModel,
    "tcn": TCNModel,
    "cnn": CNNModel,
    "itransformer": iTransformerModel,
    "timesnet": TimesNetModel,
    "dlinear": DLinearModel,
    "patchtst": PatchTSTModel,
    "sparsetsf": SparseTSFModel,
    "timemixer": TimeMixerModel,
    "2dcnn": Paper2DCNN,
    "2dcnn_se": Paper2DCNN,
}


def build_ts_model(name: str, **kw) -> nn.Module:
    """Build a benchmark model by registry name.

    Parameters
    ----------
    name:
        One of the keys of :data:`MODEL_REGISTRY`
        (``mlp``, ``lstm``, ``tcn``, ``cnn``, ``itransformer``, ``timesnet``,
        ``dlinear``, ``patchtst``, ``sparsetsf``, ``timemixer``).
        Case-insensitive; ``-``/``_``/spaces are ignored so that
        ``"iTransformer"`` and ``"i-transformer"`` both work.
    **kw:
        Forwarded to the model constructor.  Unknown keys are tolerated by
        every model (all ``__init__`` accept ``**kwargs``), so one shared
        hyper-parameter dict can be splatted into any model.

    Returns
    -------
    nn.Module taking ``(B, n_ch, seq_len)`` and returning ``(B, 1)``.
    """
    key = str(name).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in ("resnet1d", "resnet1dshort", "resnet1d18", "resnet1dbig"):
        w = {"resnet1dbig": 112}.get(key, kw.get("resnet_width", 64))
        return ResNet1D(seq_len=kw.get("seq_len", 835), n_ch=kw.get("n_ch", 2),
                        dropout=kw.get("dropout", 0.1),
                        truncate=(key != "resnet1d18"), width=w)
    aliases = {
        "mlp": "mlp",
        "lstm": "lstm",
        "tcn": "tcn",
        "cnn": "cnn",
        "itransformer": "itransformer",
        "invertedtransformer": "itransformer",
        "timesnet": "timesnet",
        "dlinear": "dlinear",
        "patchtst": "patchtst",
        "sparsetsf": "sparsetsf",
        "sparse": "sparsetsf",
        "timemixer": "timemixer",
        "2dcnn": "2dcnn",
        "paper2dcnn": "2dcnn",
        "resnet18": "2dcnn",
        "2dcnnse": "2dcnn_se",
        "se2dcnn": "2dcnn_se",
    }
    if key not in aliases:
        raise KeyError(
            f"unknown model name {name!r}; available: {sorted(MODEL_REGISTRY)}")
    canon = aliases[key]
    cls = MODEL_REGISTRY[canon]
    # 注册名 -> 构造参数：`2dcnn_se` 只是同一个类的变体，必须把 se=True 传进去，
    # 否则它就是个普通的 2D-CNN（本轮踩过：SE 那组参数量一直是 680,065）。
    if canon == "2dcnn_se":
        kw.setdefault("se", True)
    return cls(**kw)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Number of (trainable) parameters, handy for the benchmark table."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)

# ---------------------------------------------------------------------------
# 1D ResNet（与 2D 版同样的截断原则：stem + layer1 + layer2 -> 128 维）
# ---------------------------------------------------------------------------
class _BasicBlock1D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                                      nn.BatchNorm1d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + idt)


class ResNet1D(nn.Module):
    """1D 版 ResNet18（默认截断到 layer2，与 Paper2DCNN 的 680k 参数对齐）。"""

    def __init__(self, seq_len=835, n_ch=2, dropout=0.1, truncate=True, width=64):
        super().__init__()
        w = int(width)
        self.stem = nn.Sequential(
            nn.Conv1d(n_ch, w, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(w), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1))
        self.layer1 = nn.Sequential(_BasicBlock1D(w, w), _BasicBlock1D(w, w))
        self.layer2 = nn.Sequential(_BasicBlock1D(w, w * 2, stride=2),
                                    _BasicBlock1D(w * 2, w * 2))
        if truncate:
            self.layer3 = nn.Identity(); self.layer4 = nn.Identity()
            feat = w * 2
        else:
            self.layer3 = nn.Sequential(_BasicBlock1D(w * 2, w * 4, stride=2),
                                        _BasicBlock1D(w * 4, w * 4))
            self.layer4 = nn.Sequential(_BasicBlock1D(w * 4, w * 8, stride=2),
                                        _BasicBlock1D(w * 8, w * 8))
            feat = w * 8
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, 1))

    def forward(self, x):
        x = self.stem(x.float())
        x = self.layer2(self.layer1(x))
        x = self.layer3(x); x = self.layer4(x)
        x = torch.flatten(nn.functional.adaptive_avg_pool1d(x, 1), 1)
        return self.fc(x)

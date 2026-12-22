"""Compact causal note encoder with an explicit landmark-conditioning prefix."""

import torch
from torch import nn

from .config import Config


class NoteSurvivalTransformer(nn.Module):
    """Return log-relative-risk [B], never probabilities.

    attention_mask: bool [B,L], True means a valid note (opposite of PyTorch's
    key-padding mask). Valid histories must be chronologically ordered. Forward
    also filters future notes and caps history, protecting direct API callers.
    No positional embeddings are used; order, causal attention and continuous
    time features supply longitudinal information.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config.validate(require_dimensions=True)
        d = config.d_model
        self.note_projection = nn.Linear(config.input_dim, d)
        self.time_projection = nn.Linear(2, 8)
        self.gap_projection = nn.Linear(1, 8)
        self.input_projection = nn.Linear(d + 16, d)
        self.landmark_token = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.landmark_token, std=0.02)
        self.input_norm = nn.LayerNorm(d)
        self.input_dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerEncoderLayer(d, config.n_heads, config.dim_ff,
                                           config.dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.n_layers,
                                             enable_nested_tensor=False)
        if config.static_dim:
            self.static_encoder = nn.Sequential(nn.Linear(config.static_dim, d), nn.ReLU(),
                                                nn.Dropout(config.dropout), nn.Linear(d, d))
            self.static_fusion = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(),
                                               nn.Dropout(config.dropout))
        else:
            self.static_encoder = None
        self.risk_head = nn.Linear(d, 1)

    def forward(self, x_notes, days, landmark, attention_mask, static_covariates=None):
        cfg = self.config
        if x_notes.ndim != 3 or x_notes.shape[2] != cfg.input_dim:
            raise ValueError("x_notes must be [B,L,input_dim]")
        b, length, _ = x_notes.shape
        if b == 0 or days.shape != (b, length) or attention_mask.shape != (b, length):
            raise ValueError("days/mask must match a nonempty [B,L] batch")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool, True = valid note")
        if not x_notes.is_floating_point() or not days.is_floating_point():
            raise ValueError("Note vectors and timestamps must be floating point")
        lm = torch.as_tensor(landmark, dtype=days.dtype, device=days.device)
        if lm.ndim == 0:
            lm = lm.expand(b)
        if lm.shape != (b,):
            raise ValueError("landmark must be a finite scalar or [B]")
        if self.static_encoder is not None:
            if static_covariates is None or static_covariates.shape != (b, cfg.static_dim):
                raise ValueError("static_covariates must be [B,static_dim]")
        elif static_covariates is not None:
            raise ValueError("This model was configured without static covariates")
        # Vectorized history selection (local adaptation; same result as the original per-row
        # loop): keep valid notes at or before the landmark, check chronology, keep the most
        # recent max_notes, left-align and zero-pad. Every input check is gathered into ONE
        # host sync instead of ~3 per row.
        valid = attention_mask & (days <= lm[:, None])
        counts_all = valid.sum(dim=1)
        arange = torch.arange(length, device=x_notes.device)
        if length:
            # Valid positions first, in their original order (keys are unique, so any sort is exact).
            order = torch.where(valid, arange[None, :], arange[None, :] + length).argsort(dim=1)
            ordered_days = days.gather(1, order)
            ordered_valid = arange[None, :] < counts_all[:, None]
            unsorted = ((ordered_days[:, 1:] < ordered_days[:, :-1]) & ordered_valid[:, 1:]).any()
        else:
            order = torch.zeros(b, 0, dtype=torch.long, device=x_notes.device)
            unsorted = torch.zeros((), dtype=torch.bool, device=x_notes.device)
        counts = counts_all.clamp(max=cfg.max_notes)
        start = counts_all - counts
        selected = valid & ((valid.cumsum(dim=1) - 1) >= start[:, None])  # original layout
        no = torch.zeros((), dtype=torch.bool, device=x_notes.device)
        checks = [  # (flag, message) in the original order of the checks
            (~torch.isfinite(lm).all(), "landmark must be a finite scalar or [B]"),
            (torch.where(attention_mask, ~torch.isfinite(days), False).any(),
             "Valid note timestamps must be finite"),
            (unsorted, "Valid pre-landmark notes must be chronologically sorted"),
            (torch.where(selected[:, :, None], ~torch.isfinite(x_notes), False).any() if length else no,
             "Pre-landmark note embeddings must be finite"),
            (~torch.isfinite(static_covariates).all() if self.static_encoder is not None else no,
             "static_covariates must be finite after imputation"),
        ]
        n_max = counts.max()
        state = torch.stack([flag.to(torch.long) for flag, _ in checks] + [n_max]).tolist()  # the one sync
        for raised, (_, message) in zip(state, checks):
            if raised:
                raise ValueError(message)
        n = int(state[-1])
        steps = torch.arange(n, device=x_notes.device)
        mask = steps[None, :] < counts[:, None]
        if n:
            source = order.gather(1, (start[:, None] + steps[None, :]).clamp(max=length - 1))
            x = x_notes.gather(1, source[:, :, None].expand(-1, -1, x_notes.shape[2]))
            x = torch.where(mask[:, :, None], x, x.new_zeros(()))
            note_days = torch.where(mask, days.gather(1, source), days.new_zeros(()))
        else:
            x = x_notes.new_zeros(b, 0, x_notes.shape[2])
            note_days = days.new_zeros(b, 0)
        return self._encode(x, note_days, lm, mask, counts, static_covariates)

    def _prepared(self, batch, lengths):
        """Only for left-aligned, checked histories assembled by NoteData.batch."""
        n = max(lengths)
        mask = batch["attention_mask"][:, :n]
        return self._encode(batch["x_notes"][:, :n], batch["days"][:, :n], batch["landmark"],
                            mask, mask.sum(dim=1), batch["static_covariates"])

    def _encode(self, x, note_days, lm, mask, counts, static_covariates):
        b, n = mask.shape
        cfg = self.config
        lm_feature = torch.tanh(lm / cfg.landmark_scale_days)
        relative = torch.tanh((note_days - lm[:, None]) / cfg.time_scale_days)
        abs_features = torch.stack([relative, lm_feature[:, None].expand(-1, n)], dim=-1)
        gaps = torch.zeros_like(note_days)
        if n > 1:
            gaps[:, 1:] = (note_days[:, 1:] - note_days[:, :-1]).clamp(min=0, max=cfg.gap_cap_days)
        gaps = torch.log1p(gaps) / torch.log1p(gaps.new_tensor(cfg.gap_cap_days))
        gaps = gaps.masked_fill(~mask, 0.)
        notes = self.note_projection(x)
        prefix = self.landmark_token.expand(b, -1, -1)
        prefix_time = torch.stack([lm_feature, lm_feature], dim=-1)[:, None, :]
        content = torch.cat([prefix, notes], dim=1)
        time = torch.cat([prefix_time, abs_features], dim=1).to(dtype=content.dtype)
        gap = torch.cat([gaps.new_zeros(b, 1), gaps], dim=1).unsqueeze(-1).to(dtype=content.dtype)
        encoded_input = self.input_projection(torch.cat([
            content, self.time_projection(time), self.gap_projection(gap)], dim=-1))
        encoded_input = self.input_dropout(self.input_norm(encoded_input))
        valid_tokens = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=x.device), mask], dim=1)
        causal = torch.triu(torch.ones(n + 1, n + 1, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.encoder(encoded_input, mask=causal, src_key_padding_mask=~valid_tokens)
        pooled = h[torch.arange(b, device=x.device), counts]  # prefix index 0 if no notes
        if self.static_encoder is not None:
            pooled = self.static_fusion(torch.cat([pooled, self.static_encoder(static_covariates)], dim=-1))
        return self.risk_head(pooled).squeeze(-1)

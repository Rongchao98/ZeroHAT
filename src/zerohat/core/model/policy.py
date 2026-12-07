from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from .env_memory import (
    CELL_FEATURE_NAMES,
    LAW_PROFILE_FEATURE_NAMES,
    PAIR_FEATURE_NAMES,
    POI_FEATURE_NAMES,
    SUPPORT_LOGIT_NAMES,
)


ROLE_NAMES = ["keep", "recent_cellcat", "freq_cellcat", "anchor_cellcat", "recent_cat", "freq_cat"]
ACTION_FEATURE_NAMES = [
    "recent_cellcat_match",
    "freq_cellcat_match",
    "anchor_cellcat_match",
    "recent_cat_match",
    "freq_cat_match",
    "cellcat_count_log",
    "cat_count_log",
    "poi_visit_count_log",
    "poi_last_seen_inv",
    "same_as_previous",
    "intent_category_match",
    "seen_before",
]
TRANSITION_PRIOR_MODES = {"none", "od_flow", "od_flow_cat", "role_transition"}
TRANSITION_ALPHA_MODES = {"fixed", "learned"}
STRUCTURE_PRIOR_MODES = {"none", "memory"}
ACTION_PRIOR_MODES = {"none", "learned"}
CITY_CONTEXT_MODES = {"none", "add"}


class MambaOrGRUEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        requested = str(backend)
        if requested not in {"auto", "mamba_ssm", "gru_fallback"}:
            raise ValueError(f"unsupported encoder backend: {requested}")
        self.backend = "gru_fallback"
        self.layers = nn.ModuleList()
        self.gru = None
        if requested != "gru_fallback":
            try:
                from mamba_ssm import Mamba  # type: ignore

                self.backend = "mamba_ssm"
            except Exception:
                if requested == "mamba_ssm":
                    raise
        if self.backend == "mamba_ssm":
            self.layers = nn.ModuleList(
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(d_model),
                        "mamba": Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2),
                        "dropout": nn.Dropout(dropout),
                    }
                )
                for _ in range(int(n_layers))
            )
        else:
            self.gru = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=max(1, int(n_layers)),
                dropout=float(dropout) if int(n_layers) > 1 else 0.0,
                batch_first=True,
            )

    def forward(self, x: torch.Tensor, prefix_mask: torch.Tensor) -> torch.Tensor:
        if self.backend == "mamba_ssm":
            out = x
            for layer in self.layers:
                residual = out
                out = layer["mamba"](layer["norm"](out))
                out = residual + layer["dropout"](out)
        else:
            out, _ = self.gru(x)
        lengths = prefix_mask.long().sum(dim=1)
        idx = torch.clamp(lengths - 1, min=0)
        state = out[torch.arange(out.size(0), device=out.device), idx]
        return torch.where(lengths[:, None] > 0, state, torch.zeros_like(state))


class ZeroHATPolicy(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        dropout: float = 0.1,
        num_options: int = 8,
        max_cat_id: int = 4096,
        max_time_id: int = 256,
        max_gap_id: int = 128,
        law_energy_mode: str = "support_fusion",
        law_energy_scale: float = 1.0,
        law_distance_d0: float = 1.0e-3,
        num_roles: int = len(ROLE_NAMES),
        transition_prior_mode: str = "none",
        transition_prior_scale: float = 0.0,
        transition_prior_normalize: bool = True,
        transition_alpha_mode: str = "fixed",
        transition_alpha_init: float = -2.0,
        structure_prior_mode: str = "none",
        structure_prior_scale: float = 0.0,
        structure_alpha_mode: str = "fixed",
        structure_alpha_init: float = -2.0,
        action_prior_mode: str = "none",
        action_prior_scale: float = 0.0,
        action_alpha_mode: str = "fixed",
        action_alpha_init: float = -2.0,
        city_context_dim: int = 0,
        city_context_mode: str = "none",
        encoder_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_options = int(num_options)
        self.law_energy_mode = str(law_energy_mode)
        self.law_energy_scale = float(law_energy_scale)
        self.law_distance_d0 = float(law_distance_d0)
        self.num_roles = int(num_roles)
        self.transition_prior_mode = str(transition_prior_mode)
        self.transition_prior_scale = float(transition_prior_scale)
        self.transition_prior_normalize = bool(transition_prior_normalize)
        self.transition_alpha_mode = str(transition_alpha_mode)
        self.transition_alpha_init = float(transition_alpha_init)
        self.structure_prior_mode = str(structure_prior_mode)
        self.structure_prior_scale = float(structure_prior_scale)
        self.structure_alpha_mode = str(structure_alpha_mode)
        self.structure_alpha_init = float(structure_alpha_init)
        self.action_prior_mode = str(action_prior_mode)
        self.action_prior_scale = float(action_prior_scale)
        self.action_alpha_mode = str(action_alpha_mode)
        self.action_alpha_init = float(action_alpha_init)
        self.city_context_dim = int(city_context_dim)
        self.city_context_mode = str(city_context_mode)
        if self.law_energy_mode not in {"support_fusion", "lace"}:
            raise ValueError(f"unsupported law_energy_mode: {self.law_energy_mode}")
        if self.transition_prior_mode not in TRANSITION_PRIOR_MODES:
            raise ValueError(f"unsupported transition_prior_mode: {self.transition_prior_mode}")
        if self.transition_alpha_mode not in TRANSITION_ALPHA_MODES:
            raise ValueError(f"unsupported transition_alpha_mode: {self.transition_alpha_mode}")
        if self.structure_prior_mode not in STRUCTURE_PRIOR_MODES:
            raise ValueError(f"unsupported structure_prior_mode: {self.structure_prior_mode}")
        if self.structure_alpha_mode not in TRANSITION_ALPHA_MODES:
            raise ValueError(f"unsupported structure_alpha_mode: {self.structure_alpha_mode}")
        if self.action_prior_mode not in ACTION_PRIOR_MODES:
            raise ValueError(f"unsupported action_prior_mode: {self.action_prior_mode}")
        if self.action_alpha_mode not in TRANSITION_ALPHA_MODES:
            raise ValueError(f"unsupported action_alpha_mode: {self.action_alpha_mode}")
        if self.city_context_mode not in CITY_CONTEXT_MODES:
            raise ValueError(f"unsupported city_context_mode: {self.city_context_mode}")
        self.poi_encoder = nn.Sequential(
            nn.Linear(len(POI_FEATURE_NAMES), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cell_encoder = nn.Sequential(
            nn.Linear(len(CELL_FEATURE_NAMES), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        emb_dim = max(16, d_model // 4)
        self.cat_embedding = nn.Embedding(int(max_cat_id) + 1, emb_dim, padding_idx=0)
        self.time_embedding = nn.Embedding(int(max_time_id) + 1, emb_dim, padding_idx=0)
        self.gap_embedding = nn.Embedding(int(max_gap_id) + 1, emb_dim, padding_idx=0)
        self.event_projection = nn.Sequential(
            nn.Linear(d_model * 2 + emb_dim * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.city_context_dim > 0 and self.city_context_mode != "none":
            self.city_context_projection = nn.Sequential(
                nn.Linear(self.city_context_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
        self.encoder = MambaOrGRUEncoder(
            d_model=d_model, n_layers=n_layers, dropout=dropout, backend=encoder_backend
        )
        self.option_gate = nn.Linear(d_model, int(num_options))
        self.option_adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
            for _ in range(int(num_options))
        )
        self.state_projection = nn.Linear(d_model, d_model)
        self.candidate_projection = nn.Sequential(
            nn.Linear(d_model + len(PAIR_FEATURE_NAMES), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.neural_score = nn.Sequential(
            nn.Linear(d_model * 3 + len(PAIR_FEATURE_NAMES), d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.support_gate = nn.Linear(d_model, len(SUPPORT_LOGIT_NAMES))
        if self.law_energy_mode == "lace":
            self.law_profile_projection = nn.Sequential(
                nn.Linear(len(LAW_PROFILE_FEATURE_NAMES) + 1, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.law_calibrator = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 4),
            )
        self.cat_head = nn.Linear(d_model, int(max_cat_id) + 1)
        self.time_head = nn.Linear(d_model, int(max_time_id) + 1)
        self.gap_head = nn.Linear(d_model, int(max_gap_id) + 1)
        self.repeat_head = nn.Linear(d_model, 1)
        self.role_head = nn.Linear(d_model, int(num_roles))
        self.cell_candidate_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.transition_alpha_head = nn.Sequential(
            nn.Linear(d_model + 4, max(16, d_model // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, d_model // 2), 1),
        )
        self.structure_alpha_head = nn.Sequential(
            nn.Linear(d_model + 4, max(16, d_model // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, d_model // 2), 1),
        )
        self.action_energy_head = nn.Sequential(
            nn.Linear(d_model * 2 + len(ACTION_FEATURE_NAMES), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.action_alpha_head = nn.Sequential(
            nn.Linear(d_model + 4, max(16, d_model // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, d_model // 2), 1),
        )
        with torch.no_grad():
            final = self.transition_alpha_head[-1]
            if isinstance(final, nn.Linear):
                final.weight.zero_()
                final.bias.fill_(float(transition_alpha_init))
            final = self.structure_alpha_head[-1]
            if isinstance(final, nn.Linear):
                final.weight.zero_()
                final.bias.fill_(float(structure_alpha_init))
            final = self.action_alpha_head[-1]
            if isinstance(final, nn.Linear):
                final.weight.zero_()
                final.bias.fill_(float(action_alpha_init))

    @property
    def backend(self) -> str:
        return self.encoder.backend

    def encode_state(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        poi = self.poi_encoder(batch["poi_features"])
        cell = self.cell_encoder(batch["cell_features"])
        cat = self.cat_embedding(
            batch["cat_ids"].clamp(min=0, max=self.cat_embedding.num_embeddings - 1)
        )
        time = self.time_embedding(
            batch["abs_time_ids"].clamp(min=0, max=self.time_embedding.num_embeddings - 1)
        )
        gap = self.gap_embedding(
            batch["gap_ids"].clamp(min=0, max=self.gap_embedding.num_embeddings - 1)
        )
        x = self.event_projection(torch.cat([poi, cell, cat, time, gap], dim=-1))
        h = self.encoder(x, batch["prefix_mask"])
        if self.city_context_dim > 0 and self.city_context_mode == "add":
            context = batch.get("city_context_features")
            if context is None:
                context = torch.zeros(
                    h.size(0), self.city_context_dim, dtype=h.dtype, device=h.device
                )
            else:
                context = context.to(dtype=h.dtype, device=h.device)
            if context.size(-1) < self.city_context_dim:
                context = F.pad(context, (0, self.city_context_dim - context.size(-1)))
            elif context.size(-1) > self.city_context_dim:
                context = context[..., : self.city_context_dim]
            h = h + self.city_context_projection(context)
        option_logits = self.option_gate(h)
        option_probs = F.softmax(option_logits, dim=-1)
        adapted = torch.stack([adapter(h) for adapter in self.option_adapters], dim=1)
        h_option = torch.sum(option_probs[:, :, None] * adapted, dim=1)
        return {"h": h, "h_option": h_option, "option_probs": option_probs}

    def _normalize_prior(self, prior: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.transition_prior_normalize:
            return prior.masked_fill(~mask, 0.0)
        valid = mask.to(dtype=prior.dtype)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        clean = prior.masked_fill(~mask, 0.0)
        mean = clean.sum(dim=1, keepdim=True) / denom
        var = ((clean - mean).pow(2.0) * valid).sum(dim=1, keepdim=True) / denom
        normed = (clean - mean) / torch.sqrt(var + 1.0e-6)
        return normed.masked_fill(~mask, 0.0)

    def _transition_prior_base(
        self, pair: torch.Tensor, role_logits: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.transition_prior_mode == "none" or self.transition_prior_scale == 0.0:
            return torch.zeros(pair.shape[:2], dtype=pair.dtype, device=pair.device)

        pop_logit = pair[..., 2]
        flow_logit = pair[..., 3]
        repeat_logit = pair[..., 4]
        category_match = pair[..., 6]
        category_time = pair[..., 7]
        same_cell = pair[..., 8]

        if self.transition_prior_mode == "od_flow":
            prior = flow_logit
        elif self.transition_prior_mode == "od_flow_cat":
            prior = flow_logit + 0.35 * category_time + 0.25 * category_match
        else:
            components = torch.stack(
                [
                    0.50 * flow_logit + 0.25 * category_time,
                    repeat_logit + same_cell + category_match + 0.25 * flow_logit,
                    pop_logit + same_cell + category_match + flow_logit,
                    pop_logit + same_cell + category_match + 0.25 * flow_logit,
                    repeat_logit + category_match + 0.25 * flow_logit,
                    pop_logit + category_match + 0.25 * flow_logit,
                ],
                dim=-1,
            )
            if components.size(-1) < role_logits.size(-1):
                pad = role_logits.size(-1) - components.size(-1)
                components = F.pad(components, (0, pad))
            elif components.size(-1) > role_logits.size(-1):
                components = components[..., : role_logits.size(-1)]
            role_probs = F.softmax(role_logits, dim=-1)
            prior = torch.sum(components * role_probs[:, None, :], dim=-1)

        return self._normalize_prior(prior, mask)

    def _transition_alpha(
        self, h: torch.Tensor, prior: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.transition_prior_mode == "none" or self.transition_prior_scale == 0.0:
            return torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
        if self.transition_alpha_mode == "fixed":
            return torch.full(
                (h.size(0),), float(self.transition_prior_scale), dtype=h.dtype, device=h.device
            )

        valid = mask.to(dtype=prior.dtype)
        denom = valid.sum(dim=1).clamp_min(1.0)
        clean = prior.masked_fill(~mask, 0.0)
        mean = clean.sum(dim=1) / denom
        var = ((clean - mean[:, None]).pow(2.0) * valid).sum(dim=1) / denom
        max_value = clean.masked_fill(~mask, -1.0e4).max(dim=1).values
        positive_share = ((clean > 0.0).to(dtype=prior.dtype) * valid).sum(dim=1) / denom
        stats = torch.stack([mean, torch.sqrt(var + 1.0e-6), max_value, positive_share], dim=-1).to(
            dtype=h.dtype
        )
        raw = self.transition_alpha_head(torch.cat([h, stats], dim=-1)).squeeze(-1)
        return torch.sigmoid(raw) * float(self.transition_prior_scale)

    def _structure_prior_base(
        self, batch: Dict[str, torch.Tensor], pair: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.structure_prior_mode == "none" or self.structure_prior_scale == 0.0:
            return torch.zeros(pair.shape[:2], dtype=pair.dtype, device=pair.device)
        raw = batch.get("structure_prior_features")
        if raw is None:
            raw = torch.zeros(pair.shape[:2], dtype=pair.dtype, device=pair.device)
        else:
            raw = raw.to(dtype=pair.dtype, device=pair.device)
        return self._normalize_prior(raw, mask)

    def _structure_alpha(
        self, h: torch.Tensor, prior: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.structure_prior_mode == "none" or self.structure_prior_scale == 0.0:
            return torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
        if self.structure_alpha_mode == "fixed":
            return torch.full(
                (h.size(0),), float(self.structure_prior_scale), dtype=h.dtype, device=h.device
            )

        valid = mask.to(dtype=prior.dtype)
        denom = valid.sum(dim=1).clamp_min(1.0)
        clean = prior.masked_fill(~mask, 0.0)
        mean = clean.sum(dim=1) / denom
        var = ((clean - mean[:, None]).pow(2.0) * valid).sum(dim=1) / denom
        max_value = clean.masked_fill(~mask, -1.0e4).max(dim=1).values
        positive_share = ((clean > 0.0).to(dtype=prior.dtype) * valid).sum(dim=1) / denom
        stats = torch.stack([mean, torch.sqrt(var + 1.0e-6), max_value, positive_share], dim=-1).to(
            dtype=h.dtype
        )
        raw = self.structure_alpha_head(torch.cat([h, stats], dim=-1)).squeeze(-1)
        return torch.sigmoid(raw) * float(self.structure_prior_scale)

    def _action_prior_base(
        self,
        h: torch.Tensor,
        cand: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_prior_mode == "none" or self.action_prior_scale == 0.0:
            return torch.zeros(cand.shape[:2], dtype=cand.dtype, device=cand.device)
        raw = batch.get("candidate_action_features")
        if raw is None:
            raw = torch.zeros(
                cand.size(0),
                cand.size(1),
                len(ACTION_FEATURE_NAMES),
                dtype=cand.dtype,
                device=cand.device,
            )
        else:
            raw = raw.to(dtype=cand.dtype, device=cand.device)
        if raw.size(-1) < len(ACTION_FEATURE_NAMES):
            raw = F.pad(raw, (0, len(ACTION_FEATURE_NAMES) - raw.size(-1)))
        elif raw.size(-1) > len(ACTION_FEATURE_NAMES):
            raw = raw[..., : len(ACTION_FEATURE_NAMES)]
        expanded_h = h[:, None, :].expand(-1, cand.size(1), -1)
        prior = self.action_energy_head(torch.cat([expanded_h, cand, raw], dim=-1)).squeeze(-1)
        return self._normalize_prior(prior, mask)

    def _action_alpha(
        self, h: torch.Tensor, prior: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.action_prior_mode == "none" or self.action_prior_scale == 0.0:
            return torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
        if self.action_alpha_mode == "fixed":
            return torch.full(
                (h.size(0),), float(self.action_prior_scale), dtype=h.dtype, device=h.device
            )

        valid = mask.to(dtype=prior.dtype)
        denom = valid.sum(dim=1).clamp_min(1.0)
        clean = prior.masked_fill(~mask, 0.0)
        mean = clean.sum(dim=1) / denom
        var = ((clean - mean[:, None]).pow(2.0) * valid).sum(dim=1) / denom
        max_value = clean.masked_fill(~mask, -1.0e4).max(dim=1).values
        positive_share = ((clean > 0.0).to(dtype=prior.dtype) * valid).sum(dim=1) / denom
        stats = torch.stack([mean, torch.sqrt(var + 1.0e-6), max_value, positive_share], dim=-1).to(
            dtype=h.dtype
        )
        raw = self.action_alpha_head(torch.cat([h, stats], dim=-1)).squeeze(-1)
        return torch.sigmoid(raw) * float(self.action_prior_scale)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        state = self.encode_state(batch)
        h = state["h_option"]
        cand_poi = self.poi_encoder(batch["candidate_poi_features"])
        pair = batch["pair_features"]
        cand = self.candidate_projection(torch.cat([cand_poi, pair], dim=-1))
        q = self.state_projection(h)
        dot = torch.sum(cand * q[:, None, :], dim=-1) / (self.d_model**0.5)
        expanded_h = h[:, None, :].expand(-1, cand.size(1), -1)
        neural = (
            self.neural_score(torch.cat([expanded_h, cand_poi, cand, pair], dim=-1)).squeeze(-1)
            + dot
        )
        support_cols = torch.stack(
            [
                pair[..., 2],
                pair[..., 3],
                pair[..., 4],
                pair[..., 5],
                pair[..., 7],
            ],
            dim=-1,
        )
        if self.law_energy_mode == "lace":
            city_law = batch.get("city_law_features")
            if city_law is None:
                city_law = torch.zeros(
                    h.size(0),
                    len(LAW_PROFILE_FEATURE_NAMES),
                    dtype=h.dtype,
                    device=h.device,
                )
            prefix_len = batch["prefix_mask"].float().mean(dim=1, keepdim=True)
            law_context = self.law_profile_projection(
                torch.cat([city_law.to(dtype=h.dtype), prefix_len], dim=-1)
            )
            law_weights = F.softplus(self.law_calibrator(torch.cat([h, law_context], dim=-1)))

            pop_logit = pair[..., 2]
            flow_logit = pair[..., 3]
            distance_deg = torch.clamp(-pair[..., 5] / 100.0, min=0.0)
            distance_decay = -torch.log(distance_deg + float(self.law_distance_d0))
            same_macro = pair[..., 8]
            law_cols = torch.stack([pop_logit, flow_logit, distance_decay, same_macro], dim=-1)
            support = torch.sum(law_cols * law_weights[:, None, :], dim=-1) * float(
                self.law_energy_scale
            )
            logits = neural + support
            diagnostic_weights = torch.stack(
                [
                    law_weights[:, 0],
                    law_weights[:, 1],
                    torch.zeros_like(law_weights[:, 0]),
                    law_weights[:, 2],
                    law_weights[:, 3],
                ],
                dim=-1,
            )
            prior_logits = support.masked_fill(~batch["candidate_mask"], -1.0e4)
        else:
            diagnostic_weights = F.softplus(self.support_gate(h))
            support = torch.sum(support_cols * diagnostic_weights[:, None, :], dim=-1)
            logits = neural + support
            prior_logits = support.masked_fill(~batch["candidate_mask"], -1.0e4)
        role_logits = self.role_head(h)
        transition_prior_base = self._transition_prior_base(
            pair, role_logits, batch["candidate_mask"]
        )
        transition_alpha = self._transition_alpha(h, transition_prior_base, batch["candidate_mask"])
        transition_prior = transition_prior_base * transition_alpha[:, None]
        structure_prior_base = self._structure_prior_base(batch, pair, batch["candidate_mask"])
        structure_alpha = self._structure_alpha(h, structure_prior_base, batch["candidate_mask"])
        structure_prior = structure_prior_base * structure_alpha[:, None]
        action_prior_base = self._action_prior_base(h, cand, batch, batch["candidate_mask"])
        action_alpha = self._action_alpha(h, action_prior_base, batch["candidate_mask"])
        action_prior = action_prior_base * action_alpha[:, None]
        logits = logits + transition_prior + structure_prior + action_prior
        # Keep the mask finite so AMP fp16/bf16 kernels can represent it.
        mask_value = -1.0e4
        logits = logits.masked_fill(~batch["candidate_mask"], mask_value)
        cell_logits = self.cell_candidate_head(torch.cat([expanded_h, cand], dim=-1)).squeeze(-1)
        cell_logits = cell_logits.masked_fill(~batch["candidate_mask"], mask_value)
        return {
            "poi_logits": logits,
            "cell_candidate_logits": cell_logits,
            "cat_logits": self.cat_head(h),
            "time_logits": self.time_head(h),
            "gap_logits": self.gap_head(h),
            "repeat_logits": self.repeat_head(h).squeeze(-1),
            "role_logits": role_logits,
            "transition_prior_logits": transition_prior.masked_fill(~batch["candidate_mask"], 0.0),
            "transition_alpha": transition_alpha,
            "structure_prior_logits": structure_prior.masked_fill(~batch["candidate_mask"], 0.0),
            "structure_alpha": structure_alpha,
            "action_prior_logits": action_prior.masked_fill(~batch["candidate_mask"], 0.0),
            "action_alpha": action_alpha,
            "support_weights": diagnostic_weights,
            "law_prior_logits": prior_logits,
            "option_probs": state["option_probs"],
        }


def option_entropy(option_probs: torch.Tensor) -> torch.Tensor:
    probs = option_probs.clamp_min(1e-8)
    return -torch.sum(probs * torch.log(probs), dim=-1).mean()


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    valid = targets >= 0
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], targets[valid])

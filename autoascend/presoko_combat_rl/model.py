"""PyTorch recurrent IMPALA-ResNet-SE + Full Monster Encyclopedia + Species Residual + Center-Skip + GRU-256.

Training only; NEVER imported by worker processes (workers use pure-NumPy `numpy_policy.py`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import NUM_ACTIONS
from .features import (
    CONV_IN_CHANNELS,
    GRID_CONT_CHANNELS,
    GRID_HALF,
    GRID_SPECIES_CHANNEL,
    MON_EMB_DIM,
    MON_ENC_DIM,
    MON_ENC_TABLE,
    MON_VOCAB_SIZE,
    SCHEMA_SHA256,
    VEC_DIM,
)
from .numpy_policy import (
    C1,
    C2,
    C3,
    CENTER_DIM,
    FUSE_DIM,
    HEAD_HIDDEN_DIM,
    HIDDEN_DIM,
    MASK_LOGIT_FILL,
    PROJ_C,
    SE2_RED,
    SE3_RED,
    SPATIAL_DIM,
    VEC_HIDDEN_DIM,
    NumpyPreSokoCombatPolicy,
)


def _ortho_init(mod: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(mod, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(mod.weight, gain=gain)
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)


class PreSokoCombatActorCritic(nn.Module):
    """~1.4M-param IMPALA-ResNet-SE + Full Monster Encyclopedia + Species Embedding + GRU-256."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('mon_enc_table', torch.from_numpy(MON_ENC_TABLE.copy()))
        _zm = torch.ones((MON_VOCAB_SIZE, 1), dtype=torch.float32)
        _zm[0, 0] = 0.0
        self.register_buffer('_mon_zero_mask', _zm, persistent=False)
        self.enc_proj = nn.Linear(MON_ENC_DIM, 16)
        self.mon_emb = nn.Embedding(MON_VOCAB_SIZE, MON_EMB_DIM, padding_idx=0)

        # Stage 1: 21x21 @(24 + 32 = 56 -> 48)
        self.conv_stem = nn.Conv2d(CONV_IN_CHANNELS, C1, kernel_size=3, stride=1, padding=1)
        self.res1a = nn.Conv2d(C1, C1, kernel_size=3, stride=1, padding=1)
        self.res1b = nn.Conv2d(C1, C1, kernel_size=3, stride=1, padding=1)

        # Stage 2: 11x11 @96 + SE
        self.down1 = nn.Conv2d(C1, C2, kernel_size=3, stride=2, padding=1)
        self.res2a = nn.Conv2d(C2, C2, kernel_size=3, stride=1, padding=1)
        self.res2b = nn.Conv2d(C2, C2, kernel_size=3, stride=1, padding=1)
        self.se2_fc1 = nn.Linear(C2, SE2_RED)
        self.se2_fc2 = nn.Linear(SE2_RED, C2)

        # Stage 3: 6x6 @128 + SE -> 1x1 @32 -> 256
        self.down2 = nn.Conv2d(C2, C3, kernel_size=3, stride=2, padding=1)
        self.res3a = nn.Conv2d(C3, C3, kernel_size=3, stride=1, padding=1)
        self.res3b = nn.Conv2d(C3, C3, kernel_size=3, stride=1, padding=1)
        self.se3_fc1 = nn.Linear(C3, SE3_RED)
        self.se3_fc2 = nn.Linear(SE3_RED, C3)
        self.proj_1x1 = nn.Conv2d(C3, PROJ_C, kernel_size=1, stride=1, padding=0)

        self.spatial_fc = nn.Linear(PROJ_C * 6 * 6, SPATIAL_DIM)
        self.spatial_ln = nn.LayerNorm(SPATIAL_DIM, eps=1e-5)

        # Un-downsampled 3x3 hero center-ring skip
        self.center_fc = nn.Linear(CONV_IN_CHANNELS * 9, CENTER_DIM)
        self.center_ln = nn.LayerNorm(CENTER_DIM, eps=1e-5)

        # Vector MLP: 64 -> 128 -> 128
        self.vec_fc1 = nn.Linear(VEC_DIM, VEC_HIDDEN_DIM)
        self.vec_ln1 = nn.LayerNorm(VEC_HIDDEN_DIM, eps=1e-5)
        self.vec_fc2 = nn.Linear(VEC_HIDDEN_DIM, VEC_HIDDEN_DIM)
        self.vec_ln2 = nn.LayerNorm(VEC_HIDDEN_DIM, eps=1e-5)

        # Fusion + fused GRU-256 (batch_first=True for single-kernel MPS/CUDA execution)
        self.fuse_fc = nn.Linear(SPATIAL_DIM + CENTER_DIM + VEC_HIDDEN_DIM, FUSE_DIM)
        self.fuse_ln = nn.LayerNorm(FUSE_DIM, eps=1e-5)
        self.gru = nn.GRU(FUSE_DIM, HIDDEN_DIM, batch_first=True)
        self._register_load_state_dict_pre_hook(self._upgrade_legacy_grucell_keys)

        # Actor & Critic heads
        self.actor_fc1 = nn.Linear(HIDDEN_DIM, HEAD_HIDDEN_DIM)
        self.actor_ln1 = nn.LayerNorm(HEAD_HIDDEN_DIM, eps=1e-5)
        self.actor_out = nn.Linear(HEAD_HIDDEN_DIM, NUM_ACTIONS)

        self.critic_fc1 = nn.Linear(HIDDEN_DIM, HEAD_HIDDEN_DIM)
        self.critic_ln1 = nn.LayerNorm(HEAD_HIDDEN_DIM, eps=1e-5)
        self.critic_out = nn.Linear(HEAD_HIDDEN_DIM, 1)

        self._reset_parameters()

    @staticmethod
    def _upgrade_legacy_grucell_keys(
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: list,
        unexpected_keys: list,
        error_msgs: list,
    ) -> None:
        """Backward-compatible loader for checkpoints saved with nn.GRUCell."""
        for old_k, new_k in (
            ('gru.weight_ih', 'gru.weight_ih_l0'),
            ('gru.weight_hh', 'gru.weight_hh_l0'),
            ('gru.bias_ih', 'gru.bias_ih_l0'),
            ('gru.bias_hh', 'gru.bias_hh_l0'),
        ):
            pk_old = prefix + old_k
            pk_new = prefix + new_k
            if pk_old in state_dict and pk_new not in state_dict:
                state_dict[pk_new] = state_dict.pop(pk_old)

    def _reset_parameters(self) -> None:
        _ortho_init(self.enc_proj, gain=1.0)
        nn.init.normal_(self.mon_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.mon_emb.weight[0].zero_()
        for mod in (
            self.conv_stem, self.res1a, self.down1, self.res2a, self.se2_fc1,
            self.down2, self.res3a, self.se3_fc1, self.proj_1x1,
            self.spatial_fc, self.center_fc, self.vec_fc1, self.vec_fc2,
            self.fuse_fc, self.actor_fc1, self.critic_fc1,
        ):
            _ortho_init(mod, gain=np.sqrt(2.0))
        for mod in (self.res1b, self.res2b, self.res3b, self.se2_fc2, self.se3_fc2):
            _ortho_init(mod, gain=0.5)
        _ortho_init(self.actor_out, gain=0.01)
        _ortho_init(self.critic_out, gain=1.0)

    def fused_monster_table(self) -> torch.Tensor:
        """Return (384, 32) = [SiLU(enc_proj(MON_ENC_TABLE)), mon_emb] with row 0 strictly zeroed."""
        enc_f = F.silu(self.enc_proj(self.mon_enc_table))
        fused = torch.cat([enc_f, self.mon_emb.weight], dim=-1)
        return fused * self._mon_zero_mask.to(dtype=fused.dtype)

    def encode(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        """Encode batch of (grid[B, 25, 21, 21], vec[B, 64]) -> fuse[B, FUSE_DIM]."""
        cont = grid[:, :GRID_CONT_CHANNELS]
        sids = grid[:, GRID_SPECIES_CHANNEL].long().clamp(0, MON_VOCAB_SIZE - 1)
        tbl = self.fused_monster_table()
        m_emb = tbl[sids].permute(0, 3, 1, 2).contiguous()  # (B, 32, 21, 21)
        x_in = torch.cat([cont, m_emb], dim=1)  # (B, 56, 21, 21)

        h1 = self.conv_stem(x_in)
        r1 = self.res1a(F.silu(h1))
        h1 = h1 + self.res1b(F.silu(r1))

        h2 = self.down1(F.silu(h1))
        r2 = self.res2b(F.silu(self.res2a(F.silu(h2))))
        se2 = torch.sigmoid(self.se2_fc2(F.silu(self.se2_fc1(r2.mean(dim=(2, 3))))))
        h2 = h2 + r2 * se2.unsqueeze(-1).unsqueeze(-1)

        h3 = self.down2(F.silu(h2))
        r3 = self.res3b(F.silu(self.res3a(F.silu(h3))))
        se3 = torch.sigmoid(self.se3_fc2(F.silu(self.se3_fc1(r3.mean(dim=(2, 3))))))
        h3 = h3 + r3 * se3.unsqueeze(-1).unsqueeze(-1)

        hp = F.silu(self.proj_1x1(F.silu(h3))).flatten(1)
        sp = F.silu(self.spatial_ln(self.spatial_fc(hp)))

        c_patch = x_in[:, :, GRID_HALF - 1:GRID_HALF + 2, GRID_HALF - 1:GRID_HALF + 2].flatten(1)
        cp = F.silu(self.center_ln(self.center_fc(c_patch)))

        v1 = F.silu(self.vec_ln1(self.vec_fc1(vec)))
        vp = F.silu(self.vec_ln2(self.vec_fc2(v1)))

        return F.silu(self.fuse_ln(self.fuse_fc(torch.cat([sp, cp, vp], dim=-1))))

    def forward_step(
        self,
        grid: torch.Tensor,
        vec: torch.Tensor,
        h_prev: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fu = self.encode(grid, vec)
        _, h_n = self.gru(fu.unsqueeze(1), h_prev.unsqueeze(0))
        h_new = h_n.squeeze(0)
        ah = F.silu(self.actor_ln1(self.actor_fc1(h_new)))
        logits = self.actor_out(ah)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), MASK_LOGIT_FILL)
        ch = F.silu(self.critic_ln1(self.critic_fc1(h_new)))
        val = self.critic_out(ch).squeeze(-1)
        return logits, val, h_new

    def forward_packed_sequence(
        self,
        grids_flat: torch.Tensor,
        vecs_flat: torch.Tensor,
        valid_flat_idx: torch.Tensor,
        batch_size: int,
        max_len: int,
        masks: Optional[torch.Tensor] = None,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast packed forward: encodes ONLY valid timesteps (transferred in float16 -> float32 on GPU),
        scatters into (B, T, FUSE_DIM), and runs fused nn.GRU in one kernel!"""
        g_f32 = grids_flat.float() if grids_flat.dtype != torch.float32 else grids_flat
        v_f32 = vecs_flat.float() if vecs_flat.dtype != torch.float32 else vecs_flat
        fu_valid = self.encode(g_f32, v_f32)
        fu_flat = torch.zeros((batch_size * max_len, FUSE_DIM), device=fu_valid.device, dtype=fu_valid.dtype)
        if valid_flat_idx.numel() > 0:
            fu_flat.index_copy_(0, valid_flat_idx, fu_valid)
        fu = fu_flat.reshape(batch_size, max_len, FUSE_DIM)
        h0_3d = torch.zeros((1, batch_size, HIDDEN_DIM), device=fu.device, dtype=fu.dtype) if h0 is None else h0.unsqueeze(0)
        h_seq, h_last = self.gru(fu, h0_3d)
        ah = F.silu(self.actor_ln1(self.actor_fc1(h_seq)))
        logits = self.actor_out(ah)
        if masks is not None:
            logits = logits.masked_fill(~masks.bool(), MASK_LOGIT_FILL)
        ch = F.silu(self.critic_ln1(self.critic_fc1(h_seq)))
        vals = self.critic_out(ch).squeeze(-1)
        return logits, vals, h_last.squeeze(0)

    def forward_sequence(
        self,
        grids: torch.Tensor,
        vecs: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        h0: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward a sequence batch: grids[B, T, 25, 21, 21], vecs[B, T, 64] -> logits[B, T, A], vals[B, T], h_last[B, H].

        When `valid` [B, T] is provided, runs the expensive Conv2d encoder ONLY on valid (non-padded)
        timesteps (~6x speedup on variable-length combat encounters!) and uses fused nn.GRU.
        """
        B, T = grids.shape[:2]
        if valid is not None:
            vb = valid.bool().reshape(B * T)
            fu_flat = torch.zeros((B * T, FUSE_DIM), device=grids.device, dtype=torch.float32)
            if vb.any():
                g_flat = grids.reshape(B * T, *grids.shape[2:])[vb].float()
                v_flat = vecs.reshape(B * T, VEC_DIM)[vb].float()
                fu_flat[vb] = self.encode(g_flat, v_flat)
            fu = fu_flat.reshape(B, T, FUSE_DIM)
        else:
            fu = self.encode(grids.reshape(B * T, *grids.shape[2:]).float(), vecs.reshape(B * T, VEC_DIM).float()).reshape(B, T, FUSE_DIM)
        h0_3d = torch.zeros((1, B, HIDDEN_DIM), device=fu.device, dtype=fu.dtype) if h0 is None else h0.unsqueeze(0)
        h_seq, h_last = self.gru(fu, h0_3d)
        ah = F.silu(self.actor_ln1(self.actor_fc1(h_seq)))
        logits = self.actor_out(ah)
        if masks is not None:
            logits = logits.masked_fill(~masks.bool(), MASK_LOGIT_FILL)
        ch = F.silu(self.critic_ln1(self.critic_fc1(h_seq)))
        vals = self.critic_out(ch).squeeze(-1)
        return logits, vals, h_last.squeeze(0)

    def export_numpy(self) -> NumpyPreSokoCombatPolicy:
        with torch.no_grad():
            tbl = self.fused_monster_table().detach().cpu().numpy().astype(np.float32)
            sd: Dict[str, np.ndarray] = {
                'mon_fused_table': tbl,
                'conv_stem_w': self.conv_stem.weight.detach().cpu().numpy().astype(np.float32),
                'conv_stem_b': self.conv_stem.bias.detach().cpu().numpy().astype(np.float32),
                'res1a_w': self.res1a.weight.detach().cpu().numpy().astype(np.float32),
                'res1a_b': self.res1a.bias.detach().cpu().numpy().astype(np.float32),
                'res1b_w': self.res1b.weight.detach().cpu().numpy().astype(np.float32),
                'res1b_b': self.res1b.bias.detach().cpu().numpy().astype(np.float32),
                'down1_w': self.down1.weight.detach().cpu().numpy().astype(np.float32),
                'down1_b': self.down1.bias.detach().cpu().numpy().astype(np.float32),
                'res2a_w': self.res2a.weight.detach().cpu().numpy().astype(np.float32),
                'res2a_b': self.res2a.bias.detach().cpu().numpy().astype(np.float32),
                'res2b_w': self.res2b.weight.detach().cpu().numpy().astype(np.float32),
                'res2b_b': self.res2b.bias.detach().cpu().numpy().astype(np.float32),
                'se2_fc1_w': self.se2_fc1.weight.detach().cpu().numpy().astype(np.float32),
                'se2_fc1_b': self.se2_fc1.bias.detach().cpu().numpy().astype(np.float32),
                'se2_fc2_w': self.se2_fc2.weight.detach().cpu().numpy().astype(np.float32),
                'se2_fc2_b': self.se2_fc2.bias.detach().cpu().numpy().astype(np.float32),
                'down2_w': self.down2.weight.detach().cpu().numpy().astype(np.float32),
                'down2_b': self.down2.bias.detach().cpu().numpy().astype(np.float32),
                'res3a_w': self.res3a.weight.detach().cpu().numpy().astype(np.float32),
                'res3a_b': self.res3a.bias.detach().cpu().numpy().astype(np.float32),
                'res3b_w': self.res3b.weight.detach().cpu().numpy().astype(np.float32),
                'res3b_b': self.res3b.bias.detach().cpu().numpy().astype(np.float32),
                'se3_fc1_w': self.se3_fc1.weight.detach().cpu().numpy().astype(np.float32),
                'se3_fc1_b': self.se3_fc1.bias.detach().cpu().numpy().astype(np.float32),
                'se3_fc2_w': self.se3_fc2.weight.detach().cpu().numpy().astype(np.float32),
                'se3_fc2_b': self.se3_fc2.bias.detach().cpu().numpy().astype(np.float32),
                'proj_1x1_w': self.proj_1x1.weight.detach().cpu().numpy().astype(np.float32),
                'proj_1x1_b': self.proj_1x1.bias.detach().cpu().numpy().astype(np.float32),
                'spatial_fc_w': self.spatial_fc.weight.detach().cpu().numpy().astype(np.float32),
                'spatial_fc_b': self.spatial_fc.bias.detach().cpu().numpy().astype(np.float32),
                'spatial_ln_w': self.spatial_ln.weight.detach().cpu().numpy().astype(np.float32),
                'spatial_ln_b': self.spatial_ln.bias.detach().cpu().numpy().astype(np.float32),
                'center_fc_w': self.center_fc.weight.detach().cpu().numpy().astype(np.float32),
                'center_fc_b': self.center_fc.bias.detach().cpu().numpy().astype(np.float32),
                'center_ln_w': self.center_ln.weight.detach().cpu().numpy().astype(np.float32),
                'center_ln_b': self.center_ln.bias.detach().cpu().numpy().astype(np.float32),
                'vec_fc1_w': self.vec_fc1.weight.detach().cpu().numpy().astype(np.float32),
                'vec_fc1_b': self.vec_fc1.bias.detach().cpu().numpy().astype(np.float32),
                'vec_ln1_w': self.vec_ln1.weight.detach().cpu().numpy().astype(np.float32),
                'vec_ln1_b': self.vec_ln1.bias.detach().cpu().numpy().astype(np.float32),
                'vec_fc2_w': self.vec_fc2.weight.detach().cpu().numpy().astype(np.float32),
                'vec_fc2_b': self.vec_fc2.bias.detach().cpu().numpy().astype(np.float32),
                'vec_ln2_w': self.vec_ln2.weight.detach().cpu().numpy().astype(np.float32),
                'vec_ln2_b': self.vec_ln2.bias.detach().cpu().numpy().astype(np.float32),
                'fuse_fc_w': self.fuse_fc.weight.detach().cpu().numpy().astype(np.float32),
                'fuse_fc_b': self.fuse_fc.bias.detach().cpu().numpy().astype(np.float32),
                'fuse_ln_w': self.fuse_ln.weight.detach().cpu().numpy().astype(np.float32),
                'fuse_ln_b': self.fuse_ln.bias.detach().cpu().numpy().astype(np.float32),
                'gru_w_ih': self.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float32),
                'gru_b_ih': self.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float32),
                'gru_w_hh': self.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float32),
                'gru_b_hh': self.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float32),
                'actor_fc1_w': self.actor_fc1.weight.detach().cpu().numpy().astype(np.float32),
                'actor_fc1_b': self.actor_fc1.bias.detach().cpu().numpy().astype(np.float32),
                'actor_ln1_w': self.actor_ln1.weight.detach().cpu().numpy().astype(np.float32),
                'actor_ln1_b': self.actor_ln1.bias.detach().cpu().numpy().astype(np.float32),
                'actor_out_w': self.actor_out.weight.detach().cpu().numpy().astype(np.float32),
                'actor_out_b': self.actor_out.bias.detach().cpu().numpy().astype(np.float32),
                'critic_fc1_w': self.critic_fc1.weight.detach().cpu().numpy().astype(np.float32),
                'critic_fc1_b': self.critic_fc1.bias.detach().cpu().numpy().astype(np.float32),
                'critic_ln1_w': self.critic_ln1.weight.detach().cpu().numpy().astype(np.float32),
                'critic_ln1_b': self.critic_ln1.bias.detach().cpu().numpy().astype(np.float32),
                'critic_out_w': self.critic_out.weight.detach().cpu().numpy().astype(np.float32),
                'critic_out_b': self.critic_out.bias.detach().cpu().numpy().astype(np.float32),
                'schema_sha256': np.array(SCHEMA_SHA256),
            }
            return NumpyPreSokoCombatPolicy(sd)

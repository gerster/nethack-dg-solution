"""PyTorch recurrent IMPALA-ResNet-SE + Species Embeddings + Center-Skip + GRU-512 Actor-Critic (~5.99M params).

Training only; NEVER imported by AutoAscend evaluation code (which uses NumpySoko41Policy).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import NUM_ACTIONS
from .features import (
    CONV_IN_CHANNELS,
    GRID_CHANNELS,
    GRID_CONT_CHANNELS,
    GRID_HALF,
    GRID_SIZE,
    GRID_SPECIES_CHANNEL,
    MON_EMB_DIM,
    MON_VOCAB_SIZE,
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
    WEIGHTS_SCHEMA_SHA256,
)


def _ortho_init(layer: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class Soko41ActorCritic(nn.Module):
    """~5.99M-param IMPALA-ResNet-SE (21x21, 30ch + 16d species emb = 46ch) + 3x3 Center-Skip + GRU-512."""

    def __init__(self) -> None:
        super().__init__()
        # Lossless monster species embedding (0=none padding_idx, 1..381=mnum+1, 382=I, 383=Warning)
        self.mon_emb = nn.Embedding(MON_VOCAB_SIZE, MON_EMB_DIM, padding_idx=0)

        # Stage 1: 21x21 @(30 + 16 = 46 -> 96)
        self.conv_stem = nn.Conv2d(CONV_IN_CHANNELS, C1, kernel_size=3, stride=1, padding=1)
        self.res1a = nn.Conv2d(C1, C1, kernel_size=3, stride=1, padding=1)
        self.res1b = nn.Conv2d(C1, C1, kernel_size=3, stride=1, padding=1)

        # Stage 2: 11x11 @192 + SE(192->48->192)
        self.down1 = nn.Conv2d(C1, C2, kernel_size=3, stride=2, padding=1)
        self.res2a = nn.Conv2d(C2, C2, kernel_size=3, stride=1, padding=1)
        self.res2b = nn.Conv2d(C2, C2, kernel_size=3, stride=1, padding=1)
        self.se2_fc1 = nn.Linear(C2, SE2_RED)
        self.se2_fc2 = nn.Linear(SE2_RED, C2)

        # Stage 3: 6x6 @256 + SE(256->64->256) -> 1x1 proj @64 -> 2304 -> 384
        self.down2 = nn.Conv2d(C2, C3, kernel_size=3, stride=2, padding=1)
        self.res3a = nn.Conv2d(C3, C3, kernel_size=3, stride=1, padding=1)
        self.res3b = nn.Conv2d(C3, C3, kernel_size=3, stride=1, padding=1)
        self.se3_fc1 = nn.Linear(C3, SE3_RED)
        self.se3_fc2 = nn.Linear(SE3_RED, C3)
        self.proj_1x1 = nn.Conv2d(C3, PROJ_C, kernel_size=1, stride=1, padding=0)

        self.spatial_fc = nn.Linear(PROJ_C * 6 * 6, SPATIAL_DIM)
        self.spatial_ln = nn.LayerNorm(SPATIAL_DIM, eps=1e-5)

        # Un-downsampled 3x3 hero center-ring skip (46*9 = 414 -> 128)
        self.center_fc = nn.Linear(CONV_IN_CHANNELS * 9, CENTER_DIM)
        self.center_ln = nn.LayerNorm(CENTER_DIM, eps=1e-5)

        # 2-layer Vector MLP: 76 -> 256 -> 256
        self.vec_fc1 = nn.Linear(VEC_DIM, VEC_HIDDEN_DIM)
        self.vec_ln1 = nn.LayerNorm(VEC_HIDDEN_DIM, eps=1e-5)
        self.vec_fc2 = nn.Linear(VEC_HIDDEN_DIM, VEC_HIDDEN_DIM)
        self.vec_ln2 = nn.LayerNorm(VEC_HIDDEN_DIM, eps=1e-5)

        # Fusion + GRU-512
        self.fuse_fc = nn.Linear(SPATIAL_DIM + CENTER_DIM + VEC_HIDDEN_DIM, FUSE_DIM)
        self.fuse_ln = nn.LayerNorm(FUSE_DIM, eps=1e-5)
        self.gru = nn.GRUCell(FUSE_DIM, HIDDEN_DIM)

        # Decoupled 2-layer Actor & Critic heads
        self.actor_fc1 = nn.Linear(HIDDEN_DIM, HEAD_HIDDEN_DIM)
        self.actor_ln1 = nn.LayerNorm(HEAD_HIDDEN_DIM, eps=1e-5)
        self.actor_out = nn.Linear(HEAD_HIDDEN_DIM, NUM_ACTIONS)

        self.critic_fc1 = nn.Linear(HIDDEN_DIM, HEAD_HIDDEN_DIM)
        self.critic_ln1 = nn.LayerNorm(HEAD_HIDDEN_DIM, eps=1e-5)
        self.critic_out = nn.Linear(HEAD_HIDDEN_DIM, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.mon_emb.weight, mean=0.0, std=0.05)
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
        nn.init.orthogonal_(self.gru.weight_ih, gain=1.0)
        nn.init.orthogonal_(self.gru.weight_hh, gain=1.0)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        _ortho_init(self.actor_out, gain=0.05)
        _ortho_init(self.critic_out, gain=1.0)

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        """Parameters trained exclusively during Critic Warmup."""
        yield from self.critic_fc1.parameters()
        yield from self.critic_ln1.parameters()
        yield from self.critic_out.parameters()

    def _encode_fused(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        """Encode flattened batch (N, 31, 21, 21) + (N, 76) -> fused features (N, 512)."""
        # Slice ch0..29 continuous channels + embed lossless ch30 species IDs (0..383) -> 46 channels
        g_cont = grid[:, :GRID_CONT_CHANNELS]
        mon_ids = torch.clamp(grid[:, GRID_SPECIES_CHANNEL].float().round().long(), 0, MON_VOCAB_SIZE - 1)
        mon_e = self.mon_emb(mon_ids).permute(0, 3, 1, 2).to(dtype=g_cont.dtype)
        x_in = torch.cat([g_cont, mon_e], dim=1)

        # Stage 1: 21x21 @(46 -> 96)
        x = self.conv_stem(x_in)
        x = x + self.res1b(F.relu(self.res1a(F.relu(x))))

        # Stage 2: 11x11 @192 + SE
        x = self.down1(F.relu(x))
        x = x + self.res2b(F.relu(self.res2a(F.relu(x))))
        s2 = x.mean(dim=(-2, -1))
        g2 = torch.sigmoid(self.se2_fc2(F.relu(self.se2_fc1(s2))))
        x = x * g2.unsqueeze(-1).unsqueeze(-1)

        # Stage 3: 6x6 @256 + SE -> 1x1 @64
        x = self.down2(F.relu(x))
        x = x + self.res3b(F.relu(self.res3a(F.relu(x))))
        s3 = x.mean(dim=(-2, -1))
        g3 = torch.sigmoid(self.se3_fc2(F.relu(self.se3_fc1(s3))))
        x = x * g3.unsqueeze(-1).unsqueeze(-1)

        p = F.relu(self.proj_1x1(F.relu(x)))
        sp = F.relu(self.spatial_ln(self.spatial_fc(p.reshape(p.shape[0], -1))))

        # Un-downsampled 3x3 center-ring skip (46*9 = 414 -> 128)
        c3 = x_in[:, :, GRID_HALF - 1:GRID_HALF + 2, GRID_HALF - 1:GRID_HALF + 2].reshape(x_in.shape[0], -1)
        cf = F.relu(self.center_ln(self.center_fc(c3)))

        # 2-layer Vector MLP
        vf = F.relu(self.vec_ln1(self.vec_fc1(vec)))
        vf = F.relu(self.vec_ln2(self.vec_fc2(vf)))

        fu = F.relu(self.fuse_ln(self.fuse_fc(torch.cat([sp, cf, vf], dim=-1))))
        return fu

    def _heads(
        self,
        h_feat: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ah = F.relu(self.actor_ln1(self.actor_fc1(h_feat)))
        logits = self.actor_out(ah).float()
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), MASK_LOGIT_FILL)
        ch = F.relu(self.critic_ln1(self.critic_fc1(h_feat)))
        values = self.critic_out(ch).float().squeeze(-1)
        return logits, values

    def forward_step(
        self,
        grid: torch.Tensor,
        vec: torch.Tensor,
        h: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = grid.shape[0]
        if h is None:
            h = torch.zeros((bsz, HIDDEN_DIM), dtype=grid.dtype, device=grid.device)
        fu = self._encode_fused(grid, vec)
        h_next = self.gru(fu, h)
        logits, values = self._heads(h_next, action_mask)
        return logits, values, h_next

    def forward_seq(
        self,
        grids: torch.Tensor,
        vecs: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        action_masks: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        h_resets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = grids.shape[:2]
        flat_g = grids.reshape(bsz * seq_len, GRID_CHANNELS, GRID_SIZE, GRID_SIZE)
        flat_v = vecs.reshape(bsz * seq_len, VEC_DIM)
        fused = self._encode_fused(flat_g, flat_v).reshape(bsz, seq_len, FUSE_DIM)

        h = torch.zeros((bsz, HIDDEN_DIM), dtype=grids.dtype, device=grids.device) if h0 is None else h0
        hs = []
        for t in range(seq_len):
            if t > 0:
                reset_t = None
                if dones is not None:
                    reset_t = dones[:, t - 1].bool()
                if h_resets is not None:
                    hr_t = h_resets[:, t].bool()
                    reset_t = hr_t if reset_t is None else (reset_t | hr_t)
                if reset_t is not None:
                    h = h * (1.0 - reset_t.to(h.dtype)).unsqueeze(-1)
            elif h_resets is not None:
                h = h * (1.0 - h_resets[:, 0].to(h.dtype)).unsqueeze(-1)
            h = self.gru(fused[:, t, :], h)
            hs.append(h)

        h_seq = torch.stack(hs, dim=1)
        logits, values = self._heads(h_seq, action_masks)
        return logits, values, h

    def forward(
        self,
        grids: torch.Tensor,
        vecs: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        action_masks: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        h_resets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_seq(grids, vecs, h0=h0, action_masks=action_masks, dones=dones, h_resets=h_resets)

    _PT_TO_NP_MAP = {
        'mon_emb.weight': 'mon_emb_w',
        'conv_stem.weight': 'conv_stem_w', 'conv_stem.bias': 'conv_stem_b',
        'res1a.weight': 'res1a_w', 'res1a.bias': 'res1a_b',
        'res1b.weight': 'res1b_w', 'res1b.bias': 'res1b_b',
        'down1.weight': 'down1_w', 'down1.bias': 'down1_b',
        'res2a.weight': 'res2a_w', 'res2a.bias': 'res2a_b',
        'res2b.weight': 'res2b_w', 'res2b.bias': 'res2b_b',
        'se2_fc1.weight': 'se2_fc1_w', 'se2_fc1.bias': 'se2_fc1_b',
        'se2_fc2.weight': 'se2_fc2_w', 'se2_fc2.bias': 'se2_fc2_b',
        'down2.weight': 'down2_w', 'down2.bias': 'down2_b',
        'res3a.weight': 'res3a_w', 'res3a.bias': 'res3a_b',
        'res3b.weight': 'res3b_w', 'res3b.bias': 'res3b_b',
        'se3_fc1.weight': 'se3_fc1_w', 'se3_fc1.bias': 'se3_fc1_b',
        'se3_fc2.weight': 'se3_fc2_w', 'se3_fc2.bias': 'se3_fc2_b',
        'proj_1x1.weight': 'proj_1x1_w', 'proj_1x1.bias': 'proj_1x1_b',
        'spatial_fc.weight': 'spatial_fc_w', 'spatial_fc.bias': 'spatial_fc_b',
        'spatial_ln.weight': 'spatial_ln_w', 'spatial_ln.bias': 'spatial_ln_b',
        'center_fc.weight': 'center_fc_w', 'center_fc.bias': 'center_fc_b',
        'center_ln.weight': 'center_ln_w', 'center_ln.bias': 'center_ln_b',
        'vec_fc1.weight': 'vec_fc1_w', 'vec_fc1.bias': 'vec_fc1_b',
        'vec_ln1.weight': 'vec_ln1_w', 'vec_ln1.bias': 'vec_ln1_b',
        'vec_fc2.weight': 'vec_fc2_w', 'vec_fc2.bias': 'vec_fc2_b',
        'vec_ln2.weight': 'vec_ln2_w', 'vec_ln2.bias': 'vec_ln2_b',
        'fuse_fc.weight': 'fuse_fc_w', 'fuse_fc.bias': 'fuse_fc_b',
        'fuse_ln.weight': 'fuse_ln_w', 'fuse_ln.bias': 'fuse_ln_b',
        'gru.weight_ih': 'gru_w_ih', 'gru.weight_hh': 'gru_w_hh',
        'gru.bias_ih': 'gru_b_ih', 'gru.bias_hh': 'gru_b_hh',
        'actor_fc1.weight': 'actor_fc1_w', 'actor_fc1.bias': 'actor_fc1_b',
        'actor_ln1.weight': 'actor_ln1_w', 'actor_ln1.bias': 'actor_ln1_b',
        'actor_out.weight': 'actor_out_w', 'actor_out.bias': 'actor_out_b',
        'critic_fc1.weight': 'critic_fc1_w', 'critic_fc1.bias': 'critic_fc1_b',
        'critic_ln1.weight': 'critic_ln1_w', 'critic_ln1.bias': 'critic_ln1_b',
        'critic_out.weight': 'critic_out_w', 'critic_out.bias': 'critic_out_b',
    }

    def export_numpy_dict(self) -> Dict[str, np.ndarray]:
        sd = self.state_dict()
        out: Dict[str, np.ndarray] = {'schema_sha256': np.array(WEIGHTS_SCHEMA_SHA256)}
        for pt_k, np_k in self._PT_TO_NP_MAP.items():
            out[np_k] = sd[pt_k].detach().cpu().numpy().astype(np.float32, copy=True)
        return out

    def export_to_numpy_npz(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **self.export_numpy_dict())
        return out

    def _expand_input_state_dict(self, sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Net2WiderNet zero-init expansion of input layers if loading fewer channels/vec dims."""
        cur = self.state_dict()
        out = dict(sd)
        if 'mon_emb.weight' not in out and 'mon_emb.weight' in cur:
            out['mon_emb.weight'] = torch.zeros_like(cur['mon_emb.weight'])
        for k in ('conv_stem.weight', 'center_fc.weight', 'vec_fc1.weight'):
            if k in out and k in cur and out[k].shape != cur[k].shape:
                src = out[k]
                tgt = cur[k]
                if k == 'conv_stem.weight' and src.shape[0] == tgt.shape[0] and src.shape[2:] == tgt.shape[2:] and src.shape[1] < tgt.shape[1]:
                    w_new = torch.zeros_like(tgt)
                    w_new[:, :src.shape[1], :, :] = src
                    out[k] = w_new
                elif k in ('center_fc.weight', 'vec_fc1.weight') and src.shape[0] == tgt.shape[0] and src.shape[1] < tgt.shape[1]:
                    w_new = torch.zeros_like(tgt)
                    w_new[:, :src.shape[1]] = src
                    out[k] = w_new
        return out

    def load_state_dict_compat(self, sd: Dict[str, torch.Tensor], *, allow_input_expand: bool = False) -> None:
        if allow_input_expand:
            sd = self._expand_input_state_dict(sd)
        self.load_state_dict(sd, strict=True)

    def load_from_numpy_dict(
        self,
        weights: Dict[str, np.ndarray],
        *,
        allow_input_expand: bool = False,
    ) -> None:
        sd = self.state_dict()
        loaded: Dict[str, torch.Tensor] = {}
        for pt_k, np_k in self._PT_TO_NP_MAP.items():
            if np_k not in weights:
                if allow_input_expand and pt_k == 'mon_emb.weight':
                    continue
                raise KeyError(f'Missing weight {np_k!r}')
            loaded[pt_k] = torch.from_numpy(np.asarray(weights[np_k], dtype=np.float32)).to(sd[pt_k].device)
        self.load_state_dict_compat(loaded, allow_input_expand=allow_input_expand)

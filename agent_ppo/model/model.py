#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Neural network model for Gorge Chase PPO.
峡谷追猎 PPO 神经网络模型（混合 CNN + MLP 架构）。

结构：
    CNN 分支：处理 4×21×21 局部地图（带池化） → map_embed (256D)
    MLP 分支：处理 106D 标量特征，按实体拆分编码再融合 → scalar_embed (128D)
    怪物融合：共享编码后 sum pool（置换不变）
        融合层：[map_embed, scalar_embed] → 256D → 128D（含 LayerNorm）
        Actor 分支：共享编码器 + 融合层 + actor_head
        Critic 分支：共享 Actor 融合特征 + critic_head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from agent_ppo.conf.conf import Config


def make_fc(in_f, out_f, gain=1.0):
    fc = nn.Linear(in_f, out_f)
    nn.init.orthogonal_(fc.weight.data, gain=gain)
    nn.init.zeros_(fc.bias.data)
    return fc


def make_conv(in_c, out_c, kernel, padding=0):
    conv = nn.Conv2d(in_c, out_c, kernel, padding=padding)
    nn.init.orthogonal_(conv.weight.data)
    nn.init.zeros_(conv.bias.data)
    return conv


class MapCNN(nn.Module):
    """处理 4×21×21 局部地图的 CNN 分支（带池化，参数量从 ~7.2M 降至 ~0.3M）。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            make_conv(Config.MAP_CHANNELS, 32, 3, padding=1),
            nn.ReLU(),
            make_conv(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 21 → 10
            make_conv(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(3),             # → 128×3×3
        )
        self.fc = nn.Sequential(
            make_fc(128 * 3 * 3, 256),
            nn.ReLU(),
        )

    def forward(self, x):
        h = self.net(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class HeroEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            make_fc(Config.HERO_FEAT_DIM, 64), nn.ReLU(),
            make_fc(64, 64), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MonsterEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            make_fc(Config.MONSTER_FEAT_DIM, 64), nn.ReLU(),
            make_fc(64, 64), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class TreasureEncoder(nn.Module):
    """对每个宝箱编码后用注意力聚合。"""

    def __init__(self):
        super().__init__()
        self.item_enc = nn.Sequential(
            make_fc(Config.TREASURE_FEAT_DIM, 32), nn.ReLU(),
            make_fc(32, 32), nn.ReLU(),
        )
        self.attn_fc = make_fc(32, 1)

    def forward(self, x):
        # x: (B, MAX_TREASURES * TREASURE_FEAT_DIM)
        B = x.size(0)
        x = x.view(B, Config.MAX_TREASURES, Config.TREASURE_FEAT_DIM)
        emb = self.item_enc(x)               # (B, K, 32)
        attn_logits = self.attn_fc(emb)      # (B, K, 1)
        # 用第一维（is_available）作为掩码
        mask = x[:, :, 0:1]                  # (B, K, 1)
        attn_logits = attn_logits - 1e9 * (1.0 - mask)
        attn_w = torch.softmax(attn_logits, dim=1)
        out = (attn_w * emb).sum(dim=1)      # (B, 32)
        return out


class SkillEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            make_fc(Config.SKILL_FEAT_DIM, 32), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ProgressEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            make_fc(Config.PROGRESS_FEAT_DIM, 16), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Model(nn.Module):
    """混合架构：CNN (地图) + 分支 MLP (实体) + 融合层 + Actor/Critic 双头。"""

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_hybrid"
        self.device = device

        # CNN 分支
        self.map_cnn = MapCNN()          # → 256D

        # 标量实体分支
        self.hero_enc = HeroEncoder()          # → 64D
        self.monster_enc = MonsterEncoder()    # → 64D (共享权重，用于2只怪)
        self.treasure_enc = TreasureEncoder()  # → 32D
        self.skill_enc = SkillEncoder()        # → 32D
        self.progress_enc = ProgressEncoder()  # → 16D

        # 怪物融合（共享编码后 sum pool，置换不变）
        # scalar 合并维度: hero(64) + monster_pool(64) + trea(32) + skill(32) + prog(16) + temporal(8) = 216D
        scalar_merge_dim = 64 + 64 + 32 + 32 + 16 + Config.TEMPORAL_FEAT_DIM
        self.scalar_fc = nn.Sequential(
            make_fc(scalar_merge_dim, 256), nn.ReLU(),
            make_fc(256, 128), nn.ReLU(),
        )

        # 融合层：256(map) + 128(scalar) → 256 → 128
        self.fusion = nn.Sequential(
            make_fc(256 + 128, 256), nn.LayerNorm(256), nn.ReLU(),
            make_fc(256, 128), nn.LayerNorm(128), nn.ReLU(),
        )

        # Actor 头 (16 动作)
        self.actor_head = make_fc(128, Config.ACTION_NUM, gain=0.01)

        # Critic 头：使用 Actor 融合特征作为输入。
        self.critic_head = nn.Sequential(
            make_fc(128, 64), nn.ReLU(),
            make_fc(64, Config.VALUE_NUM, gain=1.0),
        )

        # 特征切分索引（标量部分）
        self._hero_end = Config.HERO_FEAT_DIM
        self._m1_end = self._hero_end + Config.MONSTER_FEAT_DIM
        self._m2_end = self._m1_end + Config.MONSTER_FEAT_DIM
        self._trea_end = self._m2_end + Config.TREASURE_FEAT_DIM * Config.MAX_TREASURES
        self._skill_end = self._trea_end + Config.SKILL_FEAT_DIM
        self._prog_end = self._skill_end + Config.PROGRESS_FEAT_DIM
        self._temporal_end = self._prog_end + Config.TEMPORAL_FEAT_DIM

    def forward(self, obs, map_obs, inference=False):
        """
        obs:     (B, DIM_OF_OBSERVATION=106)
        map_obs: (B, MAP_CHANNELS*MAP_SIZE*MAP_SIZE) or (B, C, H, W)
        """
        B = obs.size(0)

        # ---- CNN 分支 ----
        if map_obs.dim() == 2:
            # 展平存储，需要 reshape
            map_obs = map_obs.view(B, Config.MAP_CHANNELS, Config.MAP_SIZE, Config.MAP_SIZE)
        map_embed = self.map_cnn(map_obs)   # (B, 256)

        # ---- 标量实体分支 ----
        hero_x = obs[:, :self._hero_end]
        m1_x = obs[:, self._hero_end:self._m1_end]
        m2_x = obs[:, self._m1_end:self._m2_end]
        trea_x = obs[:, self._m2_end:self._trea_end]
        skill_x = obs[:, self._trea_end:self._skill_end]
        prog_x = obs[:, self._skill_end:self._prog_end]
        temporal_x = obs[:, self._prog_end:self._temporal_end]

        hero_emb = self.hero_enc(hero_x)                           # (B, 64)
        m1_emb = self.monster_enc(m1_x)                           # (B, 64)
        m2_emb = self.monster_enc(m2_x)                           # (B, 64)
        monster_emb = m1_emb + m2_emb                              # sum pool: (B, 64), 置换不变
        trea_emb = self.treasure_enc(trea_x)                       # (B, 32)
        skill_emb = self.skill_enc(skill_x)                        # (B, 32)
        prog_emb = self.progress_enc(prog_x)                       # (B, 16)

        scalar_cat = torch.cat([hero_emb, monster_emb, trea_emb, skill_emb, prog_emb, temporal_x], dim=1)
        scalar_embed = self.scalar_fc(scalar_cat)                  # (B, 128)

        # ---- 融合 ----
        fused = self.fusion(torch.cat([map_embed, scalar_embed], dim=1))  # (B, 128)

        # ---- Actor 输出 ----
        logits = self.actor_head(fused)   # (B, 16)

        # ---- Critic 输出（共享 Actor 融合特征） ----
        value = self.critic_head(fused)                      # (B, 1)

        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()

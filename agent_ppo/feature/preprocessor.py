#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Feature preprocessor and reward design for Gorge Chase PPO.
峡谷追猎 PPO 特征预处理与奖励设计。

特征布局（标量部分共106维）：
    英雄(12) + 怪物1(8) + 怪物2(8) + 宝箱(10×6=60) + buff/技能(6) + 进度(4) + 时序(8)

地图部分（4通道×21×21）单独作为 CNN 输入。
"""

import numpy as np
from collections import deque

from agent_ppo.conf.conf import Config

# -----------------------------------------------------------------------
# 常量
# -----------------------------------------------------------------------
MAP_SIZE = 128.0
MAX_MONSTER_SPEED = 5.0
MAX_FLASH_CD = 2000.0
MAX_BUFF_DURATION = 50.0
MAX_BUFF_CD = 500.0
MAP_DIAG = MAP_SIZE * 1.41421356

# 危险距离阈值（格数）
DANGER_DIST_PRE = 5.0
DANGER_DIST_POST = 8.0

# 死角检测
DEAD_END_THRESHOLD = 2

# 重复探索
REVISIT_WINDOW = 30
REVISIT_RATIO_THRESH = 0.6

# 闪现有效判定：拉距离超过此值才算有效
FLASH_EFFECTIVE_DIST = 5.0

# 安全距离：超过该距离后，怪物拉距不再额外给正奖励，避免“安全区原地刷分”
SAFE_MONSTER_REWARD_DIST = 15.0

# 非危险时闪现惩罚阈值与系数
NON_DANGER_FLASH_DIST_PRE = 12.0
NON_DANGER_FLASH_DIST_POST = 15.0
NON_DANGER_FLASH_PENALTY_PRE = 0.20
NON_DANGER_FLASH_PENALTY_POST = 0.30

# 闪现撞墙重罚
FLASH_WALL_PENALTY = 1.0

# 8个移动方向的 (dcol, drow)
MOVE_DIRS = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]

# 距离桶 → 实际格数中点（用于视野外怪物距离估计）
DIST_BUCKET_MIDPOINT = {0: 15, 1: 45, 2: 75, 3: 105, 4: 135, 5: 160}


def _norm(v, v_max, v_min=0.0):
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


def _rel_dir_sincos(dx, dz):
    angle = np.arctan2(float(dz), float(dx))
    return float(np.sin(angle)), float(np.cos(angle))


def _dir_code_to_sincos(dir_code):
    """将方位枚举（0-8）转为 sin/cos。"""
    angles = {0: 0, 1: 0, 2: -45, 3: -90, 4: -135, 5: 180, 6: 135, 7: 90, 8: 45}
    rad = np.deg2rad(angles.get(dir_code, 0))
    return float(np.sin(rad)), float(np.cos(rad))


class Preprocessor:
    def __init__(self):
        self._legal_action_key_warned = False
        self.reset()

    def reset(self, monster_speedup_cfg=500):
        """每局开始时重置状态。monster_speedup_cfg 由 workflow 传入实际配置。"""
        self.step_no = 0
        self.max_step = 1000
        self.monster_speedup_cfg = monster_speedup_cfg  # BUG FIX: 使用实际配置而非写死500

        self.last_min_monster_dist = 999.0
        self.pos_history = deque(maxlen=REVISIT_WINDOW)
        self.last_pos = None
        self.consecutive_stuck = 0          # 连续撞墙计数

        # BUG FIX: pre_flash_dist 改为"每步都记录上一步距离"，不再依赖flash可用性
        self.prev_step_dist = 999.0         # 上一步结束时的最近怪物距离
        self.last_flash_was_effective = False

        self.last_treasure_score = 0.0
        self.last_step_score = 0.0
        self.last_collected_buff = 0
        self.last_nearest_trea_dist = 999.0
        self.last_nearest_buff_dist = 999.0
        self.prev_monster_dists = [999.0, 999.0]
        self.prev_monster_positions = [None, None]
        self.prev_hero_pos = None
        self.prev_prev_hero_pos = None

        self.prev_step_was_stuck = False    # 上一步是否卡墙，用于穿墙脱困检测

        # 统计用（供 workflow 读取）
        self.flash_effective_count = 0
        self.flash_total_count = 0

    # -----------------------------------------------------------------------
    # 主入口
    # -----------------------------------------------------------------------
    def feature_process(self, env_obs, last_action):
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation.get("legal_action", None)
        if legal_act_raw is None:
            legal_act_raw = observation.get("legal_act", None)
        if legal_act_raw is None and not self._legal_action_key_warned:
            print(
                "[AGENT_WARN] legal action key missing in observation; "
                "fallback to all actions legal for this frame",
                flush=True,
            )
            self._legal_action_key_warned = True

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 1000)

        is_post_speedup = self._check_post_speedup(frame_state)
        # BUG FIX: 用实际配置计算剩余步数
        steps_to_speedup = max(0, self.monster_speedup_cfg - self.step_no)

        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        hx, hz = hero_pos["x"], hero_pos["z"]

        # 当前步位移（检测撞墙）
        is_stuck = False
        if self.last_pos is not None and self.last_pos[0] == hx and self.last_pos[1] == hz:
            is_stuck = True
            self.consecutive_stuck += 1
        else:
            self.consecutive_stuck = 0

        # ---- 各部分特征 ----
        hero_feat = self._hero_feat(hero, hx, hz, is_post_speedup, steps_to_speedup, is_stuck)
        monster_feats, monsters_raw = self._monster_feats(frame_state, hx, hz)
        treasure_feat = self._treasure_feat(frame_state, hx, hz)
        skill_feat = self._skill_feat(hero, env_info)
        progress_feat = self._progress_feat(is_post_speedup, steps_to_speedup)
        temporal_feat = self._temporal_feat(monsters_raw, hx, hz)

        scalar_feat = np.concatenate([
            hero_feat,          # 12
            monster_feats[0],   # 8
            monster_feats[1],   # 8
            treasure_feat,      # 60
            skill_feat,         # 6
            progress_feat,      # 4
            temporal_feat,      # 8
        ])  # 总 106

        map_feat = self._map_feat(map_info, frame_state, hx, hz)
        legal_action = self._parse_legal_action(legal_act_raw)

        # ---- 奖励 ----
        cur_min_dist = self._min_monster_dist(monsters_raw, hx, hz)
        reward = self._compute_reward(
            hx, hz, hero, env_info, frame_state, map_info,
            monsters_raw, cur_min_dist, is_post_speedup, is_stuck,
            last_action, legal_action, steps_to_speedup
        )

        # ---- 更新历史状态（在奖励计算之后）----
        self.prev_prev_hero_pos = self.prev_hero_pos
        self.prev_hero_pos = (hx, hz)
        self.prev_monster_dists = [m["dist"] if m is not None else 999.0 for m in monsters_raw]
        self.prev_monster_positions = [m["pos"] if m is not None else None for m in monsters_raw]
        self.last_pos = (hx, hz)
        self.pos_history.append((hx, hz))
        self.last_min_monster_dist = cur_min_dist
        # BUG FIX: 每步都记录当前距离作为"上一步距离"，供下一步闪现奖励使用
        self.prev_step_dist = cur_min_dist
        self.last_treasure_score = env_info.get("treasure_score", 0.0)
        self.last_step_score = env_info.get("step_score", 0.0)
        self.last_collected_buff = env_info.get("collected_buff", 0)
        self.prev_step_was_stuck = is_stuck

        return scalar_feat, map_feat, legal_action, reward

    # -----------------------------------------------------------------------
    # 英雄特征（12维）
    # -----------------------------------------------------------------------
    def _hero_feat(self, hero, hx, hz, is_post_speedup, steps_to_speedup, is_stuck):
        flash_cd = hero.get("flash_cooldown", 0)
        buff_remain = hero.get("buff_remaining_time", 0)
        collected = hero.get("treasure_collected_count", 0)
        consecutive_stuck_norm = _norm(float(self.consecutive_stuck), 10.0)

        return np.array([
            _norm(hx, MAP_SIZE),
            _norm(hz, MAP_SIZE),
            _norm(flash_cd, MAX_FLASH_CD),
            float(flash_cd == 0),                               # flash_ready
            _norm(buff_remain, MAX_BUFF_DURATION),
            float(buff_remain > 0),                             # has_buff
            _norm(float(hero.get("speed", 1)), 2.0, 1.0),
            float(is_post_speedup),
            _norm(steps_to_speedup, float(max(self.monster_speedup_cfg, 1))),
            _norm(collected, float(Config.MAX_TREASURES)),
            float(is_stuck),
            consecutive_stuck_norm,                             # 连续撞墙程度
        ], dtype=np.float32)

    # -----------------------------------------------------------------------
    # 怪物特征（8维 × 2）
    # -----------------------------------------------------------------------
    def _monster_feats(self, frame_state, hx, hz):
        monsters = list(frame_state.get("monsters", []))
        # 按距离排序，确保 monsters[0] 始终是最近的怪物（消除顺序不对称偏置）
        def _monster_dist(m):
            p = m["pos"]
            return (p["x"] - hx) ** 2 + (p["z"] - hz) ** 2
        monsters = sorted(monsters, key=_monster_dist)
        feats, raws = [], []
        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                mx, mz = m_pos["x"], m_pos["z"]
                speed = m.get("speed", 1)
                speed_norm = _norm(speed, MAX_MONSTER_SPEED)

                if is_in_view:
                    dx, dz = mx - hx, mz - hz
                    dist = float(np.sqrt(dx * dx + dz * dz))
                    sin_d, cos_d = _rel_dir_sincos(dx, dz)
                    feat = np.array([
                        1.0, 1.0,
                        _norm(dx, MAP_SIZE, -MAP_SIZE),
                        _norm(dz, MAP_SIZE, -MAP_SIZE),
                        sin_d, cos_d,
                        _norm(dist, MAP_DIAG),
                        speed_norm,
                    ], dtype=np.float32)
                    raws.append({"pos": (mx, mz), "dist": dist, "speed": speed})
                else:
                    # BUG FIX: 用桶中点做精确估计，而非直接用桶编号
                    bucket = m.get("hero_l2_distance", 5)
                    dist_est = float(DIST_BUCKET_MIDPOINT.get(bucket, 160))
                    dir_code = m.get("hero_relative_direction", 0)
                    sin_d, cos_d = _dir_code_to_sincos(dir_code)
                    feat = np.array([
                        1.0, 0.0,
                        sin_d * 0.5 + 0.5,
                        cos_d * 0.5 + 0.5,
                        sin_d, cos_d,
                        _norm(dist_est, MAP_DIAG),
                        speed_norm,
                    ], dtype=np.float32)
                    raws.append({"pos": (mx, mz), "dist": dist_est, "speed": speed})
                feats.append(feat)
            else:
                feats.append(np.zeros(8, dtype=np.float32))
                raws.append(None)
        return feats, raws

    # -----------------------------------------------------------------------
    # 宝箱特征（10 × 6 = 60维）
    # -----------------------------------------------------------------------
    def _treasure_feat(self, frame_state, hx, hz):
        organs = frame_state.get("organs", [])
        treasures = [o for o in organs if o.get("sub_type", 0) == 1 and o.get("status", 0) == 1]
        # 按距离排序，最近的排前面
        def _dist(o):
            p = o["pos"]
            return (p["x"] - hx) ** 2 + (p["z"] - hz) ** 2
        treasures = sorted(treasures, key=_dist)

        feat = np.zeros(Config.MAX_TREASURES * Config.TREASURE_FEAT_DIM, dtype=np.float32)
        for i, t in enumerate(treasures[:Config.MAX_TREASURES]):
            p = t["pos"]
            dx, dz = p["x"] - hx, p["z"] - hz
            dist = float(np.sqrt(dx * dx + dz * dz))
            sin_d, cos_d = _rel_dir_sincos(dx, dz)
            base = i * Config.TREASURE_FEAT_DIM
            feat[base:base + 6] = [
                1.0,
                _norm(dist, Config.TREASURE_DIST_NORM),
                _norm(dx, MAP_SIZE, -MAP_SIZE),
                _norm(dz, MAP_SIZE, -MAP_SIZE),
                sin_d,
                cos_d,
            ]
        return feat

    # -----------------------------------------------------------------------
    # Buff / 技能特征（6维）
    # -----------------------------------------------------------------------
    def _skill_feat(self, hero, env_info):
        flash_cd = hero.get("flash_cooldown", 0)
        buff_remain = hero.get("buff_remaining_time", 0)
        collected_buff = env_info.get("collected_buff", 0)
        total_buff = env_info.get("total_buff", 2)
        buff_refresh = env_info.get("buff_refresh_time", 200)
        return np.array([
            float(flash_cd == 0),
            _norm(flash_cd, MAX_FLASH_CD),
            float(buff_remain > 0),
            _norm(buff_remain, MAX_BUFF_DURATION),
            _norm(collected_buff, float(max(total_buff, 1)) * 10),
            _norm(buff_refresh, MAX_BUFF_CD),
        ], dtype=np.float32)

    # -----------------------------------------------------------------------
    # 进度特征（4维）
    # -----------------------------------------------------------------------
    def _progress_feat(self, is_post_speedup, steps_to_speedup):
        step_norm = _norm(self.step_no, self.max_step)
        remaining_ratio = 1.0 - step_norm
        speedup_cfg = float(max(self.monster_speedup_cfg, 1))
        return np.array([
            step_norm,
            remaining_ratio,
            float(is_post_speedup),
            _norm(steps_to_speedup, speedup_cfg),
        ], dtype=np.float32)

    # -----------------------------------------------------------------------
    # 时序特征（8维）
    # -----------------------------------------------------------------------
    def _temporal_feat(self, monsters_raw, hx, hz):
        feat = []
        for i in range(2):
            cur = monsters_raw[i]
            cur_dist = cur["dist"] if cur is not None else 999.0
            prev_dist = self.prev_monster_dists[i]
            dist_delta = prev_dist - cur_dist if prev_dist < 900.0 else 0.0
            feat.append(_norm(dist_delta, Config.MONSTER_DIST_NORM, -Config.MONSTER_DIST_NORM))

            prev_pos = self.prev_monster_positions[i]
            if cur is not None and prev_pos is not None:
                mx, mz = cur["pos"]
                pmx, pmz = prev_pos
                feat.append(_norm(mx - pmx, MAX_MONSTER_SPEED, -MAX_MONSTER_SPEED))
                feat.append(_norm(mz - pmz, MAX_MONSTER_SPEED, -MAX_MONSTER_SPEED))
            else:
                feat.extend([0.5, 0.5])

        avg_dx = 0.0
        avg_dz = 0.0
        if self.prev_hero_pos is not None:
            dx1 = float(hx - self.prev_hero_pos[0])
            dz1 = float(hz - self.prev_hero_pos[1])
            if self.prev_prev_hero_pos is not None:
                dx2 = float(self.prev_hero_pos[0] - self.prev_prev_hero_pos[0])
                dz2 = float(self.prev_hero_pos[1] - self.prev_prev_hero_pos[1])
                avg_dx = 0.5 * (dx1 + dx2)
                avg_dz = 0.5 * (dz1 + dz2)
            else:
                avg_dx = dx1
                avg_dz = dz1

        feat.append(_norm(avg_dx, MAP_SIZE, -MAP_SIZE))
        feat.append(_norm(avg_dz, MAP_SIZE, -MAP_SIZE))

        return np.array(feat, dtype=np.float32)

    # -----------------------------------------------------------------------
    # 地图特征（4通道 21×21）
    # -----------------------------------------------------------------------
    def _map_feat(self, map_info, frame_state, hx, hz):
        channels = np.zeros((Config.MAP_CHANNELS, Config.MAP_SIZE, Config.MAP_SIZE), dtype=np.float32)
        if map_info is None:
            return channels

        arr = np.array(map_info, dtype=np.float32)
        h, w = arr.shape
        channels[0, :h, :w] = np.clip(arr, 0, 1)

        center = Config.MAP_SIZE // 2
        monsters = frame_state.get("monsters", [])
        for m in monsters:
            if m.get("is_in_view", 0):
                p = m["pos"]
                rc = int(p["x"] - hx + center)
                rr = int(p["z"] - hz + center)
                if 0 <= rr < Config.MAP_SIZE and 0 <= rc < Config.MAP_SIZE:
                    channels[1, rr, rc] = 1.0

        organs = frame_state.get("organs", [])
        for o in organs:
            p = o["pos"]
            rc = int(p["x"] - hx + center)
            rr = int(p["z"] - hz + center)
            if 0 <= rr < Config.MAP_SIZE and 0 <= rc < Config.MAP_SIZE:
                if o.get("sub_type", 0) == 1 and o.get("status", 0) == 1:
                    channels[2, rr, rc] = 1.0
                elif o.get("sub_type", 0) == 2 and o.get("status", 0) == 1:
                    channels[3, rr, rc] = 1.0

        return channels

    # -----------------------------------------------------------------------
    # 合法动作掩码（16维）
    # -----------------------------------------------------------------------
    def _parse_legal_action(self, legal_act_raw):
        legal_action = [1] * 16
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool):
                for j in range(min(16, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            else:
                valid_set = {int(a) for a in legal_act_raw if int(a) < 16}
                legal_action = [1 if j in valid_set else 0 for j in range(16)]
        if sum(legal_action) == 0:
            legal_action = [1] * 16
        return legal_action

    # -----------------------------------------------------------------------
    # 奖励函数
    # 量级设计目标：单步奖励绝对值通常在 [-0.3, +0.3]，
    # 稀疏事件（拾取）±0.3~0.8，终局 ±10（由 workflow 叠加）
    # 对应 value 目标范围约 [-20, +30]，Critic 可正常拟合
    # -----------------------------------------------------------------------
    def _compute_reward(self, hx, hz, hero, env_info, frame_state, map_info,
                        monsters_raw, cur_min_dist, is_post_speedup, is_stuck,
                        last_action, legal_action, steps_to_speedup):
        reward = 0.0
        last_is_flash = (last_action is not None and last_action >= 8)

        # 1. 生存奖励
        reward += 0.02 if is_post_speedup else 0.01

        # 2. 步数分增量（每步 +0.005 × 1.5 ≈ 0.0075）
        cur_step_score = env_info.get("step_score", 0.0)
        reward += (cur_step_score - self.last_step_score) * 0.005

        # 3. 宝箱拾取（稀疏，最重要的正向信号）
        cur_treasure_score = env_info.get("treasure_score", 0.0)
        treasure_gain = cur_treasure_score - self.last_treasure_score
        got_treasure = treasure_gain > 0
        if got_treasure:
            reward += 0.8 if is_post_speedup else 1.0

        # 4. Buff 拾取（稀疏）
        cur_buff = env_info.get("collected_buff", 0)
        got_buff = cur_buff > self.last_collected_buff
        if got_buff:
            reward += 1.2 if is_post_speedup else 0.8

        # 5. 闪现路径上经过的宝箱和 buff 会被收集（环境规则），
        # 拾取奖励已由第 3/4 项覆盖，此处不额外奖励

        # 6. 怪物距离 shaping（安全距离截断，避免安全后继续“拉距刷分”）
        if self.last_min_monster_dist < 999.0:
            capped_cur = min(cur_min_dist, SAFE_MONSTER_REWARD_DIST)
            capped_last = min(self.last_min_monster_dist, SAFE_MONSTER_REWARD_DIST)
            delta = capped_cur - capped_last
            w = 0.15 if is_post_speedup else 0.08
            reward += w * (delta / Config.MONSTER_DIST_NORM)

        # 7. 宝箱接近 shaping（双向：接近奖、远离罚）
        nearest_trea_dist = self._nearest_treasure_dist(frame_state, hx, hz)
        danger = self._danger_level(cur_min_dist, is_post_speedup)
        trea_scale = max(0.1, 1.0 - danger)
        if self.last_nearest_trea_dist < 900.0 and nearest_trea_dist < 999.0:
            trea_delta = self.last_nearest_trea_dist - nearest_trea_dist
            reward += 0.06 * (trea_delta / Config.APPROACH_NORM) * trea_scale
        if 0.0 < nearest_trea_dist < 1.5:
            reward += 0.01 * trea_scale
        self.last_nearest_trea_dist = nearest_trea_dist

        # 8. Buff 接近 shaping（双向）
        nearest_buff_dist = self._nearest_buff_dist(frame_state, hx, hz)
        if nearest_buff_dist < 999.0:
            if self.last_nearest_buff_dist < 900.0:
                buff_delta = self.last_nearest_buff_dist - nearest_buff_dist
                reward += 0.06 * (buff_delta / Config.APPROACH_NORM) * trea_scale
            if 0.0 < nearest_buff_dist < 1.5:
                reward += 0.01 * trea_scale
        self.last_nearest_buff_dist = nearest_buff_dist

        # 9. 危险惩罚
        danger_thresh = DANGER_DIST_POST if is_post_speedup else DANGER_DIST_PRE
        if cur_min_dist < danger_thresh:
            penalty = (danger_thresh - cur_min_dist) / danger_thresh
            w = 0.15 if is_post_speedup else 0.06
            reward -= w * penalty

        # 10. 撞墙惩罚（轻微，避免过度压制运动）
        if is_stuck and last_action is not None and last_action < 8:
            base = 0.02 if is_post_speedup else 0.01
            reward -= base * min(self.consecutive_stuck, 3)

        # 11. 闪现撞墙（浪费冷却，重罚）
        if last_is_flash and is_stuck:
            reward -= FLASH_WALL_PENALTY

        # 12. 重复探索惩罚
        if len(self.pos_history) >= REVISIT_WINDOW:
            revisit_count = sum(1 for p in self.pos_history if p == (hx, hz))
            revisit_ratio = revisit_count / REVISIT_WINDOW
            if revisit_ratio > REVISIT_RATIO_THRESH:
                reward -= 0.01 * revisit_ratio

        # 13. 死角惩罚
        if map_info is not None:
            center = Config.MAP_SIZE // 2
            open_dirs = self._count_open_dirs(map_info, center, center)
            if open_dirs <= DEAD_END_THRESHOLD and cur_min_dist < 15:
                w = 0.03 if is_post_speedup else 0.008
                reward -= w * (DEAD_END_THRESHOLD - open_dirs + 1)

        # 14. 包夹惩罚
        if monsters_raw[0] is not None and monsters_raw[1] is not None:
            dist2 = monsters_raw[1]["dist"]
            if cur_min_dist < 12 and dist2 < 12:
                reward -= 0.04 if is_post_speedup else 0.01

        # 15. 第二只怪压力
        if monsters_raw[1] is not None:
            dist2 = monsters_raw[1]["dist"]
            if dist2 < 10 and is_post_speedup:
                reward -= 0.025 * (10 - dist2) / 10.0

        # 16. 闪现奖惩
        if last_is_flash:
            self.flash_total_count += 1
            dist_gained = cur_min_dist - self.prev_step_dist
            flash_pickup = got_treasure or got_buff

            # 穿墙脱困：上一步卡墙，闪现后成功移动脱困
            wall_penetration = self.prev_step_was_stuck and not is_stuck

            # 非危险时使用闪现，额外惩罚（穿墙脱困豁免）
            non_danger_thresh = NON_DANGER_FLASH_DIST_POST if is_post_speedup else NON_DANGER_FLASH_DIST_PRE
            if self.prev_step_dist > non_danger_thresh and not wall_penetration:
                reward -= NON_DANGER_FLASH_PENALTY_POST if is_post_speedup else NON_DANGER_FLASH_PENALTY_PRE

            if wall_penetration:
                reward += 0.3
                self.flash_effective_count += 1
                self.last_flash_was_effective = True
            elif dist_gained > FLASH_EFFECTIVE_DIST:
                reward += 0.35 if is_post_speedup else 0.2
                self.flash_effective_count += 1
                self.last_flash_was_effective = True
            elif flash_pickup:
                reward += 0.04
                self.flash_effective_count += 1
                self.last_flash_was_effective = True
            elif dist_gained < -2.0:
                reward -= 0.15 if is_post_speedup else 0.08
                self.last_flash_was_effective = False
            elif dist_gained < 2.0:
                reward -= 0.12 if is_post_speedup else 0.06
                self.last_flash_was_effective = False
            else:
                reward += 0.04
                self.flash_effective_count += 1
                self.last_flash_was_effective = True

        # 17. corridor 开阔奖励（后期）
        if is_post_speedup and map_info is not None:
            center = Config.MAP_SIZE // 2
            if self._count_open_dirs(map_info, center, center) >= 4:
                reward += 0.008

        # 18. 加速临近缓冲：在进入怪物加速前提升拉距收益并加大近距惩罚
        if (not is_post_speedup) and (0 < steps_to_speedup <= 100):
            buffer_ratio = (100 - steps_to_speedup) / 100.0
            if self.last_min_monster_dist < 999.0:
                delta = cur_min_dist - self.last_min_monster_dist
                reward += buffer_ratio * 0.20 * (delta / Config.MONSTER_DIST_NORM)
            buffer_danger_thresh = 10.0
            if cur_min_dist < buffer_danger_thresh:
                penalty = (buffer_danger_thresh - cur_min_dist) / buffer_danger_thresh
                reward -= buffer_ratio * 0.08 * penalty

        return [reward]

    # -----------------------------------------------------------------------
    # 辅助方法
    # -----------------------------------------------------------------------
    def _check_post_speedup(self, frame_state):
        for m in frame_state.get("monsters", []):
            if m.get("speed", 1) > 1:
                return True
        return False

    def _min_monster_dist(self, monsters_raw, hx, hz):
        min_dist = 999.0
        for m in monsters_raw:
            if m is not None:
                min_dist = min(min_dist, m["dist"])
        return min_dist

    def _danger_level(self, min_dist, is_post_speedup):
        thresh = DANGER_DIST_POST if is_post_speedup else DANGER_DIST_PRE
        return max(0.0, 1.0 - min_dist / (thresh * 2))

    def _nearest_treasure_dist(self, frame_state, hx, hz):
        min_dist = 999.0
        for o in frame_state.get("organs", []):
            if o.get("sub_type", 0) == 1 and o.get("status", 0) == 1:
                p = o["pos"]
                dx, dz = p["x"] - hx, p["z"] - hz
                min_dist = min(min_dist, float(np.sqrt(dx * dx + dz * dz)))
        return min_dist

    def _nearest_buff_dist(self, frame_state, hx, hz):
        min_dist = 999.0
        for o in frame_state.get("organs", []):
            if o.get("sub_type", 0) == 2 and o.get("status", 0) == 1:
                p = o["pos"]
                dx, dz = p["x"] - hx, p["z"] - hz
                min_dist = min(min_dist, float(np.sqrt(dx * dx + dz * dz)))
        return min_dist

    def _count_open_dirs(self, map_info, center_row, center_col):
        count = 0
        for dx, dz in MOVE_DIRS:
            r, c = center_row + dz, center_col + dx
            if 0 <= r < len(map_info) and 0 <= c < len(map_info[0]):
                if map_info[r][c] != 0:
                    count += 1
        return count

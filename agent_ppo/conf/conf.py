#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Configuration for Gorge Chase PPO.
峡谷追猎 PPO 配置。
"""


class Config:

    # -----------------------------------------------------------------------
    # Feature dimensions / 特征维度
    # 英雄(12) + 怪物1(8) + 怪物2(8) + 宝箱(10×6=60) + buff/技能(6) + 进度(4) + 时序(8)
    # 局部地图 21×21=441 作为 CNN 输入，不计入标量特征向量
    # -----------------------------------------------------------------------
    HERO_FEAT_DIM = 12
    MONSTER_FEAT_DIM = 8          # 每只怪物
    TREASURE_FEAT_DIM = 6         # 每个宝箱（含 sin + cos 方向）
    MAX_TREASURES = 10
    SKILL_FEAT_DIM = 6
    PROGRESS_FEAT_DIM = 4
    TEMPORAL_FEAT_DIM = 8

    SCALAR_DIM = (
        HERO_FEAT_DIM
        + MONSTER_FEAT_DIM * 2
        + TREASURE_FEAT_DIM * MAX_TREASURES
        + SKILL_FEAT_DIM
        + PROGRESS_FEAT_DIM
        + TEMPORAL_FEAT_DIM
    )  # 12+16+60+6+4+8 = 106

    # 局部地图通道数（地形 + 怪物 + 宝箱 + buff）
    MAP_CHANNELS = 4
    MAP_SIZE = 21

    DIM_OF_OBSERVATION = SCALAR_DIM   # 标量观测维度（CNN部分单独处理）

    # Action space / 动作空间：8移动 + 8闪现 = 16
    ACTION_NUM = 16

    # Value head
    VALUE_NUM = 1

    # -----------------------------------------------------------------------
    # Reward normalization / 奖励归一化基数
    # -----------------------------------------------------------------------
    MONSTER_DIST_NORM = 20.0
    APPROACH_NORM = 20.0
    TREASURE_DIST_NORM = 30.0

    # -----------------------------------------------------------------------
    # PPO hyperparameters / PPO 超参数
    # -----------------------------------------------------------------------
    GAMMA = 0.995
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0001
    CRITIC_LEARNING_RATE = 0.0003
    BETA_START = 0.01         # 初期高熵，鼓励探索闪现；训练中衰减
    BETA_END = 0.005
    CLIP_PARAM = 0.10
    VF_COEF = 0.75
    GRAD_CLIP_RANGE = 1.0   # 网络变大，适当放宽

    # -----------------------------------------------------------------------
    # Curriculum stages / 课程学习阶段（episode 数）
    # -----------------------------------------------------------------------
    CURRICULUM_STAGES = [
        # (episode上限, 宝箱范围, buff范围, 怪物2出现范围, 怪物加速范围)
        (150,  (9, 10), (2, 2), (220, 300), (360, 460)),   # Phase1: 热身
        (500,  (8, 10), (1, 2), (160, 280), (300, 500)),   # Phase2: 中压
        (900,  (7, 10), (1, 2), (180, 300), (320, 500)),   # Phase3: 高压
        (999999,(10, 10), (2, 2), (180, 240), (350, 450)),   # Phase4: 泛化（buff至少1个）
    ]

    # Train / Val 地图划分
    TRAIN_MAPS = [1, 2, 3, 4, 5, 6, 7, 8]
    VAL_MAPS = [9, 10]
    VAL_INTERVAL = 10       # 每10个episode跑1局val

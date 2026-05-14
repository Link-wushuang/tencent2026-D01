#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Data definitions, GAE computation for Gorge Chase PPO.
峡谷追猎 PPO 数据类定义与 GAE 计算。
"""

import numpy as np
from common_python.utils.common_func import create_cls, attached
from agent_ppo.conf.conf import Config


# ObsData: scalar feature + map feature + legal_action
ObsData = create_cls("ObsData", feature=None, map_feature=None, legal_action=None)

# ActData: action, d_action(greedy), prob, value
ActData = create_cls("ActData", action=None, d_action=None, prob=None, value=None)

# SampleData: 单帧样本
# obs: 标量特征 98D
# map_obs: 地图特征 4*21*21=1764，展平存储
# legal_action: 16D
# prob: 16D
SampleData = create_cls(
    "SampleData",
    obs=Config.DIM_OF_OBSERVATION,
    map_obs=Config.MAP_CHANNELS * Config.MAP_SIZE * Config.MAP_SIZE,
    legal_action=Config.ACTION_NUM,
    act=1,
    reward=Config.VALUE_NUM,
    reward_sum=Config.VALUE_NUM,
    done=1,
    value=Config.VALUE_NUM,
    next_value=Config.VALUE_NUM,
    advantage=Config.VALUE_NUM,
    prob=Config.ACTION_NUM,
)


def sample_process(list_sample_data):
    """Fill next_value and compute GAE advantage.

    Bootstrap logic is driven solely by the done field (done=terminated only,
    not episode done). Truncated episodes have done=0, so the last frame's
    next_value bootstraps with its own value estimate.
    """
    for i in range(len(list_sample_data) - 1):
        list_sample_data[i].next_value = list_sample_data[i + 1].value

    last = list_sample_data[-1]
    if last.done[0] < 0.5:
        last.next_value = last.value

    _calc_gae(list_sample_data)
    return list_sample_data


def _calc_gae(list_sample_data):
    """Compute GAE (Generalized Advantage Estimation)."""
    gae = 0.0
    gamma = Config.GAMMA
    lamda = Config.LAMDA
    for sample in reversed(list_sample_data):
        not_done = 1.0 - sample.done[0]
        delta = -sample.value + sample.reward + gamma * sample.next_value * not_done
        gae = gae * gamma * lamda * not_done + delta
        sample.advantage = gae
        sample.reward_sum = gae + sample.value

#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Training workflow for Gorge Chase PPO.
峡谷追猎 PPO 训练工作流。

改进点：
  - Train / Val 地图分离（地图1-8训练，9-10验证）
  - 课程学习（4阶段，随着 episode 数自动调整难度）
  - 丰富的监控指标（前后期分离、闪现统计等）
"""

import os
import time
import random
import copy

import numpy as np
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import SampleData, sample_process
from tools.metrics_utils import get_training_metrics
from tools.train_env_conf_validate import read_usr_conf
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    last_save_model_time = time.time()
    env = envs[0]
    agent = agents[0]

    usr_conf = read_usr_conf("agent_ppo/conf/train_env_conf.toml", logger)
    if usr_conf is None:
        logger.error("usr_conf is None, please check agent_ppo/conf/train_env_conf.toml")
        return

    episode_runner = EpisodeRunner(
        env=env,
        agent=agent,
        base_usr_conf=usr_conf,
        logger=logger,
        monitor=monitor,
    )

    while True:
        for g_data in episode_runner.run_episodes():
            agent.send_sample_data(g_data)
            g_data.clear()

            now = time.time()
            if now - last_save_model_time >= 1800:
                agent.save_model()
                last_save_model_time = now


# -----------------------------------------------------------------------
# 课程学习配置工具
# -----------------------------------------------------------------------

def _get_curriculum_conf(episode_cnt):
    """根据当前 episode 数返回课程配置（随机采样区间内）。"""
    for (ep_limit, trea_range, buff_range, mon_interval_range, speedup_range) in Config.CURRICULUM_STAGES:
        if episode_cnt <= ep_limit:
            return {
                "treasure_count": random.randint(*trea_range),
                "buff_count": random.randint(*buff_range),
                "monster_interval": random.randint(*mon_interval_range),
                "monster_speedup": random.randint(*speedup_range),
                "max_step": 2000,
            }
    # 兜底
    return {"treasure_count": 8, "buff_count": 1, "monster_interval": 200, "monster_speedup": 300, "max_step": 2000}


def _make_usr_conf(base_conf, overrides):
    """深拷贝 base_conf 并用 overrides 更新 env_conf 字段。"""
    conf = copy.deepcopy(base_conf)
    env_conf = conf.get("env_conf", {})
    env_conf.update(overrides)
    conf["env_conf"] = env_conf
    return conf


# -----------------------------------------------------------------------
# Episode Runner
# -----------------------------------------------------------------------

class EpisodeRunner:
    def __init__(self, env, agent, base_usr_conf, logger, monitor):
        self.env = env
        self.agent = agent
        self.base_usr_conf = base_usr_conf
        self.logger = logger
        self.monitor = monitor
        self.episode_cnt = 0
        self.last_report_monitor_time = 0
        self.last_get_training_metrics_time = 0

    def run_episodes(self):
        while True:
            # 定期获取训练指标
            now = time.time()
            if now - self.last_get_training_metrics_time >= 60:
                training_metrics = get_training_metrics()
                self.last_get_training_metrics_time = now
                if training_metrics is not None:
                    self.logger.info(f"training_metrics is {training_metrics}")

            self.episode_cnt += 1
            is_val = (self.episode_cnt % Config.VAL_INTERVAL == 0)

            # 选择地图：train / val 分离
            if is_val:
                map_id = random.choice(Config.VAL_MAPS)
            else:
                map_id = random.choice(Config.TRAIN_MAPS)

            # 课程配置（val 局使用标准配置）
            if is_val:
                overrides = {"map": [map_id], "map_random": False, "max_step": 1000,
                             "treasure_count": 10, "buff_count": 2,
                             "monster_interval": 300, "monster_speedup": 500}
            else:
                curriculum = _get_curriculum_conf(self.episode_cnt)
                curriculum["map"] = [map_id]
                curriculum["map_random"] = False
                overrides = curriculum

            usr_conf = _make_usr_conf(self.base_usr_conf, overrides)

            # 重置环境
            env_obs = self.env.reset(usr_conf)
            if handle_disaster_recovery(env_obs, self.logger):
                continue

            # 重置 Agent（传入实际 monster_speedup 配置）
            monster_speedup_cfg = overrides.get("monster_speedup", 500)
            self.agent.reset(env_obs, monster_speedup_cfg=monster_speedup_cfg)
            self.agent.load_model(id="latest")

            obs_data, remain_info = self.agent.observation_process(env_obs)

            env_info = env_obs["observation"]["env_info"]

            collector = []
            done = False
            step = 0
            total_reward = 0.0

            # 前后期统计
            speedup_reached = False
            pre_steps = 0
            post_steps = 0
            pre_total_r = 0.0
            post_total_r = 0.0
            pre_shaped_r = 0.0
            post_shaped_r = 0.0
            pre_trea_gain = 0.0
            post_trea_gain = 0.0
            flash_count = 0
            last_flash_used = False
            last_flash_ready = False
            last_flash_legal = False
            terminated = False
            abnormal_trunc = False

            self.logger.info(
                f"Episode {self.episode_cnt} ({'val' if is_val else 'train'}) "
                f"map:{map_id} speedup:{monster_speedup_cfg}"
            )

            while not done:
                # 推理（val 局贪心，train 局随机采样）
                if is_val:
                    # val 局只评估策略效果，不采样训练数据；这里保持单次推理，避免重复前向
                    act = self.agent.exploit(env_obs)
                else:
                    act_data = self.agent.predict(list_obs_data=[obs_data])[0]
                    act = self.agent.action_process(act_data)

                # 记录闪现使用
                if act >= 8:
                    flash_count += 1
                    last_flash_used = True
                else:
                    last_flash_used = False
                last_flash_legal = bool(obs_data.legal_action[8] if len(obs_data.legal_action) > 8 else False)
                hero_state = env_obs["observation"]["frame_state"].get("heroes", {})
                last_flash_ready = bool(hero_state.get("flash_cooldown", 0) == 0)

                # 与环境交互
                env_reward, env_obs = self.env.step(act)
                if handle_disaster_recovery(env_obs, self.logger):
                    break

                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]
                step += 1
                done = terminated or truncated

                cur_env_info = env_obs["observation"].get("env_info", {})
                max_step_cfg = int(cur_env_info.get("max_step", 1000))
                cur_step_no = int(env_obs["observation"].get("step_no", step))
                abnormal_trunc = bool(truncated and (not terminated) and cur_step_no < max_step_cfg)

                # 判断是否已进入加速阶段
                cur_step = env_obs["observation"].get("step_no", step)
                if cur_step >= monster_speedup_cfg:
                    speedup_reached = True

                # 处理下一步观测
                _obs_data, _remain_info = self.agent.observation_process(env_obs)

                # 即时奖励
                reward = np.array(_remain_info.get("reward", [0.0]), dtype=np.float32)
                step_reward = float(reward[0])
                total_reward += step_reward

                # 前后期奖励统计
                if speedup_reached:
                    post_steps += 1
                    post_total_r += step_reward
                else:
                    pre_steps += 1
                    pre_total_r += step_reward

                # 终局奖励
                final_reward = np.zeros(1, dtype=np.float32)
                if done:
                    cur_env_info = env_obs["observation"]["env_info"]
                    total_score = cur_env_info.get("total_score", 0)
                    trea_score = cur_env_info.get("treasure_score", 0)
                    step_score = cur_env_info.get("step_score", 0)
                    treasures = cur_env_info.get("treasures_collected", 0)
                    collected_buff = cur_env_info.get("collected_buff", 0)

                    if terminated:
                        final_reward[0] = -5.0
                        if step <20:
                            final_reward[0] -= 6.0  # 过早死亡额外惩罚
                        elif step < 200:
                            final_reward[0] -= 3.0
                        result_str = "FAIL"
                    else:
                        final_reward[0] = 5.0
                        result_str = "WIN"

                    self.logger.info(
                        f"[GAMEOVER] ep:{self.episode_cnt} steps:{step} "
                        f"result:{result_str} score:{total_score:.1f} "
                        f"trea:{treasures} buff:{collected_buff} flash:{flash_count} "
                        f"reward:{total_reward:.3f}"
                    )

                # 构造样本帧（val 局不加入训练）
                if not is_val:
                    map_feat_flat = np.array(obs_data.map_feature, dtype=np.float32).flatten()
                    frame = SampleData(
                        obs=np.array(obs_data.feature, dtype=np.float32),
                        map_obs=map_feat_flat,
                        legal_action=np.array(obs_data.legal_action, dtype=np.float32),
                        act=np.array([act_data.action[0]], dtype=np.float32),
                        reward=reward,
                        # 语义约束：done 仅表示 terminated（死亡），不能写成 episode done。
                        # 原因：GAE 的 bootstrap 依赖该字段。truncated（到达最大步数）必须保留 done=0，
                        # 才能在 sample_process 中为最后一帧使用 value bootstrap。
                        done=np.array([float(terminated)], dtype=np.float32),
                        reward_sum=np.zeros(1, dtype=np.float32),
                        value=np.array(act_data.value, dtype=np.float32).flatten()[:1],
                        next_value=np.zeros(1, dtype=np.float32),
                        advantage=np.zeros(1, dtype=np.float32),
                        prob=np.array(act_data.prob, dtype=np.float32),
                    )
                    collector.append(frame)

                if done:
                    if not is_val and collector:
                        collector[-1].reward = collector[-1].reward + final_reward

                    # 读取闪现有效率（从 preprocessor 统计）
                    pp = self.agent.preprocessor
                    flash_effective_count = getattr(pp, 'flash_effective_count', 0)
                    flash_total_count = getattr(pp, 'flash_total_count', 0)
                    flash_effective_rate = (
                        flash_effective_count / flash_total_count
                        if flash_total_count > 0 else 0.0
                    )

                    # 监控上报
                    now = time.time()
                    if now - self.last_report_monitor_time >= 60 and self.monitor:
                        split_tag = "val" if is_val else "train"
                        monitor_data = self._build_monitor_data(
                            split_tag=split_tag,
                            total_reward=total_reward + float(final_reward[0]),
                            step=step,
                            total_score=total_score if done else 0,
                            step_score=step_score if done else 0,
                            trea_score=trea_score if done else 0,
                            treasures=treasures if done else 0,
                            speedup_reached=speedup_reached,
                            pre_steps=pre_steps,
                            post_steps=post_steps,
                            pre_total_r=pre_total_r,
                            post_total_r=post_total_r,
                            terminated=terminated,
                            abnormal_trunc=abnormal_trunc,
                            flash_count=flash_count,
                            flash_effective_rate=flash_effective_rate,
                            last_flash_used=last_flash_used,
                            last_flash_ready=last_flash_ready,
                            last_flash_legal=last_flash_legal,
                        )
                        self.monitor.put_data({os.getpid(): monitor_data})
                        self.last_report_monitor_time = now

                    if not is_val and collector:
                        collector = sample_process(collector)
                        yield collector
                    break

                obs_data = _obs_data
                remain_info = _remain_info

    def _build_monitor_data(self, split_tag, total_reward, step, total_score,
                            step_score, trea_score, treasures, speedup_reached,
                            pre_steps, post_steps, pre_total_r, post_total_r,
                            terminated, abnormal_trunc, flash_count, flash_effective_rate,
                            last_flash_used, last_flash_ready, last_flash_legal):
        """构建丰富的监控数据字典。"""
        prefix = f"{split_tag}_"
        return {
            f"{prefix}reward": round(total_reward, 4),
            f"{prefix}total_score": round(total_score, 2),
            f"{prefix}step_score": round(step_score, 2),
            f"{prefix}treasure_score": round(trea_score, 2),
            f"{prefix}treasures": treasures,
            f"{prefix}steps": step,
            f"{prefix}speedup_reached": int(speedup_reached),
            f"{prefix}pre_steps": pre_steps,
            f"{prefix}post_steps": post_steps,
            f"{prefix}pre_total_r": round(pre_total_r, 4),
            f"{prefix}post_total_r": round(post_total_r, 4),
            f"{prefix}terminated": int(terminated),
            f"{prefix}abnormal_trunc": int(abnormal_trunc),
            f"{prefix}post_terminated": int(terminated and speedup_reached),
            f"{prefix}flash_count": flash_count,
            f"{prefix}flash_effective_rate": round(flash_effective_rate, 3),
            f"{prefix}last_flash_used": int(last_flash_used),
            f"{prefix}last_flash_ready": int(last_flash_ready),
            f"{prefix}last_flash_legal": int(last_flash_legal),
            "episode_cnt": self.episode_cnt,
        }

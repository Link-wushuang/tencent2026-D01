#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
PPO algorithm implementation for Gorge Chase PPO.
峡谷追猎 PPO 算法实现。

损失组成：
  total_loss = vf_coef * value_loss + policy_loss - beta * entropy_loss
"""

import os
import time
import math

import torch
from agent_ppo.conf.conf import Config


class Algorithm:
    def __init__(self, model, optimizer, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.optimizer = optimizer
        self.parameters = [p for pg in self.optimizer.param_groups for p in pg["params"]]
        self.logger = logger
        self.monitor = monitor

        self.label_size = Config.ACTION_NUM
        self.value_num = Config.VALUE_NUM
        self.vf_coef = Config.VF_COEF
        self.clip_param = Config.CLIP_PARAM

        # entropy 系数：从 BETA_START 衰减到 BETA_END
        self.var_beta = Config.BETA_START
        self.beta_start = Config.BETA_START
        self.beta_end = Config.BETA_END

        self.last_report_monitor_time = 0
        self.train_step = 0

        # Return 归一化：running mean/var
        self.ret_running_mean = 0.0
        self.ret_running_var = 1.0
        self.ret_count = 1e-4

    def _update_beta(self):
        """余弦退火衰减 entropy 系数。"""
        decay = 0.9999
        self.var_beta = max(self.beta_end, self.var_beta * decay)

    def learn(self, list_sample_data):
        """Training entry: PPO update on a batch of SampleData."""
        obs = torch.stack([f.obs for f in list_sample_data]).to(self.device)
        map_obs = torch.stack([f.map_obs for f in list_sample_data]).to(self.device)
        legal_action = torch.stack([f.legal_action for f in list_sample_data]).to(self.device)
        act = torch.stack([f.act for f in list_sample_data]).to(self.device).view(-1, 1)
        old_prob = torch.stack([f.prob for f in list_sample_data]).to(self.device)
        reward = torch.stack([f.reward for f in list_sample_data]).to(self.device)
        advantage = torch.stack([f.advantage for f in list_sample_data]).to(self.device)
        old_value = torch.stack([f.value for f in list_sample_data]).to(self.device)
        reward_sum = torch.stack([f.reward_sum for f in list_sample_data]).to(self.device)

        self.model.set_train_mode()
        self.optimizer.zero_grad()

        logits, value_pred = self.model(obs, map_obs)

        total_loss, info_list, extra_metrics = self._compute_loss(
            logits=logits,
            value_pred=value_pred,
            legal_action=legal_action,
            old_action=act,
            old_prob=old_prob,
            advantage=advantage,
            old_value=old_value,
            reward_sum=reward_sum,
            reward=reward,
        )

        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, Config.GRAD_CLIP_RANGE)
        self.optimizer.step()
        self.train_step += 1
        self._update_beta()

        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            results = {
                "total_loss": round(total_loss.item(), 4),
                "value_loss": round(info_list[0].item(), 4),
                "policy_loss": round(info_list[1].item(), 4),
                "entropy_loss": round(info_list[2].item(), 4),
                "reward": round(reward.mean().item(), 4),
                "grad_clip_norm": round(float(grad_norm), 4),
                "clip_frac": round(extra_metrics["clip_frac"], 4),
                "explained_var": round(extra_metrics["explained_var"], 4),
                "adv_mean": round(extra_metrics["adv_mean"], 4),
                "ret_mean": round(extra_metrics["ret_mean"], 4),
                "ret_std": round(extra_metrics["ret_std"], 4),
                "approx_kl": round(extra_metrics["approx_kl"], 6),
                "value_std": round(extra_metrics["value_std"], 4),
                "value_mean": round(extra_metrics["value_mean"], 4),
                "beta": round(self.var_beta, 5),
            }
            self.logger.info(
                f"[train] total_loss:{results['total_loss']} "
                f"policy_loss:{results['policy_loss']} "
                f"value_loss:{results['value_loss']} "
                f"entropy:{results['entropy_loss']} "
                f"clip_frac:{results['clip_frac']:.3f} "
                f"expl_var:{results['explained_var']:.3f} "
                f"ret_mean:{results['ret_mean']:.3f} "
                f"ret_std:{results['ret_std']:.3f} "
                f"approx_kl:{results['approx_kl']:.4f} "
                f"value_std:{results['value_std']:.4f} "
                f"value_mean:{results['value_mean']:.4f}"
            )
            if self.monitor:
                self.monitor.put_data({os.getpid(): results})
            self.last_report_monitor_time = now

    def _compute_loss(self, logits, value_pred, legal_action, old_action,
                      old_prob, advantage, old_value, reward_sum, reward):
        # Masked softmax
        prob_dist = self._masked_softmax(logits, legal_action)

        # Advantage 归一化（batch 内）
        adv = advantage.view(-1, 1)
        adv_mean = adv.mean()
        adv_std = adv.std(unbiased=False) + 1e-8
        adv_norm = (adv - adv_mean) / adv_std

        # Policy loss (PPO Clip) — 用 log 相减再 exp，避免小概率除法精度问题
        one_hot = torch.nn.functional.one_hot(old_action[:, 0].long(), self.label_size).float()
        new_prob = (one_hot * prob_dist).sum(1, keepdim=True)
        old_action_prob = (one_hot * old_prob).sum(1, keepdim=True)
        log_ratio = torch.log(new_prob.clamp(1e-9)) - torch.log(old_action_prob.clamp(1e-9))
        ratio = torch.exp(log_ratio)
        policy_loss1 = -ratio * adv_norm
        policy_loss2 = -ratio.clamp(1 - self.clip_param, 1 + self.clip_param) * adv_norm
        policy_loss = torch.maximum(policy_loss1, policy_loss2).mean()

        # Clip fraction（用于监控）
        clip_frac = float((ratio - 1.0).abs().gt(self.clip_param).float().mean().item())

        # Value loss (raw MSE)
        vp = value_pred
        tdret = reward_sum
        self._update_ret_stats(tdret)
        ret_std = max(self.ret_running_var ** 0.5, 1e-6)
        value_loss = 0.5 * torch.square(tdret - vp).mean()

        # Explained variance
        var_y = tdret.var(unbiased=False)
        explained_var = float(1.0 - (tdret - vp).var(unbiased=False) / (var_y + 1e-8))

        # Entropy
        entropy_loss = (-prob_dist * torch.log(prob_dist.clamp(1e-9, 1))).sum(1).mean()

        total_loss = self.vf_coef * value_loss + policy_loss - self.var_beta * entropy_loss

        # Approx KL divergence
        approx_kl = float((-log_ratio + ratio - 1.0).mean().item())

        extra = {
            "clip_frac": clip_frac,
            "explained_var": max(-1.0, min(1.0, explained_var)),
            "adv_mean": float(adv_mean.item()),
            "ret_mean": float(reward_sum.mean().item()),
            "ret_std": ret_std,
            "approx_kl": approx_kl,
            "value_std": float(vp.std(unbiased=False).item()),
            "value_mean": float(vp.mean().item()),
        }
        return total_loss, [value_loss, policy_loss, entropy_loss], extra

    def _update_ret_stats(self, returns):
        """Welford online update for return running mean/var."""
        batch_mean = float(returns.mean().item())
        batch_count = returns.numel()
        batch_var = float(returns.var(unbiased=False).item()) if batch_count >= 2 else 0.0

        delta = batch_mean - self.ret_running_mean
        total = self.ret_count + batch_count
        self.ret_running_mean += delta * batch_count / total
        m_a = self.ret_running_var * self.ret_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.ret_count * batch_count / total
        self.ret_running_var = m2 / total
        self.ret_count = total

    def _masked_softmax(self, logits, legal_action):
        masked = logits + (1.0 - legal_action) * (-1e9)
        return torch.nn.functional.softmax(masked, dim=1)

#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Agent class for Gorge Chase PPO.
峡谷追猎 PPO Agent 主类。
"""

import os
import torch
import torch.nn as nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        torch.manual_seed(0)
        self.agent_type = agent_type
        self.device = device
        self.model = Model(device).to(self.device)

        actor_params = []
        critic_params = []
        for name, param in self.model.named_parameters():
            if name.startswith("critic_"):
                critic_params.append(param)
            else:
                actor_params.append(param)

        self.actor_params = actor_params
        self.critic_params = critic_params

        self.optimizer = torch.optim.Adam(
            [
                {"params": self.actor_params, "lr": Config.INIT_LEARNING_RATE_START},
                {"params": self.critic_params, "lr": Config.CRITIC_LEARNING_RATE},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        self.last_action = -1
        self.logger = logger
        self.monitor = monitor
        self._training_state_restore_attempted = False
        self._critic_reinit_done = False
        init_msg = f"agent init with agent_type={self.agent_type}"
        if self.logger:
            self.logger.info(init_msg)
        print(f"[AGENT_DIAG] {init_msg}", flush=True)
        super().__init__(agent_type, device, logger, monitor)

    def _reinitialize_critic_once(self):
        if self._critic_reinit_done:
            print("[AGENT_DIAG] critic reinit skipped: already done", flush=True)
            return False

        linear_count = 0
        conv_count = 0
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if not name.startswith("critic_"):
                    continue
                if isinstance(module, nn.Linear):
                    nn.init.orthogonal_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                    linear_count += 1
                elif isinstance(module, nn.Conv2d):
                    nn.init.orthogonal_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                    conv_count += 1

        # Clear optimizer moments for critic params to avoid stale state mismatch after reinit.
        for param in self.critic_params:
            if param in self.optimizer.state:
                self.optimizer.state[param].clear()

        self._critic_reinit_done = True
        reinit_msg = (
            "critic reinitialized once: "
            f"agent_type={self.agent_type}, linear={linear_count}, conv={conv_count}"
        )
        if self.logger:
            self.logger.info(reinit_msg)
        print(f"[AGENT_DIAG] {reinit_msg}", flush=True)
        return True

    def reset(self, env_obs=None, monster_speedup_cfg=500):
        self.preprocessor.reset(monster_speedup_cfg=monster_speedup_cfg)
        self.last_action = -1

    def observation_process(self, env_obs):
        """Convert raw env_obs to ObsData and remain_info."""
        scalar_feat, map_feat, legal_action, reward = self.preprocessor.feature_process(
            env_obs, self.last_action
        )
        obs_data = ObsData(
            feature=list(scalar_feat),
            map_feature=map_feat,       # numpy array (4, 21, 21)
            legal_action=legal_action,  # list[16]
        )
        remain_info = {"reward": reward}
        return obs_data, remain_info

    def predict(self, list_obs_data):
        """Stochastic inference for training (exploration)."""
        feature = list_obs_data[0].feature
        map_feature = list_obs_data[0].map_feature
        legal_action = list_obs_data[0].legal_action

        logits, value, prob = self._run_model(feature, map_feature, legal_action)

        action = self._legal_sample(prob, use_max=False)
        d_action = self._legal_sample(prob, use_max=True)

        return [
            ActData(
                action=[action],
                d_action=[d_action],
                prob=list(prob),
                value=value,
            )
        ]

    def exploit(self, env_obs):
        """Greedy inference for evaluation."""
        obs_data, _ = self.observation_process(env_obs)
        act_data = self.predict([obs_data])
        return self.action_process(act_data[0], is_stochastic=False)

    def learn(self, list_sample_data):
        return self.algorithm.learn(list_sample_data)


    def save_model(self, path=None, id="1"):
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state_dict_cpu, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

        if path:
                self.save_training_state(path)

    def load_model(self, path=None, id="1"):
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        ckpt = torch.load(model_file_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            self.model.load_state_dict(ckpt["model_state_dict"])
        else:
            self.model.load_state_dict(ckpt)
        self.logger.info(f"load model {model_file_path} successfully")

        # Resume full training state once at startup:
        # 1) preferred: explicit learner role; 2) fallback: training_state file exists.
        training_state_loaded = False
        if not self._training_state_restore_attempted and path:
            state_path = f"{path}/training_state.pkl"
            should_restore = (self.agent_type == "learner") or os.path.exists(state_path)
            if should_restore:
                self._training_state_restore_attempted = True
                training_state_loaded = self.load_training_state(path, restore_model_state=False)

        # Only reinit critic when no training_state was restored.
        if not training_state_loaded:
            self._reinitialize_critic_once()

    def save_training_state(self, path):
        os.makedirs(path, exist_ok=True)
        state_path = f"{path}/training_state.pkl"
        tmp_path = state_path + ".tmp"
        ckpt = {
            "model_state_dict": {k: v.clone().cpu() for k, v in self.model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "algo_state": {
                "var_beta": float(self.algorithm.var_beta),
                "ret_running_mean": float(self.algorithm.ret_running_mean),
                "ret_running_var": float(self.algorithm.ret_running_var),
                "ret_count": float(self.algorithm.ret_count),
                "train_step": int(self.algorithm.train_step),
            },
        }
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, state_path)
        self.logger.info(f"save training state {state_path} successfully")

    def load_training_state(self, path, restore_model_state=True):
        state_path = f"{path}/training_state.pkl"
        try:
            ckpt = torch.load(state_path, map_location=self.device)
        except FileNotFoundError:
            self.logger.info(f"no training state found at {state_path}, skip")
            return False

        if restore_model_state and "model_state_dict" in ckpt:
            self.model.load_state_dict(ckpt["model_state_dict"])

        try:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception as e:
            self.logger.warning(f"load optimizer state failed: {e}")

        # Keep inherited optimizer moments, but enforce current critic LR from Config.
        if len(self.optimizer.param_groups) > 1:
            old_lr = self.optimizer.param_groups[1].get("lr", None)
            self.optimizer.param_groups[1]["lr"] = Config.CRITIC_LEARNING_RATE
            self.logger.info(
                f"override critic lr after restore: {old_lr} -> {Config.CRITIC_LEARNING_RATE}"
            )

        algo_state = ckpt.get("algo_state", {})
        self.algorithm.var_beta = float(algo_state.get("var_beta", self.algorithm.var_beta))
        self.algorithm.ret_running_mean = float(
            algo_state.get("ret_running_mean", self.algorithm.ret_running_mean)
        )
        self.algorithm.ret_running_var = float(
            algo_state.get("ret_running_var", self.algorithm.ret_running_var)
        )
        self.algorithm.ret_count = float(
            algo_state.get("ret_count", self.algorithm.ret_count)
        )
        self.algorithm.train_step = int(
            algo_state.get("train_step", self.algorithm.train_step)
        )
        self.logger.info(f"load training state {state_path} successfully")
        return True

    def action_process(self, act_data, is_stochastic=True):
        action = act_data.action if is_stochastic else act_data.d_action
        self.last_action = int(action[0])
        return int(action[0])

    def _run_model(self, feature, map_feature, legal_action):
        self.model.set_eval_mode()
        obs_tensor = torch.tensor(np.array([feature]), dtype=torch.float32).to(self.device)
        map_tensor = torch.tensor(np.array([map_feature]), dtype=torch.float32).to(self.device)
        # map_tensor shape: (1, 4, 21, 21) → 展平传入 (1, 4*21*21) 由 model 内部 reshape
        map_flat = map_tensor.view(1, -1)

        with torch.no_grad():
            logits, value = self.model(obs_tensor, map_flat, inference=True)

        logits_np = logits.cpu().numpy()[0]
        value_np = value.cpu().numpy()[0]

        legal_action_np = np.array(legal_action, dtype=np.float32)
        prob = self._legal_soft_max(logits_np, legal_action_np)

        return logits_np, value_np, prob

    def _legal_soft_max(self, input_hidden, legal_action):
        _w, _e = 1e20, 1e-5
        tmp = input_hidden - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False):
        if use_max:
            return int(np.argmax(probs))
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))

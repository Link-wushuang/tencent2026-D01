#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Monitor panel configuration builder for Gorge Chase.
峡谷追猎监控面板配置构建器。
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def _line(monitor, name_cn, name_en, metric_key):
    return (
        monitor.add_panel(name=name_cn, name_en=name_en, type="line")
        .add_metric(metrics_name=metric_key, expr=f"avg({metric_key}{{}})")
        .end_panel()
    )


def build_monitor():
    monitor = MonitorConfigBuilder()
    monitor.title("峡谷追猎")

    # ----------------------------------------------------------------
    # 算法指标
    # ----------------------------------------------------------------
    monitor.add_group(group_name="算法指标", group_name_en="algorithm")
    for name_cn, name_en, key in [
        ("累积回报", "reward", "reward"),
        ("总损失", "total_loss", "total_loss"),
        ("价值损失", "value_loss", "value_loss"),
        ("策略损失", "policy_loss", "policy_loss"),
        ("熵损失", "entropy_loss", "entropy_loss"),
        ("梯度范数", "grad_clip_norm", "grad_clip_norm"),
        ("PPO截断比例", "clip_frac", "clip_frac"),
        ("PPO近似KL", "approx_kl", "approx_kl"),
        ("价值解释方差", "explained_var", "explained_var"),
        ("优势均值", "adv_mean", "adv_mean"),
        ("回报均值", "ret_mean", "ret_mean"),
        ("回报标准差", "ret_std", "ret_std"),
        ("价值输出标准差", "value_std", "value_std"),
        ("熵系数beta", "beta", "beta"),
    ]:
        _line(monitor, name_cn, name_en, key)
    monitor.end_group()

    # ----------------------------------------------------------------
    # 训练局指标 (train_)
    # ----------------------------------------------------------------
    monitor.add_group(group_name="训练指标", group_name_en="train_metrics")
    for name_cn, name_en, key in [
        ("Train总奖励", "train_reward", "train_reward"),
        ("Train总分", "train_total_score", "train_total_score"),
        ("Train步数分", "train_step_score", "train_step_score"),
        ("Train宝箱分", "train_treasure_score", "train_treasure_score"),
        ("Train宝箱数", "train_treasures", "train_treasures"),
        ("Train步数", "train_steps", "train_steps"),
        ("Train加速前步数", "train_pre_steps", "train_pre_steps"),
        ("Train加速后步数", "train_post_steps", "train_post_steps"),
        ("Train加速前奖励", "train_pre_total_r", "train_pre_total_r"),
        ("Train加速后奖励", "train_post_total_r", "train_post_total_r"),
        ("Train阵亡率", "train_terminated", "train_terminated"),
        ("Train异常截断", "train_abnormal_trunc", "train_abnormal_trunc"),
        ("Train加速后阵亡", "train_post_terminated", "train_post_terminated"),
        ("Train闪现次数", "train_flash_count", "train_flash_count"),
        ("Train闪现有效率", "train_flash_effective_rate", "train_flash_effective_rate"),
        ("Train最后用闪现", "train_last_flash_used", "train_last_flash_used"),
        ("Train最后闪现就绪", "train_last_flash_ready", "train_last_flash_ready"),
        ("Train最后闪现合法", "train_last_flash_legal", "train_last_flash_legal"),
    ]:
        _line(monitor, name_cn, name_en, key)
    monitor.end_group()

    # ----------------------------------------------------------------
    # 验证局指标 (val_)
    # ----------------------------------------------------------------
    monitor.add_group(group_name="验证指标", group_name_en="val_metrics")
    for name_cn, name_en, key in [
        ("Val总奖励", "val_reward", "val_reward"),
        ("Val总分", "val_total_score", "val_total_score"),
        ("Val步数分", "val_step_score", "val_step_score"),
        ("Val宝箱分", "val_treasure_score", "val_treasure_score"),
        ("Val宝箱数", "val_treasures", "val_treasures"),
        ("Val步数", "val_steps", "val_steps"),
        ("Val加速前步数", "val_pre_steps", "val_pre_steps"),
        ("Val加速后步数", "val_post_steps", "val_post_steps"),
        ("Val阵亡率", "val_terminated", "val_terminated"),
        ("Val异常截断", "val_abnormal_trunc", "val_abnormal_trunc"),
        ("Val加速后阵亡", "val_post_terminated", "val_post_terminated"),
        ("Val闪现次数", "val_flash_count", "val_flash_count"),
        ("Val闪现有效率", "val_flash_effective_rate", "val_flash_effective_rate"),
        ("Val最后闪现就绪", "val_last_flash_ready", "val_last_flash_ready"),
        ("Val最后闪现合法", "val_last_flash_legal", "val_last_flash_legal"),
    ]:
        _line(monitor, name_cn, name_en, key)
    monitor.end_group()

    return monitor.build()

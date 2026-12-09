import numpy as np
import torch
from env_ac import OneRoomAC_Env
from train_ppo import ActorCritic

def bootstrap_ci(data, n_boot=10000, ci=95):
    means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    low = np.percentile(means, (100 - ci) / 2)
    high = np.percentile(means, 100 - (100 - ci) / 2)
    return float(np.mean(data)), float(low), float(high)

def evaluate_baselines(seeds=5):
    rand_rets, rule_rets = [], []
    for s in range(seeds):
        # 1. Random Policy
        env = OneRoomAC_Env(reward_mode="shaped", seed=s + 100)
        obs, _ = env.reset(seed=s + 100)
        total_r, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            total_r += r
            done = term or trunc
        rand_rets.append(total_r)

        # 2. Bang-Bang Rule-based (25.5도 넘으면 강냉방, 아니면 OFF)
        obs, _ = env.reset(seed=s + 100)
        total_r, done = 0.0, False
        while not done:
            t_in = obs[0] * 5.0 + 25.0
            act = 2 if t_in > 25.5 else 0
            obs, r, term, trunc, _ = env.step(act)
            total_r += r
            done = term or trunc
        rule_rets.append(total_r)

    print("Random Policy (Mean, 95% CI):", bootstrap_ci(rand_rets))
    print("Rule-Based Bang-Bang (Mean, 95% CI):", bootstrap_ci(rule_rets))

if __name__ == "__main__":
    evaluate_baselines(seeds=5)

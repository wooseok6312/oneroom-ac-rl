import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from env_ac import OneRoomAC_Env

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.actor = nn.Linear(64, act_dim)
        self.critic = nn.Linear(64, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h)

def compute_gae(rewards, values, dones, next_val, gamma=0.99, lam=0.95):
    advs = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        non_terminal = 1.0 - dones[t]
        next_v = next_val if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * non_terminal * next_v - values[t]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advs[t] = last_gae
    returns = advs + values
    return advs, returns

def train_seed(seed, episodes=150, reward_mode="shaped", lr=3e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = OneRoomAC_Env(reward_mode=reward_mode, seed=seed)
    model = ActorCritic(4, 3)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"return": [], "entropy": [], "kl": [], "clip_frac": [], "value_loss": [], "final_kwh": [], "avg_temp": []}

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        temps = []

        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, val = model(obs_t)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            next_obs, rew, terminated, truncated, info = env.step(act.item())
            done = terminated or truncated

            obs_buf.append(obs)
            act_buf.append(act.item())
            logp_buf.append(logp.item())
            rew_buf.append(rew / 10.0)  # Reward Scaling (Slide p.11)
            val_buf.append(val.item())
            done_buf.append(float(terminated))
            temps.append(info["t_in"])
            obs = next_obs

        obs_arr = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        act_arr = torch.tensor(act_buf, dtype=torch.long)
        old_logp_arr = torch.tensor(logp_buf, dtype=torch.float32)
        advs, rets = compute_gae(np.array(rew_buf), np.array(val_buf), np.array(done_buf), 0.0)
        advs_t = torch.tensor((advs - advs.mean()) / (advs.std() + 1e-8), dtype=torch.float32)
        rets_t = torch.tensor(rets, dtype=torch.float32)

        ep_kl, ep_clip, ep_ent, ep_vloss = [], [], [], []
        for _ in range(4):
            logits, vals = model(obs_arr)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act_arr)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - old_logp_arr)
            surr1 = ratio * advs_t
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advs_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(vals.squeeze(-1), rets_t)
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                approx_kl = (old_logp_arr - new_logp).mean().item()
                clip_frac = ((ratio - 1.0).abs() > 0.2).float().mean().item()
            ep_kl.append(approx_kl)
            ep_clip.append(clip_frac)
            ep_ent.append(entropy.item())
            ep_vloss.append(value_loss.item())

        history["return"].append(sum(rew_buf) * 10.0)
        history["entropy"].append(np.mean(ep_ent))
        history["kl"].append(np.mean(ep_kl))
        history["clip_frac"].append(np.mean(ep_clip))
        history["value_loss"].append(np.mean(ep_vloss))
        history["final_kwh"].append(info["cum_kwh"])
        history["avg_temp"].append(np.mean(temps))

    torch.save(model.state_dict(), f"ppo_ac_{reward_mode}_seed{seed}.pt")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--mode", type=str, default="shaped", choices=["naive", "shaped"])
    args = parser.parse_args()

    all_returns = []
    for s in range(args.seeds):
        h = train_seed(seed=s, episodes=args.episodes, reward_mode=args.mode)
        all_returns.append(h["return"][-10:])
        print(f"[Seed {s}] Final 10-ep Return: {np.mean(h['return'][-10:]):.2f} | kWh: {np.mean(h['final_kwh'][-10:]):.1f} | Avg Temp: {np.mean(h['avg_temp'][-10:]):.2f}C")

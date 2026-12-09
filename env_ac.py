import gymnasium as gym
from gymnasium import spaces
import numpy as np

class OneRoomAC_Env(gym.Env):
    """
    자취방 원룸 전기세 누진세 방어형 스마트 에어컨 제어 환경
    - Markov State: (실내온도, 실외온도, 월 누적 전력량(kWh), 남은 스텝 비율)
    - Action: Discrete(3) -> 0: OFF, 1: 약냉방(절전), 2: 강냉방
    - Reward Mode:
        'naive': 단순 쾌적 보상 - 전기세 (Specification Gaming 유발용)
        'shaped': 불쾌지수 페널티 + 누진세 페널티 + Potential-based Shaping
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, reward_mode="shaped", max_steps=720, seed=None):
        super().__init__()
        self.reward_mode = reward_mode
        self.max_steps = max_steps  # 30일 * 24시간 = 720 스텝 (1스텝 = 1시간)
        self.target_temp = 25.0

        # Action: 0 (OFF), 1 (Low AC: 0.6kW), 2 (High AC: 1.5kW)
        self.action_space = spaces.Discrete(3)

        # Observation: [T_in, T_out, cum_kwh, rem_ratio] (Normalized)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(4,), dtype=np.float32
        )

        self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.reset(seed=seed)

    def _get_obs(self):
        # Input Scaling (Slide p.5)
        t_in_norm = (self.t_in - 25.0) / 5.0
        t_out_norm = (self.t_out - 28.0) / 6.0
        kwh_norm = (self.cum_kwh - 250.0) / 150.0
        rem_ratio = (self.max_steps - self.step_count) / self.max_steps
        return np.array([t_in_norm, t_out_norm, kwh_norm, rem_ratio], dtype=np.float32)

    def _phi(self, t_in):
        # Potential function: 목표 온도(25도)에 가까울수록 높은 퍼텐셜
        return -0.5 * abs(t_in - self.target_temp)

    def _calc_step_cost(self, prev_kwh, new_kwh):
        # 한국 주택용 저압 누진세 단순화 (200kWh 이하: 120원, 200~400: 214원, 400 초과: 307원)
        def total_bill(kwh):
            if kwh <= 200:
                return kwh * 0.12
            elif kwh <= 400:
                return 200 * 0.12 + (kwh - 200) * 0.214
            else:
                return 200 * 0.12 + 200 * 0.214 + (kwh - 400) * 0.307
        return total_bill(new_kwh) - total_bill(prev_kwh)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.step_count = 0
        self.t_in = float(self.np_random.uniform(26.0, 29.0))
        self.t_out = 28.0
        self.cum_kwh = 0.0
        return self._get_obs(), {}

    def step(self, action):
        prev_t_in = self.t_in
        prev_kwh = self.cum_kwh

        # 하루 주기 외기 온도 변화 + 노이즈
        hour = self.step_count % 24
        self.t_out = 29.0 + 4.5 * np.sin(2 * np.pi * (hour - 9) / 24.0) + self.np_random.normal(0, 0.3)

        # 냉방 출력 및 소비 전력 (1시간 기준 kWh)
        power_map = {0: 0.05, 1: 0.55, 2: 1.35}  # 0.05는 기본 대기전력/냉장고
        cooling_map = {0: 0.0, 1: 1.2, 2: 2.8}

        kwh_used = power_map[int(action)]
        cooling = cooling_map[int(action)]

        # 열역학 뉴턴 냉각/가열 법칙 근사 (단열 계수 0.18)
        self.t_in = self.t_in + 0.18 * (self.t_out - self.t_in) - cooling + self.np_random.normal(0, 0.1)
        self.t_in = float(np.clip(self.t_in, 18.0, 38.0))
        self.cum_kwh += kwh_used
        self.step_count += 1

        step_cost = self._calc_step_cost(prev_kwh, self.cum_kwh)
        temp_diff = abs(self.t_in - self.target_temp)

        if self.reward_mode == "naive":
            # [Specification Gaming 사례] 쾌적 보상이 작고 전기세 페널티가 커서 에어컨을 꺼버리는 꼼수 유발
            comfort = 0.2 if temp_diff <= 1.5 else 0.0
            reward = comfort - 1.5 * step_cost
        else:
            # [개선된 보상 + Potential-based Shaping]
            discomfort_penalty = -0.3 * max(0.0, temp_diff - 1.0) ** 2
            heatstroke_penalty = -3.0 if self.t_in >= 30.0 else 0.0
            shaping = 0.99 * self._phi(self.t_in) - self._phi(prev_t_in)
            reward = discomfort_penalty + heatstroke_penalty - 0.8 * step_cost + shaping

        # 마감 시간(30일 종료)은 과제 자체의 종료이므로 terminated=True (Slide p.7)
        terminated = bool(self.step_count >= self.max_steps)
        truncated = False

        info = {
            "t_in": self.t_in,
            "cum_kwh": self.cum_kwh,
            "step_cost": step_cost,
            "temp_diff": temp_diff,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

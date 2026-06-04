from collections import deque
import random

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Фиксация seed для воспроизводимости
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# 1. Реализация среды GridWorld 5x5
class GridWorld:
    def __init__(self):
        self.size = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        self.walls = {(2, 2), (2, 3)}  # Стены в центре
        self.reset()

    def reset(self):
        self.agent_pos = self.start
        return self._get_state()

    def _get_state(self):
        # One-hot кодирование позиции агента
        state = np.zeros(self.size * self.size, dtype=np.float32)
        idx = self.agent_pos[0] * self.size + self.agent_pos[1]
        state[idx] = 1.0
        return state

    def step(self, action):
        # 0: Вверх, 1: Вправо, 2: Вниз, 3: Влево
        x, y = self.agent_pos
        if action == 0:
            x = max(0, x - 1)
        elif action == 1:
            y = min(self.size - 1, y + 1)
        elif action == 2:
            x = min(self.size - 1, x + 1)
        elif action == 3:
            y = max(0, y - 1)

        new_pos = (x, y)

        # Награды
        if new_pos in self.walls:
            reward = -5.0
            done = False
        elif new_pos == self.goal:
            reward = 10.0
            self.agent_pos = new_pos
            done = True
        else:
            reward = -1.0  # Штраф за каждый шаг для поиска кратчайшего пути
            self.agent_pos = new_pos
            done = False

        return self._get_state(), reward, done


# 2. Полносвязная нейросеть (DQN)
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)


# 3. Буфер памяти (Replay Buffer)
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return np.array(state), action, reward, np.array(next_state), done

    def __len__(self):
        return len(self.buffer)


# 4. Параметры обучения
EPOCHS = 300
MAX_STEPS = 50
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.975
BATCH_SIZE = 32
LR = 0.001
TARGET_UPDATE = 10

env = GridWorld()
policy_net = DQN(25, 4)
target_net = DQN(25, 4)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayBuffer(2000)

epsilon = EPS_START
episode_lengths = []

# 5. Главный цикл обучения
for epoch in range(EPOCHS):
    state = env.reset()
    steps = 0
    done = False

    while not done and steps < MAX_STEPS:
        # Эпсилон-жадный выбор
        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0)
                action = policy_net(state_t).argmax().item()

        next_state, reward, done = env.step(action)
        memory.push(state, action, reward, next_state, done)

        state = next_state
        steps += 1

        # Обновление весов нейросети
        if len(memory) >= BATCH_SIZE:
            b_state, b_action, b_reward, b_next_state, b_done = memory.sample(BATCH_SIZE)

            b_state_t = torch.FloatTensor(b_state)
            b_action_t = torch.LongTensor(b_action).unsqueeze(1)
            b_reward_t = torch.FloatTensor(b_reward).unsqueeze(1)
            b_next_state_t = torch.FloatTensor(b_next_state)
            b_done_t = torch.FloatTensor(b_done).unsqueeze(1)

            # Текущие Q-значения
            current_q = policy_net(b_state_t).gather(1, b_action_t)

            # Target Q-значения
            with torch.no_grad():
                next_q = target_net(b_next_state_t).max(1)[0].unsqueeze(1)
                target_q = b_reward_t + (1 - b_done_t) * GAMMA * next_q

            loss = nn.MSELoss()(current_q, target_q)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    epsilon = max(EPS_END, epsilon * EPS_DECAY)
    episode_lengths.append(steps)

    if epoch % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

# 6. Сохранение результатов
plt.figure(figsize=(10, 5))
plt.plot(episode_lengths, color='#2b5c8f', linewidth=1.2, label='Длина эпизода')
if len(episode_lengths) >= 10:
    rolling_avg = np.convolve(episode_lengths, np.ones(10) / 10, mode='valid')
    plt.plot(range(9, len(episode_lengths)), rolling_avg, color='#e06666', linewidth=2, label='Скользящее среднее (10)')
plt.title('Процесс обучения DQN агента на поле 5x5')
plt.xlabel('Эпизод')
plt.ylabel('Количество шагов')
plt.ylim(0, MAX_STEPS + 2)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('learned_policy.png', dpi=300)
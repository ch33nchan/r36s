import random
import json
import os
from collections import defaultdict

class QLearningAgent:
    def __init__(self):
        self.q_table = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        self.lr = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
    
    def get_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        return self.q_table[state].index(max(self.q_table[state]))
    
    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state][action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * max(self.q_table[next_state])
        
        self.q_table[state][action] += self.lr * (target_q - current_q)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump({
                'q_table': dict(self.q_table),
                'epsilon': self.epsilon
            }, f)
    
    def load(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
                for state_str, q_vals in data['q_table'].items():
                    state = eval(state_str)
                    self.q_table[state] = q_vals
                self.epsilon = data.get('epsilon', 0.01)

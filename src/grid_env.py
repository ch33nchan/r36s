import random
from collections import defaultdict

class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.goal = (size-1, size-1)
        self.reset()
    
    def reset(self):
        self.agent_pos = (0, 0)
        return self.agent_pos
    
    def step(self, action):
        x, y = self.agent_pos
        
        if action == 0 and y > 0: 
            y -= 1
        elif action == 1 and y < self.size-1: 
            y += 1
        elif action == 2 and x > 0: 
            x -= 1
        elif action == 3 and x < self.size-1: 
            x += 1
        
        self.agent_pos = (x, y)
        reward = 10.0 if self.agent_pos == self.goal else -0.1
        done = self.agent_pos == self.goal
        
        return self.agent_pos, reward, done, {}
    
    def render(self):
        print(f"Agent: {self.agent_pos} Goal: {self.goal}")
        for y in range(self.size):
            row = ""
            for x in range(self.size):
                if (x,y) == self.agent_pos:
                    row += "A "
                elif (x,y) == self.goal:
                    row += "G " 
                else:
                    row += ". "
            print(row)
        print()

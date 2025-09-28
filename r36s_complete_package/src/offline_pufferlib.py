"""
Offline PufferLib Alternative - No Internet Dependencies
High-performance vectorized environments for R36S
"""

import numpy as np
import threading
import queue
import time
from collections import deque
import multiprocessing as mp

class OfflineReplayBuffer:
    def __init__(self, capacity=50000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.lock = threading.Lock()
    
    def add(self, experience):
        with self.lock:
            self.buffer.append(experience)
    
    def sample(self, batch_size=32):
        with self.lock:
            if len(self.buffer) < batch_size:
                return []
            
            indices = np.random.choice(len(self.buffer), batch_size, replace=False)
            return [self.buffer[i] for i in indices]
    
    def __len__(self):
        return len(self.buffer)

class VectorizedEnvironments:
    def __init__(self, env_fns, num_workers=4):
        self.num_envs = len(env_fns)
        self.num_workers = min(num_workers, self.num_envs)
        
        # Create environments
        self.envs = [fn() for fn in env_fns]
        
        # Threading for parallel execution
        self.executor = None
        self.results_queue = queue.Queue()
        
        print(f"Created {self.num_envs} vectorized environments")
        print(f"Using {self.num_workers} worker threads")
    
    def reset(self):
        """Reset all environments"""
        observations = []
        for env in self.envs:
            obs = env.reset()
            observations.append(obs)
        return observations
    
    def step(self, actions):
        """Step all environments with given actions"""
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        
        # Sequential execution for simplicity (can be parallelized)
        results = []
        for env, action in zip(self.envs, actions):
            try:
                obs, reward, done, info = env.step(action)
                results.append((obs, reward, done, info))
            except Exception as e:
                # Fallback for failed environments
                obs = [0.0] * 10
                results.append((obs, -1.0, True, {}))
        
        # Unpack results
        observations, rewards, dones, infos = zip(*results)
        return list(observations), list(rewards), list(dones), list(infos)
    
    def render(self, env_id=0):
        """Render specific environment"""
        if 0 <= env_id < self.num_envs:
            if hasattr(self.envs[env_id], 'render'):
                self.envs[env_id].render()

class OfflinePufferSystem:
    def __init__(self, game_types=['snake', 'breakout', 'cartpole'], num_envs=8):
        print("Initializing Offline PufferLib System...")
        
        from game_environments import SnakeGame, BreakoutGame, CartPoleGame
        
        # Create environment factory functions
        env_factories = {
            'snake': lambda: SnakeGame(12),
            'breakout': lambda: BreakoutGame(12, 8),
            'cartpole': lambda: CartPoleGame()
        }
        
        # Create mixed environments
        env_fns = []
        for i in range(num_envs):
            game_type = game_types[i % len(game_types)]
            env_fns.append(env_factories[game_type])
        
        # Initialize vectorized environments
        self.vec_envs = VectorizedEnvironments(env_fns, num_workers=4)
        self.num_envs = num_envs
        
        # Experience buffer
        self.replay_buffer = OfflineReplayBuffer(capacity=100000)
        
        # Performance tracking
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        self.fps_tracker = deque(maxlen=60)
        
        print(f"Offline PufferLib System ready with {num_envs} environments")
    
    def collect_experience(self, agent, num_steps=1000):
        """Collect experience using the agent"""
        print(f"Collecting {num_steps} steps of experience...")
        
        observations = self.vec_envs.reset()
        episode_rewards = [0.0] * self.num_envs
        episode_lengths = [0] * self.num_envs
        
        steps_collected = 0
        start_time = time.time()
        
        while steps_collected < num_steps:
            step_start = time.time()
            
            # Get actions from agent
            actions = []
            for obs in observations:
                if hasattr(agent, 'get_action'):
                    action = agent.get_action(obs, epsilon=0.1)
                else:
                    # Fallback random action
                    action = np.random.randint(0, 4)
                actions.append(action)
            
            # Step environments
            next_observations, rewards, dones, infos = self.vec_envs.step(actions)
            
            # Store experiences
            for i in range(self.num_envs):
                experience = {
                    'obs': observations[i],
                    'action': actions[i],
                    'reward': rewards[i],
                    'next_obs': next_observations[i],
                    'done': dones[i]
                }
                self.replay_buffer.add(experience)
                
                episode_rewards[i] += rewards[i]
                episode_lengths[i] += 1
                
                # Handle episode completion
                if dones[i]:
                    self.episode_rewards.append(episode_rewards[i])
                    self.episode_lengths.append(episode_lengths[i])
                    episode_rewards[i] = 0.0
                    episode_lengths[i] = 0
            
            observations = next_observations
            steps_collected += self.num_envs
            
            # Track FPS
            step_time = time.time() - step_start
            fps = self.num_envs / max(step_time, 0.001)
            self.fps_tracker.append(fps)
            
            # Progress update
            if steps_collected % (num_steps // 10) == 0:
                avg_fps = np.mean(self.fps_tracker) if self.fps_tracker else 0
                avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
                print(f"  Step {steps_collected:5d}/{num_steps}: "
                      f"FPS={avg_fps:6.1f}, Avg Reward={avg_reward:+6.2f}, "
                      f"Buffer={len(self.replay_buffer)}")
        
        total_time = time.time() - start_time
        print(f"Experience collection completed in {total_time:.2f}s")
        
        return {
            'steps_collected': steps_collected,
            'avg_fps': np.mean(self.fps_tracker) if self.fps_tracker else 0,
            'avg_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'buffer_size': len(self.replay_buffer)
        }
    
    def train_agent(self, agent, num_iterations=100):
        """Train agent using collected experience"""
        print(f"Training agent for {num_iterations} iterations...")
        
        if len(self.replay_buffer) < 1000:
            print("Not enough experience in buffer. Collecting more...")
            self.collect_experience(agent, 2000)
        
        training_losses = []
        batch_size = 32
        
        for iteration in range(num_iterations):
            # Sample batch from replay buffer
            batch = self.replay_buffer.sample(batch_size)
            
            if not batch:
                continue
            
            # Train on batch
            batch_loss = 0.0
            for experience in batch:
                if hasattr(agent, 'manual_train_step'):
                    loss = agent.manual_train_step(
                        experience['obs'],
                        experience['action'],
                        experience['reward'],
                        experience['next_obs'],
                        experience['done']
                    )
                    batch_loss += loss
                elif hasattr(agent, 'train_step'):
                    loss = agent.train_step(
                        experience['obs'],
                        experience['action'],
                        experience['reward'],
                        experience['next_obs'],
                        experience['done']
                    )
                    batch_loss += loss
            
            avg_loss = batch_loss / len(batch)
            training_losses.append(avg_loss)
            
            if iteration % 20 == 0:
                recent_loss = np.mean(training_losses[-20:]) if training_losses else 0
                print(f"  Training iteration {iteration:3d}: Loss={recent_loss:.6f}")
        
        print("Agent training completed!")
        return {
            'iterations': num_iterations,
            'avg_loss': np.mean(training_losses) if training_losses else 0,
            'final_loss': training_losses[-1] if training_losses else 0
        }
    
    def benchmark_performance(self, agent, num_episodes=10):
        """Benchmark agent performance"""
        print(f"Benchmarking agent performance over {num_episodes} episodes...")
        
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(min(num_episodes, self.num_envs)):
            obs = self.vec_envs.envs[episode].reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(500):  # Max steps per episode
                if hasattr(agent, 'get_action'):
                    action = agent.get_action(obs, epsilon=0.0)  # No exploration
                else:
                    action = np.random.randint(0, 4)
                
                obs, reward, done, _ = self.vec_envs.envs[episode].step(action)
                episode_reward += reward
                episode_length += 1
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            print(f"  Episode {episode+1}: Reward={episode_reward:+6.2f}, Length={episode_length}")
        
        results = {
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'avg_length': np.mean(episode_lengths),
            'max_reward': np.max(episode_rewards),
            'min_reward': np.min(episode_rewards)
        }
        
        print(f"Benchmark Results:")
        print(f"  Average Reward: {results['avg_reward']:+6.2f} ± {results['std_reward']:.2f}")
        print(f"  Average Length: {results['avg_length']:.1f}")
        print(f"  Max Reward: {results['max_reward']:+6.2f}")
        
        return results

def test_offline_puffer():
    print("Testing Offline PufferLib System...")
    
    # Create system
    system = OfflinePufferSystem(
        game_types=['snake', 'breakout', 'cartpole'],
        num_envs=6
    )
    
    # Mock agent for testing
    class MockAgent:
        def get_action(self, obs, epsilon=0.1):
            return np.random.randint(0, 4)
        
        def manual_train_step(self, obs, action, reward, next_obs, done):
            return abs(reward) * 0.1  # Mock loss
    
    agent = MockAgent()
    
    # Test experience collection
    exp_results = system.collect_experience(agent, num_steps=2000)
    print(f"Experience collection results: {exp_results}")
    
    # Test training
    train_results = system.train_agent(agent, num_iterations=50)
    print(f"Training results: {train_results}")
    
    # Test benchmarking
    bench_results = system.benchmark_performance(agent, num_episodes=5)
    print(f"Benchmark results: {bench_results}")
    
    print("Offline PufferLib test completed!")

if __name__ == "__main__":
    test_offline_puffer()

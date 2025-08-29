import gymnasium as gym
import numpy as np
import os
import ale_py
import pygame
import time
from PIL import Image
import torch
import cv2
import random
from collections import deque
from policy_grad import PolicyGradientAgent

gym.register_envs(ale_py)


def create_pacman_env(render_mode=None):
    if render_mode:
        env = gym.make("ALE/Pacman-v5", frameskip=4, repeat_action_probability=0.0, render_mode=render_mode)
    else:
        env = gym.make("ALE/Pacman-v5", frameskip=4, repeat_action_probability=0.0)
    return env


def preprocess_observation(obs):
    # converting RGB to grayscale
    if len(obs.shape) == 3 and obs.shape[2] == 3:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    else:
        gray = obs
    
    # resizing to 84x84
    gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    
    # normalization
    gray = gray.astype(np.float32) / 255.0
    gray = np.expand_dims(gray, axis=-1)
    
    return gray


def reward_shaping(reward, lives, prev_lives):
    shaped_reward = reward
    
    if lives < prev_lives:
        shaped_reward -= 10

    if reward > 0:
        shaped_reward *= 2
    
    return shaped_reward

class HumanAdviceInterface:
    
    def __init__(self, advice_frequency=1000, render_before=100, render_after=100):
        self.advice_frequency = advice_frequency
        self.render_before = render_before
        self.render_after = render_after
        self.advice_count = 0
        self.human_advice_given = 0
        self.should_render = False
        self.render_until_step = 0
        
        pygame.init()
        self.display = None
        self.font = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.YELLOW = (255, 255, 0)
        self.GREEN = (0, 255, 0)
        self.BLUE = (0, 0, 255)
        
        # Action mapping
        self.action_map = {
            pygame.K_UP: 1,     # UP
            pygame.K_RIGHT: 2,  # RIGHT
            pygame.K_DOWN: 4,   # DOWN
            pygame.K_LEFT: 3,   # LEFT
            pygame.K_SPACE: 0,  # NOOP
        }
    
    def setup_display(self, window_size=(800, 600)):
        if self.display is None:
            self.display = pygame.display.set_mode(window_size)
            pygame.display.set_caption("Pacman training with human advice")
    
    def cleanup_display(self):
        if self.display:
            pygame.display.quit()
            self.display = None
    
    def should_render_now(self, timestep):
        return self.should_render and timestep <= self.render_until_step
    
    def start_rendering(self, timestep, render_after_steps):
        self.should_render = True
        self.render_until_step = timestep + render_after_steps
        if self.display is None:
            self.setup_display()
    
    def stop_rendering(self):
        self.should_render = False
        if self.display:
            self.cleanup_display()
    
    def render_state(self, obs, is_advice_request=False):
        if self.display is None:
            self.setup_display()
        
        obs_array = obs.astype(np.uint8)
        
        if len(obs_array.shape) == 3:
            if obs_array.shape[2] == 3:
                pass
            elif obs_array.shape[2] == 1: 
                obs_array = np.repeat(obs_array, 3, axis=2)
            else:
                obs_array = np.repeat(obs_array[:, :, 0:1], 3, axis=2)
        else:
            obs_array = np.stack([obs_array] * 3, axis=2)
        
        image = Image.fromarray(obs_array, 'RGB')
        image = image.resize((800, 600), Image.Resampling.LANCZOS)
        
        mode, size, data = image.mode, image.size, image.tobytes()
        pygame_image = pygame.image.fromstring(data, size, mode)
        
        self.display.fill(self.BLACK)
        self.display.blit(pygame_image, (0, 0))
        
        # adding text if it's an advice request
        if is_advice_request:
            overlay = pygame.Surface((800, 600))
            overlay.set_alpha(80)
            overlay.fill(self.BLACK)
            self.display.blit(overlay, (0, 0))
            
            advice_text = "Provide advice using arrow keys"
            text_surface = self.font.render(advice_text, True, self.YELLOW)
            text_rect = text_surface.get_rect(center=(400, 30))
            self.display.blit(text_surface, text_rect)
        
        pygame.display.update()
    
    def request_human_advice(self, obs, step_count, episode_count, agent_action, env=None):
        self.advice_count += 1
        print(f"Advice Request #{self.advice_count} - Step {step_count}, Episode {episode_count}")
        print(f"Agent would choose action: {agent_action}")
        print("Training paused - waiting for human advice...")
        print("Use arrow keys to give advice")
        
        if env is not None:
            rgb_obs = env.render()
        else:
            rgb_obs = obs
        
        self.render_state(rgb_obs, is_advice_request=True)
        
        action = None
        
        while action is None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.cleanup_display()
                    return None
                elif event.type == pygame.KEYDOWN:
                    if event.key in self.action_map:
                        action = self.action_map[event.key]
                        self.human_advice_given += 1
                        print(f"Human advised action: {action}")
                        self.start_rendering(step_count, self.render_after)
                        break
                    elif event.key == pygame.K_ESCAPE:
                        print("Advice request cancelled")
                        return None
            
            time.sleep(0.01)
        
        return action


def evaluate_agent(agent, env, num_episodes=10):
    eval_rewards = []
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        obs = preprocess_observation(obs)
        agent.reset_frame_buffer()
        
        episode_reward = 0
        
        while True:
            action, _, _ = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            obs = preprocess_observation(obs)
            
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        eval_rewards.append(episode_reward)
    
    return np.mean(eval_rewards)


def train(advice_frequency=1000, render_before=100, render_after=100, num_episodes=2000):
    print("Starting Policy Gradient training on ALE Pacman with Human Advice...")
    print(f"Training for {num_episodes} episodes")
    print(f"Advice frequency: every {advice_frequency} steps")
    print(f"Rendering starts {render_before} steps before advice")
    print(f"Rendering continues {render_after} steps after advice")
    
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("No GPU detected, using CPU")
    
    env = create_pacman_env(render_mode="rgb_array")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    sample_obs, _ = env.reset()
    preprocessed_obs = preprocess_observation(sample_obs)
    
    num_frames = 4
    state_shape = (num_frames, preprocessed_obs.shape[0], preprocessed_obs.shape[1], 1)
    num_actions = env.action_space.n
    
    agent = PolicyGradientAgent(
        state_shape=state_shape,
        num_actions=num_actions,
        learning_rate=3e-4,
        gamma=0.99,
        entropy_coef=0.1,
        device='auto'
    )
    
    model_path = "pacman_agent.pth"
    if os.path.exists(model_path):
        print(f"Found pretrained model: {model_path}")
        print("Loading pretrained agent for continued training...")
        agent.load(model_path)
        print("Pretrained model loaded successfully!")
    else:
        print("No pretrained model found. Starting training from scratch.")
    
    advice_interface = HumanAdviceInterface(advice_frequency, render_before, render_after)
    
    episode_rewards = deque(maxlen=100)
    episode_lengths = deque(maxlen=100)
    training_losses = deque(maxlen=100)
    
    initial_lr = 3e-4
    min_lr = 1e-5
    
    start_time = time.time()
    timestep = 0
    
    try:
        for episode in range(num_episodes):
            obs, info = env.reset()
            obs = preprocess_observation(obs)
            initial_lives = info.get('lives', 3)
            prev_lives = initial_lives
            
            agent.reset_frame_buffer()
            
            episode_reward = 0
            episode_length = 0
            episode_losses = []
            
            exploration_steps = max(0, 50 - episode // 20)
            
            while True:
                if timestep > 0 and (timestep + render_before) % advice_frequency == 0:
                    advice_interface.start_rendering(timestep, render_before + render_after)
                    print(f"Rendering started at step {timestep} ({render_before} steps before advice)")
                
                if episode_length < exploration_steps and random.random() < 0.3:
                    action = env.action_space.sample()
                    _, log_prob, entropy = agent.select_action(obs)
                else:
                    action, log_prob, entropy = agent.select_action(obs)
                
                # checking if advice is needed
                if timestep > 0 and timestep % advice_frequency == 0:
                    print(f"\n{'='*60}")
                    print(f"ADVICE REQUEST at step {timestep}, episode {episode + 1}")
                    print(f"{'='*60}")
                    human_advice = advice_interface.request_human_advice(
                        obs, timestep, episode + 1, action, env
                    )
                    
                    if human_advice is None:
                        print("Training stopped by user")
                        break
                    
                    action = human_advice
                    print(f"Training continued with human advice: {action}")
                
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_obs = preprocess_observation(next_obs)
                
                # reward shaping
                current_lives = info.get('lives', prev_lives)
                shaped_reward = reward_shaping(reward, current_lives, prev_lives)
                prev_lives = current_lives
                
                if advice_interface.should_render_now(timestep):
                    if env is not None:
                        rgb_obs = env.render()
                        advice_interface.render_state(rgb_obs, is_advice_request=False)
                
                if advice_interface.should_render and timestep > advice_interface.render_until_step:
                    advice_interface.stop_rendering()
                    print(f"Rendering stopped at step {timestep}")
                
                agent.store_transition(log_prob, entropy, shaped_reward)
                
                episode_reward += reward
                episode_length += 1
                timestep += 1
                obs = next_obs
                
                if terminated or truncated:
                    break
            
            loss_info = agent.update_policy()
            if loss_info:
                episode_losses.append(loss_info['total_loss'])
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            if episode_losses:
                training_losses.append(np.mean(episode_losses))
            
            if episode > 500:
                decay_factor = max(0.1, 1.0 - (episode - 500) / (num_episodes - 500))
                new_lr = initial_lr * decay_factor
                new_lr = max(new_lr, min_lr)
                for param_group in agent.optimizer.param_groups:
                    param_group['lr'] = new_lr
            
            avg_loss = np.mean(training_losses) if training_losses else 0
            current_lr = agent.optimizer.param_groups[0]['lr']
            
            print(f"Episode {episode + 1:5d} | "
                  f"Reward: {episode_reward:6.2f} | "
                  f"Length: {episode_length:5d} | "
                  f"Loss: {avg_loss:6.4f} | "
                  f"LR: {current_lr:.2e}")
            
            if (episode + 1) % 100 == 0:
                eval_reward = evaluate_agent(agent, env, num_episodes=20)
                print(f"Evaluation at episode {episode + 1}: Avg Reward = {eval_reward:.2f}")
        
        agent.save("pacman_agent.pth")
        print(f"\nFinal model saved as 'pacman_agent.pth'")
        
        total_time = time.time() - start_time
        print(f"\nTraining completed successfully!")
        print(f"Total episodes: {num_episodes}")
        print(f"Total time: {total_time/3600:.2f} hours")
        print(f"Final average reward: {np.mean(episode_rewards):.2f}")
        print(f"Best episode reward: {max(episode_rewards):.2f}")
        print(f"Total advice requests: {advice_interface.advice_count}")
        print(f"Human advice given: {advice_interface.human_advice_given}")
        if advice_interface.advice_count > 0:
            print(f"Advice acceptance rate: {advice_interface.human_advice_given/advice_interface.advice_count*100:.1f}%")
        
        return agent
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("Model not saved - training was incomplete")
    
    finally:
        env.close()
        advice_interface.cleanup_display()
    
    return None


if __name__ == "__main__":
    ADVICE_FREQUENCY = 1000 
    RENDER_BEFORE = 100
    RENDER_AFTER = 100
    
    print("Pacman Training with Policy Gradient and Human Advice")
    print("=" * 60)
    print(f"Advice frequency: every {ADVICE_FREQUENCY} steps")
    print(f"Rendering starts {RENDER_BEFORE} steps before advice")
    print(f"Rendering continues {RENDER_AFTER} steps after advice")
    print("Training will pause indefinitely until advice is given.")
    print("Use arrow keys to give advice, SPACE for NOOP, ESC to skip.")
    print("=" * 60)
    
    agent = train(advice_frequency=ADVICE_FREQUENCY, render_before=RENDER_BEFORE, render_after=RENDER_AFTER)
    
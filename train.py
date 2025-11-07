import torch
import gymnasium as gym
import csv
import time
from datetime import datetime
from collections import deque
from dqn_standard import DQNAgent
from dqn_vae import VAEDQNAgent
from utils import save_agent_checkpoint

def train(agent, env_name, num_episodes, batch_size, target_update_frequency, 
          agent_name="Agent", csv_filename=None, checkpoint_interval=None, 
          checkpoint_dir="checkpoints"):
    env = gym.make(env_name)
    episode_rewards = []
    episode_lengths = []
    episode_times = []
    buffer_sizes = []
    epsilon_values = []
    
    # Running statistics
    recent_rewards = deque(maxlen=100)
    start_time = time.time()
    
    # Setup CSV logging
    date_time_nano = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if csv_filename is None:
        csv_filename = f"{agent_name.lower().replace(' ', '_')}_metrics_{date_time_nano}.csv"
    
    with open(csv_filename, 'w', newline='') as csvfile:
        fieldnames = ['episode', 'total_reward', 'episode_length', 'episode_time', 
                      'buffer_size', 'epsilon', 'avg_reward_last_100', 
                      'cumulative_time', 'steps_done']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i_episode in range(num_episodes):
            episode_start = time.time()
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            total_reward = 0
            steps = 0

            while True:
                action = agent.select_action(state)
                observation, reward, terminated, truncated, _ = env.step(action.item())
                total_reward += reward
                steps += 1
                reward = torch.tensor([reward], device=agent.device)
                done = terminated or truncated

                if terminated:
                    next_state = None
                else:
                    next_state = torch.tensor(observation, dtype=torch.float32, device=agent.device).unsqueeze(0)

                agent.memory.push(state, action, reward, next_state, done)

                state = next_state

                agent.optimize_model(batch_size)

                if done:
                    episode_time = time.time() - episode_start
                    episode_rewards.append(total_reward)
                    episode_lengths.append(steps)
                    episode_times.append(episode_time)
                    buffer_sizes.append(len(agent.memory))
                    recent_rewards.append(total_reward)
                    
                    # Calculate epsilon
                    eps_threshold = agent.epsilon_end + (agent.epsilon_start - agent.epsilon_end) * \
                        (1. - min(1., agent.steps_done / agent.epsilon_decay))
                    epsilon_values.append(eps_threshold)
                    
                    # Calculate running average
                    avg_reward_100 = sum(recent_rewards) / len(recent_rewards)
                    cumulative_time = time.time() - start_time
                    
                    # Write to CSV
                    writer.writerow({
                        'episode': i_episode,
                        'total_reward': total_reward,
                        'episode_length': steps,
                        'episode_time': episode_time,
                        'buffer_size': len(agent.memory),
                        'epsilon': eps_threshold,
                        'avg_reward_last_100': avg_reward_100,
                        'cumulative_time': cumulative_time,
                        'steps_done': agent.steps_done
                    })
                    
                    # Print progress every 50 episodes
                    if i_episode % 50 == 0:
                        print(f"[{agent_name}] Episode {i_episode}/{num_episodes} | "
                              f"Reward: {total_reward:.1f} | "
                              f"Avg(100): {avg_reward_100:.2f} | "
                              f"Eps: {eps_threshold:.3f} | "
                              f"Buffer: {len(agent.memory)} | "
                              f"Time: {episode_time:.3f}s")
                    
                    # Save checkpoint at intervals
                    if checkpoint_interval and (i_episode + 1) % checkpoint_interval == 0:
                        save_agent_checkpoint(
                            agent, 
                            agent_name.lower().replace(' ', '_'),
                            i_episode + 1,
                            avg_reward_100,
                            checkpoint_dir
                        )
                    
                    break

            if i_episode % target_update_frequency == 0:
                agent.update_target_net()

    env.close()
    
    # Save final checkpoint (unless it was already saved on the last episode)
    if checkpoint_interval:
        # If the last episode was already saved by the interval, skip duplicate save
        if num_episodes % checkpoint_interval != 0:
            final_avg = sum(recent_rewards) / len(recent_rewards)
            save_agent_checkpoint(
                agent,
                agent_name.lower().replace(' ', '_'),
                num_episodes,
                final_avg,
                checkpoint_dir
            )
    
    # Print final summary
    final_avg = sum(episode_rewards[-100:]) / min(100, len(episode_rewards))
    total_time = time.time() - start_time
    print(f"\n[{agent_name}] Training Complete!")
    print(f"Final Avg Reward (last 100): {final_avg:.2f}")
    print(f"Total Training Time: {total_time:.2f}s")
    print(f"Metrics saved to: {csv_filename}")
    
    return episode_rewards

import gymnasium
import PyFlyt.gym_envs
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

env = gymnasium.make("PyFlyt/QuadX-Wind-v1",
            sparse_reward = False,
            flight_dome_size = 20.0,
            start_pos_dict={
                "x": 0.0,
                "y": 0.0,
                "z": 10.0,
            },
            goal_state_dict={
                "x": 0.0,
                "y": 0.0,
                "z": 10.0,
            },
            render_mode='human',
        )

save_path = f'results/dense/QuadX-Hover-v4/ppo.zip'
model = PPO.load(save_path)

while True:
    mean_ep_rewards, std_ep_rewards = evaluate_policy(model, env, n_eval_episodes=1, deterministic=True,
            render=False,
            return_episode_rewards = False,)

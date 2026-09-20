import argparse
import gymnasium as gym
import PyFlyt.gym_envs
import numpy as np
import os
import gc
import csv
from datetime import datetime
import pandas as pd

from stable_baselines3 import A2C, DDPG, DQN, SAC, TD3, PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3.common.evaluation import evaluate_policy

from PyFlyt.gym_envs.quadx_envs.quadx_pole_waypoints_env import QuadXPoleWaypointsEnv
from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import QuadXWaypointsEnv
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env import FixedwingWaypointsEnv
from PyFlyt.gym_envs import FlattenWaypointEnv

from tqdm import tqdm

DEFAULT_ENV = 0
DEFAULT_ALGO = 0
DEFAULT_MODE = 0
DEFAULT_LOWER_BOUND = 0
DEFAULT_UPPER_BOUND = 0
DEFAULT_REWARD_OUTPUT = 0

envs = ["PyFlyt/QuadX-Hover-v4", "PyFlyt/QuadX-Pole-Balance-v4",
        "PyFlyt/QuadX-Ball-In-Cup-v4", "PyFlyt/QuadX-Pole-Waypoints-v4",
        "PyFlyt/QuadX-Waypoints-v4", "PyFlyt/Fixedwing-Waypoints-v3", "PyFlyt/Rocket-Landing-v4"]

algos = ['a2c', 'ddpg', 'sac', 'td3', 'ppo']
def get_model_saved(algo_str, env_name, env_test):
    save_path = f'results/dense/{env_name}/{algo_str}.zip'
    if(algo_str == 'a2c'):
        return A2C.load(save_path, env_test)
    elif(algo_str == 'ddpg'):
        return DDPG.load(save_path, env_test)
    elif(algo_str == 'dqn'):
        return DQN.load(save_path, env_test)
    elif(algo_str == 'sac'):
        return SAC.load(save_path, env_test)
    elif(algo_str == 'td3'):
        return TD3.load(save_path, env_test)
    elif(algo_str == 'ppo'):
        return PPO.load(save_path, env_test)

def read_schedule(path):
    sch_list = []
    with open(path, "r") as fp:
        for line in fp:
            parts = line.split()
            for i in range(8):
                parts[i] = float(parts[i])
            sch_list.append(parts)
    return sch_list

def give_str(num):
    if num < 0:
        return 'm'+str(-num)
    return str(num)

def save_data_list(algo_str, env_str, data, mode, lower_bound):
    df = pd.DataFrame(data)
    p_name, env_name = env_str.split('/')
    f_name = f"cfiles/{env_name}_{algo_str}_{mode}_{lower_bound}_varying_roll.csv"
    df.to_csv(f_name, index=True, header=['episode rewards', 'Episode Length'],
            index_label='Episode_No')

def save_data_mean(algo_str, env_str, data, mode, lower_bound):
    df = pd.DataFrame(data)
    p_name, env_name = env_str.split('/')
    f_name = f"cfiles/{env_name}_{algo_str}_{mode}_{lower_bound}_varying_roll.csv"
    df.to_csv(f_name, index=True, header=['Lower_Bound',
        'Mean episode rewards', 'Std episode rewards'], index_label='Config_No')

def test(algo_str, env_str, mode, lower_bound, upper_bound):
    pack_name, env_name= env_str.split('/')
    Z = 10.0
    start_pos = np.array([[0.0, 0.0, Z]])
    start_orn = np.array([[0.0, 0.0, 0.0]])
    goal_state = np.array([0.0, 0.0, Z])
    adaptive_train_flag = True
    pos_orn_flag = 1
    flag = 0
    lower_bound *= (3.14/180)
    upper_bound *= (3.14/180)
    flight_dome_size = 150
    reward_flag = 0
    env_test = make_vec_env(env_str, n_envs=16, vec_env_cls=SubprocVecEnv,
            env_kwargs={'render_mode': 'rgb_array',
                'adaptive_train_flag': adaptive_train_flag,
                'pos_orn_flag': pos_orn_flag,
                'flag': flag,
                'mode': mode,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'flight_dome_size': flight_dome_size,
                'start_pos': start_pos,
                'start_orn': start_orn,
                'sparse_reward': reward_flag,
                'goal_state': goal_state,
                'max_duration_seconds': 10},
            vec_env_kwargs=dict(start_method='fork'),)
    '''
    env_test = gym.make(env_str, render_mode='rgb_array',
            start_pos=start_pos,
            start_orn=start_orn)
    '''
    if(str(type(env_test.observation_space)) == "<class 'gymnasium.spaces.dict.Dict'>"):
        env_test = gym.make(env_str, render_mode='rgb_array')
        context_length = 4
        env_test = FlattenWaypointEnv(env_test, context_length)
    model = get_model_saved(algo_str, env_name, env_test)
    #vec_env = model.get_env()
    #obs = vec_env.reset()
    #for i in range(200):
    #   action, states = model.predict(obs)
    #    obs, rewards, dones, info = vec_env.step(action)
    #return
    return_episode_rewards = True
    if(return_episode_rewards == True):
        print("HI")
        list_rewards, list_ep_lengths = evaluate_policy(model, env_test,
                n_eval_episodes=1000, deterministic=False,
                render=False,
                return_episode_rewards = True,)
        return (list_rewards, list_ep_lengths)
    else:
        mean_ep_rewards, std_ep_rewards = evaluate_policy(model, env_test,
                n_eval_episodes=1000, deterministic=False,
                render=True,
                return_episode_rewards = False,)
        return (mean_ep_rewards, std_ep_rewards)
    env_test.close()
    '''
    obs = vec_env.reset()
    for i in range(200):
        action, states = model.predict(obs)
        obs, rewards, dones, info = vec_env.step(action)
    '''

def main(env_num=DEFAULT_ENV, algo_num=DEFAULT_ALGO,
        mode=DEFAULT_MODE,
        lower_bound=DEFAULT_LOWER_BOUND,
        upper_bound=DEFAULT_UPPER_BOUND,
        rewards_output=DEFAULT_REWARD_OUTPUT):
    if(rewards_output):
        list_ep_rewards, list_ep_lengths = test(algos[algo_num], envs[env_num], mode,
                lower_bound, upper_bound)
        data = {"list_ep_rewards": list_ep_rewards, "list_ep_lengths":
                list_ep_lengths}
        save_data_list(algos[algo_num], envs[env_num], data, mode, lower_bound)
    else:
        mean_ep_rewards, std_ep_rewards = test(algos[algo_num], envs[env_num], mode,
                lower_bound, upper_bound)
        data.append([lower_bound, mean_ep_rewards, std_ep_rewards])
        save_data_mean(algos[algo_num], envs[env_num], data, mode, lower_bound)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
            prog='robustness.py',
            description='checks robustness of trained drones to changes in\
                    starting position')
    parser.add_argument('env_num', type=int, default=DEFAULT_ENV, help='which environment to train')
    parser.add_argument('algo_num', type=int, default=DEFAULT_ALGO, help='which\
            trained model to use')
    parser.add_argument('mode', type=int, default=DEFAULT_MODE, help='which\
        mode of sampling to use')
    parser.add_argument('lower_bound', type=int, default=DEFAULT_LOWER_BOUND,
            help='lower_bound')
    parser.add_argument('upper_bound', type=int, default=DEFAULT_UPPER_BOUND,
            help='upper_bound')
    parser.add_argument('rewards_output', type=int,
            default=DEFAULT_REWARD_OUTPUT, help='0 for mean 1 for full list')
    ARGS = parser.parse_args()
    main(**vars(ARGS))

'''
modify gym_envs/quadx_envs/quadx_hover_env.py to take start position and
orientation as arguments


'''

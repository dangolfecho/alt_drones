import argparse
import gymnasium as gym
import PyFlyt.gym_envs
import pandas as pd
import numpy as np
import os
import gc
import csv
from datetime import datetime

from stable_baselines3 import A2C, DDPG, DQN, SAC, TD3, PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback

from PyFlyt.gym_envs.quadx_envs.quadx_pole_waypoints_env import QuadXPoleWaypointsEnv
from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import QuadXWaypointsEnv
from PyFlyt.gym_envs.fixedwing_envs.fixedwing_waypoints_env import FixedwingWaypointsEnv
from PyFlyt.gym_envs import FlattenWaypointEnv

from normwrap import NormalizePosGoal

from typing import List

DEFAULT_TRAIN_FLAG = 1
DEFAULT_ENV = 0
DEFAULT_ALGO = 4
DEFAULT_ADAPTIVE_TRAIN_FLAG = 0
DEFAULT_POS_ORN_FLAG = 0
DEFAULT_FLAG = 0
DEFAULT_MODE = 0
DEFAULT_LOWER_BOUND = 0.0
DEFAULT_UPPER_BOUND = 3.14
DEFAULT_REWARD_TYPE = 0
DEFAULT_REWARD_FUNC_TYPE = 0
DEFAULT_POS_VAL = 0
DEFAULT_Z_VAL = 0

envs = ["PyFlyt/QuadX-Hover-v4", "PyFlyt/QuadX-Pole-Balance-v4",
        "PyFlyt/QuadX-Ball-In-Cup-v4", "PyFlyt/QuadX-Pole-Waypoints-v4",
        "PyFlyt/QuadX-Waypoints-v4", "PyFlyt/Fixedwing-Waypoints-v3",
        "PyFlyt/Rocket-Landing-v4",
        "PyFlyt/QuadX-GC-Hover-v1",]
#quadpolewaypoints as well as quadwaypoints bug
#fixedwingwaypoints also - 3, 4, 5

env_config = {
        'render_mode': 'rgb_array',
}

def get_date():
    return datetime.today().strftime('%Y-%m-%d %H-%M-%S')

def reg_env_creator(config, env_str):
    if(env_str == envs[3]):
        def create_env():
            env = QuadXPoleWaypointsEnv(**config)
            context_length = config.get('context_length', 4)
            env = FlattenWaypointEnv(env, context_length)
            return env
    elif(env_str == envs[4]):
        def create_env():
            env = QuadXWaypointsEnv(**config)
            context_length = config.get('context_length', 4)
            env = FlattenWaypointEnv(env, context_length)
            return env
    elif(env_str == envs[5]):
        def create_env():
            env = FixedwingWaypointsEnv(**config)
            context_length = config.get('context_length', 4)
            env = FlattenWaypointEnv(env, context_length)
            return env
    return create_env

def get_model_fresh(algo_str, env_train, n_actions):
    policy_type = 'MlpPolicy'
    if(algo_str == 'a2c'):
        return A2C(policy_type, env_train, verbose=1)
    elif(algo_str == 'ddpg'):
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        return DDPG(policy_type, env_train, action_noise=action_noise, verbose=1)
    elif(algo_str == 'dqn'):
        return DQN(policy_type, env_train, verbose=1)
    elif(algo_str == 'sac'):
        return SAC(policy_type, env_train, verbose=1)
    elif(algo_str == 'td3'):
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        return TD3(policy_type, env_train, action_noise=action_noise, verbose=1)
    elif(algo_str == 'ppo'):
        return PPO(policy_type, env_train, verbose=1)

def get_model_saved(algo_str, env_name, env_test, sparse_flag, reward_func_str):
    if(sparse_flag):
        save_path = f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}.zip'
        #save_path = f'results/sparse_{reward_func_str}/{env_name}/{algo_str}.zip'
    else:
        save_path = f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}.zip'
        #save_path = f'results/dense_{reward_func_str}/{env_name}/{algo_str}.zip'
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

def model_exists(algo_str, env_name, reward_flag, reward_func_str):
    if(reward_flag):
        save_path = f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}.zip'
        #save_path = f'results/sparse_{reward_func_str}/{env_name}/{algo_str}.zip'
    else:
        save_path = f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}.zip'
        #save_path = f'results/dense_{reward_func_str}/{env_name}/{algo_str}.zip'
    if (os.path.isfile(save_path)):
        return 1
    else:
        return 0

def get_run_num(log_path):
    dirs = os.listdir(log_path)
    if(len(dirs) == 0):
        return 0
    run_nums = []
    for filename in dirs:
        if('run' in filename):
            _, num = filename.split('_')#run_i gets split into run, i
            run_nums.append(int(num))
    num = max(run_nums)
    return num

def run(algo_str, env_str, reward_flag, timesteps=1e4, to_train=True, continue_training=1):
    if(to_train):
        train(algo_str, env_str, timesteps, continue_training, reward_flag)
    else:
        test(algo_str, env_str, reward_flag, reward_func_str)

def train(algo_str: str,
        env_str: str,
        continue_training: int =1,
        adaptive_train_flag: bool = False,
        pos_orn_flag: bool = False,
        flag: int = 0,
        mode: int = 0,
        lower_bound: float = 0.0,
        upper_bound: float = 0.0,
        reward_type: int = 0,
        reward_func: int = 0,
        pos_val: int = 0,
        z_val: int = 0,
        ):
    reward_flag = True if (reward_type == 1) else False
    #training_steps = 32768*16
    #training_steps = 8e6
    #training_steps = 1e7
    training_steps = 1e4
    pack_name, env_name = env_str.split('/')
    Z = float(z_val)
    pos_val = float(pos_val)
    start_state = {'x': 0.0, 'y': 0.0, 'z': Z}
    start_orn = {'r': 0.0, 'p': 0.0, 'y': 0.0}
    goal_state = {'x': 0.0, 'y': 0.0, 'z': Z}
    goal_lower_bound = {'x': -(pos_val), 'y': -(pos_val), 'z': 0.5}
    goal_upper_bound = {'x': pos_val, 'y': pos_val, 'z': Z}
    start_pos_lower_bound = {'x': -(pos_val), 'y': -(pos_val), 'z': 0.5}
    start_pos_upper_bound = {'x': pos_val, 'y': pos_val, 'z': Z}
    flight_dome_size = int(np.sqrt(2*(pos_val**2) + Z**2)) + 10
    env_train = make_vec_env(env_str, n_envs=16, vec_env_cls=SubprocVecEnv,
            env_kwargs={'render_mode': 'rgb_array',
                'adaptive_train_flag': adaptive_train_flag,
                'pos_orn_flag': pos_orn_flag,
                'flag': flag,
                'mode': mode,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'flight_dome_size': flight_dome_size,
                'start_pos_dict': start_state,
                'start_orn_dict': start_orn,
                'goal_state_dict': goal_state,
                'sparse_reward': reward_flag,
                'reward_func': reward_func,
                'goal_lower_bound': goal_lower_bound,
                'goal_upper_bound': goal_upper_bound,
                'start_pos_lower_bound': start_pos_lower_bound,
                'start_pos_upper_bound': start_pos_upper_bound,
                'max_duration_seconds': 20,},
            vec_env_kwargs=dict(start_method='fork'),
            wrapper_class=NormalizePosGoal,)
    if (str(type(env_train.observation_space)) == "<class 'gymnasium.spaces.dict.Dict'>"):
        env_train = make_vec_env(reg_env_creator(env_config, env_str), n_envs=16, seed=0,
                vec_env_cls=SubprocVecEnv,)
    reward_func_str = "custom" if reward_func else "default"
    if(reward_flag):
        log_path = f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}/'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    else:
        log_path = f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}/'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    run_num = get_run_num(log_path)
    log_path += f'run_{run_num+1}/'

    new_logger = configure(log_path, ['csv'])
    n_actions = env_train.action_space.shape[-1]
    print(model_exists(algo_str, env_name, reward_flag, reward_func_str))
    if(model_exists(algo_str, env_name, reward_flag, reward_func_str)):
        if(continue_training):
            model = get_model_saved(algo_str, env_name, env_train, reward_flag,
                    reward_func_str)
            model.set_logger(new_logger)
        else:
            model = get_model_fresh(algo_str, env_train, n_actions)
            model.set_logger(new_logger)
    else:
        model = get_model_fresh(algo_str, env_train, n_actions)
        model.set_logger(new_logger)


    checkpoint_callback = CheckpointCallback(
            save_freq=10000,
            save_path=log_path+'models/',
            name_prefix="iter_",
    )
    if(algo_str == 'ppo'):
        model.learn(total_timesteps=training_steps, log_interval=1,
        #model.learn(total_timesteps=32768*16, log_interval=1,
                progress_bar=True, callback=checkpoint_callback)
    else:
        model.learn(total_timesteps=training_steps, log_interval=10,
                progress_bar=True, callback=checkpoint_callback)
    if(reward_flag):
        model.save(f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}')
    else:
        model.save(f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}')
    
    if(reward_flag):
        if(continue_training):
            if(os.path.isfile(f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}/info.txt')):
                with open(f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'a', newline='') as fp:
                    csv_writer = csv.writer(fp, delimiter=',')
                    csv_writer.writerow([str(training_steps), get_date()])
            else:
                with open(f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'w', newline='') as fp:
                    csv_writer = csv.writer(fp, delimiter=',')
                    csv_writer.writerow(['No_of_iterations', 'Date'])
                    csv_writer.writerow([str(training_steps), get_date()])
        else:
            with open(f'gcrl/sparse_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'w', newline='') as fp:
                csv_writer = csv.writer(fp, delimiter=',')
                csv_writer.writerow(['No_of_iterations', 'Date'])
                csv_writer.writerow([str(training_steps), get_date()])
    else:
        if(continue_training):
            if(os.path.isfile(f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}/info.txt')):
                with open(f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'a', newline='') as fp:
                    csv_writer = csv.writer(fp, delimiter=',')
                    csv_writer.writerow([str(training_steps), get_date()])
            else:
                with open(f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'w', newline='') as fp:
                    csv_writer = csv.writer(fp, delimiter=',')
                    csv_writer.writerow(['No_of_iterations', 'Date'])
                    csv_writer.writerow([str(training_steps), get_date()])
        else:
            with open(f'gcrl/dense_{reward_func_str}/{env_name}/{algo_str}/info.txt', 'w', newline='') as fp:
                csv_writer = csv.writer(fp, delimiter=',')
                csv_writer.writerow(['No_of_iterations', 'Date'])
                csv_writer.writerow([str(training_steps), get_date()])

    settings_path = log_path + 'setting.txt'
    with open(settings_path, 'w') as fp:
        fp.write(f'Training steps: {training_steps}\n')
        fp.write(f'adaptive_train_flag :{adaptive_train_flag}\n')
        fp.write(f'pos_orn_flag: {pos_orn_flag}\n')
        fp.write(f'flag: {flag}\n')
        fp.write(f'mode: {mode}\n')
        fp.write(f'lower_bound: {lower_bound}\n')
        fp.write(f'upper_bound: {upper_bound}\n')
        fp.write(f'flight_dome_size: {flight_dome_size}\n')
        fp.write(f'start_pos: {start_state}\n')
        fp.write(f'goal_state: {goal_state}\n')
        fp.write(f'reward func: {reward_func}\n')
        fp.write(f'goal_lower_bound: {goal_lower_bound}\n')
        fp.write(f'goal_upper_bound: {goal_upper_bound}\n')
        fp.write(f'start_pos_lower_bound: {start_pos_lower_bound}\n')
        fp.write(f'start_pos_upper_bound: {start_pos_upper_bound}\n')

    del env_train
    gc.collect()
    del model
    gc.collect()

def test(algo_str, env_str, reward_func_str):
    pack_name, env_name= env_str.split('/')
    env_test = gym.make(env_str, render_mode='human')
    if(str(type(env_test.observation_space)) == "<class 'gymnasium.spaces.dict.Dict'>"):
        env_test = gym.make(env_str, render_mode='human')
        context_length = 4
        env_test = FlattenWaypointEnv(env_test, context_length)
    model = get_model_saved(algo_str, env_name, env_test, reward_flag,
            reward_func_str)
    vec_env = model.get_env()
    obs = vec_env.reset()
    reward_list = []
    for i in range(200):
        action, states = model.predict(obs)
        obs, rewards, dones, info = vec_env.step(action)
        reward_list.append(rewards)
    reward_df = pd.DataFrame(reward_list)
    reward_df.to_csv('rewards.csv')

def main(train_flag=DEFAULT_TRAIN_FLAG, env_num=DEFAULT_ENV,
         algo_num=DEFAULT_ALGO, adaptive_train_flag=DEFAULT_ADAPTIVE_TRAIN_FLAG,
        pos_orn_flag=DEFAULT_POS_ORN_FLAG, flag=DEFAULT_FLAG,
        mode=DEFAULT_MODE, lower_bound=DEFAULT_LOWER_BOUND,
        upper_bound=DEFAULT_UPPER_BOUND, reward_type=DEFAULT_REWARD_TYPE,
        reward_func=DEFAULT_REWARD_FUNC_TYPE,
        pos_val=DEFAULT_POS_VAL, z_val=DEFAULT_Z_VAL,):
    algos = ['a2c', 'ddpg', 'sac', 'td3', 'ppo']
    env = envs[env_num]
    print(env)
    #env, algo, continue_training, adaptive_train, pos_orn_flag, flag, mode, lower_bound,
    #upper_bound, prev_bound
    if(train_flag):
        train(algos[algo_num], env, 1, adaptive_train_flag, pos_orn_flag, flag,
              mode, lower_bound, upper_bound, reward_type, reward_func,
              pos_val, z_val)
    else:
        test(algos[algo_num], env, 1, adaptive_train_flag, pos_orn_flag, flag, mode, lower_bound,
                upper_bound, reward_type, reward_func)
    #train(algos[algo_num], env, 1, True, pos_orn_flag, flag, mode, lower_bound,
            #upper_bound, reward_type)
    #run(algos[algo_num], env, ts, False)
    #run(algos[algo_num], env, ts, True)
    #run("dqn", env, ts, True) - since dqn only works for discrete environments

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
            prog='goal_conditioned_learn.py',
            description='does goal conditioned training runs',
            )
    parser.add_argument('--train_flag', type=int, default=DEFAULT_TRAIN_FLAG,
            help='whether to test or train')
    parser.add_argument('--env_num', type=int, default=DEFAULT_ENV, help='which\
        environment to use')
    parser.add_argument('--algo_num', type=int, default=DEFAULT_ALGO, help='which\
            algorithm to train')
    parser.add_argument('--adaptive_train_flag', type=int,
            default=DEFAULT_ADAPTIVE_TRAIN_FLAG, help='whether to use constant\
            position or sample from a range of positions')
    parser.add_argument('--pos_orn_flag', type=int, default=DEFAULT_POS_ORN_FLAG,
            help='which initial value to change')
    parser.add_argument('--flag', type=int, default=DEFAULT_FLAG,
            help='which parameter to vary')
    parser.add_argument('--mode', type=int, default=DEFAULT_MODE,
            help='which mode of sampling')
    parser.add_argument('--lower_bound', type=float, default=DEFAULT_LOWER_BOUND,
            help='lower limit of interval')
    parser.add_argument('--upper_bound', type=float, default=DEFAULT_UPPER_BOUND,
            help='upper limit of interval')
    parser.add_argument('--reward_type', type=int, default=DEFAULT_REWARD_TYPE,
            help='0 if dense 1 if sparse')
    parser.add_argument('--reward_func', type=int,
            default=DEFAULT_REWARD_FUNC_TYPE,
            help='0 if default 1 if custom')
    parser.add_argument('--pos_val', type=int,
            default=DEFAULT_POS_VAL,
            help='scaling position range')
    parser.add_argument('--z_val', type=int,
            default=DEFAULT_Z_VAL,
            help='scaling height range')
    ARGS = parser.parse_args()
    main(**vars(ARGS))
'''
for env in envs:
    print(env)
    run("a2c", env, ts, True)
    run("ddpg", env, ts, True)
    #run("dqn", env, ts, True) - since dqn only works for discrete environments
    run("sac", env, ts, True)
    run("td3", env, ts, True)
    run("ppo", env, 2048*16*(1), True)

for env in envs:
    #run("a2c", env, to_train=False)
    #run("ddpg", env, to_train=False)
    #run("dqn", env, to_train=False)
    #run("sac", env, to_train=False)
    #run("td3", env, to_train=False)
    run("ppo", env, to_train=False)
#vec_env = make_vec_env("CartPole-v1", n_envs=4)
vec_env = make_vec_env("PyFlyt/QuadX-Hover-v4", n_envs=4)

model = A2C("MlpPolicy", vec_env, verbose=1)
model.learn(total_timesteps=25000)
model.save("a2c_quadx_hover")

del model 

model = A2C.load("a2c_quadx_hover")

obs = vec_env.reset()

for i in range(200):
    action, _states = model.predict(obs)
    obs, rewards, done, info = vec_env.step(action)
    vec_env.render("human")
'''

#!/bin/sh
#python learn_changing_orien.py train_flag env algo adaptive_train_flag pos_orn_flag, param_flag, mode lower_bound
#upper_bound  reward_density reward_func_type
python goal_conditioned_learn.py "--train_flag" 1 "--env_num" 7 "--algo_num" 4\
    "--adaptive_train_flag" 0 "--pos_orn_flag" 0 "--flag" 0 "--mode" 0 \
    "--lower_bound" 0 "--upper_bound" 0 "--reward_type" 0 \
    "--reward_func" 0 "--pos_val" "5" "--z_val" "10"
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.0 0.0 0 1 
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.3 0.3 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.4 0.4 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.5 0.5 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.5825 0.5825 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.665 0.665 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.7475 0.7475 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.8300000000000001 0.8300000000000001 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.9125000000000001 0.9125000000000001 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -0.995 0.995 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.0775000000000001 1.0775000000000001 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.1600000000000001 1.1600000000000001 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.2425000000000002 1.2425000000000002 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.3250000000000002 1.3250000000000002 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.4075000000000002 1.4075000000000002 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.49 1.49 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.5725 1.5725 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.655 1.655 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.7375 1.7375 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.82 1.82 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.9025 1.9025 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -1.985 1.985 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.0675 2.0675 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.1500000000000004 2.1500000000000004 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.2325 2.2325 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.3150000000000004 2.3150000000000004 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.3975 2.3975 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.48 2.48 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.5625 2.5625 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.645 2.645 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.7275 2.7275 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.81 2.81 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.8925 2.8925 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -2.975 2.975 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -3.0575 3.0575 0 0
#python learn_changing_orien.py 1 0 4 1 1 0 0 -3.14 3.14 0 0

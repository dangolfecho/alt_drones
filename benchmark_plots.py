import matplotlib.pyplot as plt
import pandas as pd

df0 = pd.read_csv("cfiles/save/save.csv")

print(df0.mean())
data = []

index_val = 0

for i in range(0, 80, 20):
    if(i == 40):
        continue
    df = pd.read_csv(f'cfiles/save/QuadX-Hover-v4_ppo_2_{i}_varying_roll.csv')
    _, b, c = df.mean()
    data.append((b, c))

info = ("Episode Rewards", "Episode Lengths")
means = {
        '0-20': [data[0][index_val]],
        '20-40': [data[1][index_val]],
        '60-80': [data[2][index_val]],
        }

fig, ax = plt.subplots(layout='constrained')

res = ax.grouped_bar(means, tick_labels=[info[index_val]], group_spacing=1)
for container in res.bar_containers:
    ax.bar_label(container, padding=3)

#ax.set_ylim(-250, 500)

plt.show()

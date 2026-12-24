import matplotlib.pyplot as plt
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
import sklearn

np.random.seed(88)

a = np.random.normal(size=1000, loc=0.0, scale=1.0)
b = np.random.uniform(low=-3.0, high=3.0, size=1000)
c = np.concatenate((np.random.normal(size=500, loc=-2.0, scale=0.5), np.random.normal(size=500, loc=2.0, scale=0.5)))
np.random.shuffle(c)
np.savez('samples.npz', A=a, B=b, C=c)

iris = sklearn.datasets.load_iris(as_frame=True)
df = iris.data.copy()

df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df['species'] = iris.target.map(dict(enumerate(iris.target_names)))
iris_values = iris.data.to_numpy()

print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df['species'].value_counts())

def cast_table(arg):
    print('count\tmin\tmax\tmean\tmed\tstd\tq0.25\tq0.75\trange\tIQR')
    for i in arg:
        q25, q75 = np.quantile(i, [0.25, 0.75])
        print(f'{i.size}\t{np.min(i):.4f}\t{np.max(i):.4f}\t{np.mean(i):.4f}\t{np.median(i):.4f}\t{np.std(i):.4f}\t{q25:.4f}\t{q75:.4f}\t{np.max(i) - np.min(i):.4f}\t{q75 - q25:.4f}')

cast_table((a, b, c))
print('\n')
cast_table(iris_values.T)
print('\n')

species = df['species'].to_numpy()
lengths = iris_values[:, 2]
setosa = lengths[species == 'setosa']
virginica = lengths[species == 'virginica']
versicolor = lengths[species == 'versicolor']

print(f'{'species':<12}\tcount\tmean\tmedian\tstd')
for i in ((setosa, 'setosa'), (virginica, 'virginica'), (versicolor, 'versicolor')):
    spec = i[1]
    i = i[0]
    print(f'{spec:<12}\t{i.size}\t{np.mean(i):.4f}\t{np.median(i):.4f}\t{np.std(i):.4f}')


sorted_a = np.sort(a)
print('первые 5:', sorted_a[:5])
print('последние 5:', sorted_a[-5:])

stds = [np.std(i) for i in (a, b, c)]
max_std_index = np.argmax(stds)
print(f'max std: {('A', 'B', 'C')[max_std_index]} {stds[max_std_index]:.4f}')

q25, q75 = np.quantile(iris_values, [0.25, 0.75], axis=0)
iqrs = q75 - q25
max_iqr_index = np.argmax(iqrs)
print(f'max IQR: {('sepal_length', 'sepal_width', 'petal_length', 'petal_width')[max_iqr_index]} {iqrs[max_iqr_index]:.2f} см')

folder = Path(__file__).parent

names = iris.target_names
groups = (setosa, versicolor, virginica)
features = list(df.columns[:4])

bins = np.linspace(np.min((a, b, c)), np.max((a, b, c)), 21)
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for i in range(3):
    data = (a, b, c)[i]
    ax[i].hist(data, bins=bins, edgecolor='white')
    ax[i].axvline(np.mean(data), color='red', label='Среднее')
    ax[i].axvline(np.median(data), color='black', ls='--', label='Медиана')
    ax[i].set_title(f'Выборка {('A', 'B', 'C')[i]}')
    ax[i].set_xlabel('Значение')
    ax[i].legend()
ax[0].set_ylabel('Число наблюдений')
plt.tight_layout()
plt.savefig(folder / '3_1.png')

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for i in range(3):
    n = (5, 15, 40)[i]
    ax[i].hist(c, bins=n, range=(c.min(), c.max()), edgecolor='white')
    ax[i].set_title(f'Выборка C, интервалов: {n}')
    ax[i].set_xlabel('Значение')
    ax[i].set_ylabel('Число наблюдений')
plt.tight_layout()
plt.savefig(folder / '3_2.png')

plt.figure()
counts = [np.sum(species == i) for i in names]
labels = [f'{i} ({i / species.size:.1%})' for i in counts]

bars = plt.bar(names, counts)
plt.bar_label(bars, labels=labels)
plt.ylim(0, max(counts) * 1.2)
plt.title('Количество ирисов по видам')
plt.xlabel('Вид')
plt.ylabel('Число растений')
plt.savefig(folder / '3_3.png')

pfig = go.Figure(go.Bar(x=names, y=counts, text=labels, textposition='outside'))
pfig.update_layout(title='Количество ирисов по видам', xaxis_title='Вид',
                  yaxis_title='Число растений', yaxis_range=[0, max(counts) * 1.2])
pfig.write_html(folder / '3_3.html')

plt.figure()
plt.boxplot(groups, whis=1.5)
plt.xticks([1, 2, 3], names)
plt.title('Длина лепестка по видам ирисов')
plt.xlabel('Вид')
plt.ylabel('Длина лепестка, см')
plt.savefig(folder / '3_4.png')

for i in range(3):
    data = groups[i]
    q25, q75 = np.quantile(data, [0.25, 0.75])
    print(f'{names[i]}: медиана {np.median(data):.2f}, IQR {q75 - q25:.2f} см')

plt.figure()
widths = iris_values[:, 3]
pfig = go.Figure()
for i in names:
    x = lengths[species == i]
    y = widths[species == i]
    plt.scatter(x, y, label=i)
    pfig.add_scatter(x=x, y=y, mode='markers', name=i)

title = 'Связь длины и ширины лепестка'
plt.title(title)
plt.xlabel('Длина лепестка, см')
plt.ylabel('Ширина лепестка, см')
plt.legend()
plt.savefig(folder / '3_5.png')

pfig.update_layout(title=title, xaxis_title='Длина лепестка, см',
                  yaxis_title='Ширина лепестка, см')
pfig.write_html(folder / '3_5.html')

corr = np.corrcoef(iris_values.T)
pfig = go.Figure(go.Heatmap(z=corr, x=features, y=features, zmin=-1, zmax=1,
                           colorscale='RdBu', texttemplate='%{z:.2f}'))
pfig.update_layout(title='Корреляции Пирсона между измерениями Iris')
pfig.update_yaxes(autorange='reversed')
pfig.write_html(folder / '3_6.html')

max_i, max_j = 0, 1
for i in range(len(features)):
    for j in range(i + 1, len(features)):
        if abs(corr[i, j]) > abs(corr[max_i, max_j]):
            max_i, max_j = i, j

print(f'{features[max_i]} и {features[max_j]}: r = {corr[max_i, max_j]:.4f}')

def ecdf(data, names):
    left = np.min(np.concatenate(data)) - 0.3
    right = np.max(np.concatenate(data)) + 0.3
    colors = ('tab:blue', 'tab:orange', 'tab:green')
    for i in range(len(data)):
        x = np.sort(data[i])
        y = np.arange(1, x.size + 1) / x.size
        med = np.median(x)
        x = np.concatenate(([left], x, [right]))
        y = np.concatenate(([0], y, [1]))
        plt.step(x, y, where='post', color=colors[i], label=f'{names[i]}, медиана {med:.2f}')
        plt.scatter(med, 0.5, color=colors[i], zorder=3)
    plt.axhline(0.5, color='grey', ls='--')
    plt.ylim(0, 1.02)
    plt.ylabel('Накопленная доля наблюдений')
    plt.grid(alpha=0.3)


plt.figure(figsize=(9, 5))
ecdf((a, b, c), 'ABC')
plt.title('Эмпирические функции распределения A, B, C')
plt.xlabel('Значение')
plt.legend()
plt.tight_layout()
plt.savefig(folder / '3_8a.png')

plt.figure(figsize=(9, 5))
ecdf(groups, names)
plt.axvline(4, color='grey', ls=':', label='4 см')
plt.title('Распределение длины лепестка по видам')
plt.xlabel('Длина лепестка, см')
plt.legend()
plt.tight_layout()
plt.savefig(folder / '3_8b.png')

print('Прямой подсчёт для длины лепестка до 4 см включительно')
for i in range(3):
    data = groups[i]
    print(f'{names[i]}: {np.sum(data <= 4)} из {data.size}, доля {np.mean(data <= 4):.0%}')

n = versicolor.size
mean = np.mean(versicolor)
med = np.median(versicolor)
print(f'versicolor, n = {n}, среднее = {mean:.4f} см, медиана = {med:.4f} см')

means = []
medians = []
for i in range(1000):
    sample = np.random.choice(versicolor, size=n, replace=True)
    means.append(np.mean(sample))
    medians.append(np.median(sample))

np.savetxt(folder / 'bootstrap.csv', np.column_stack((means, medians)),
           delimiter=',', header='mean,median', comments='', fmt='%.6f')

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
bins = np.histogram_bin_edges(means + medians, bins=20)
for i in range(2):
    data = (means, medians)[i]
    value = (mean, med)[i]
    ax[i].hist(data, bins=bins, edgecolor='white')
    ax[i].axvline(value, color='red', ls='--', label=f'Исходное значение {value:.3f} см')
    ax[i].set_title(('Среднее', 'Медиана')[i])
    ax[i].set_xlabel('Длина лепестка, см')
    ax[i].legend()

ax[0].set_ylabel('Число повторов')
fig.suptitle('Бутстреп длины лепестка versicolor, 1000 повторов')
plt.tight_layout()
plt.savefig(folder / '5.png')

mean_std = np.std(means)
med_std = np.std(medians)
print(f'Стандартное отклонение средних: {mean_std:.4f} см')
print(f'Стандартное отклонение медиан: {med_std:.4f} см')
if mean_std < med_std:
    print('У versicolor медиана менялась сильнее. Среднее оказалось устойчивее.')
elif mean_std > med_std:
    print('У versicolor среднее менялось сильнее. Медиана оказалась устойчивее.')
else:
    print('Разброс средних и медиан одинаковый.')

print(f'Графики PNG и интерактивные HTML сохранены в {folder.resolve()}')
plt.show()

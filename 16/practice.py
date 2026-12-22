import pandas as pd
import matplotlib.pyplot as plt
file = 'data.csv'

df = pd.read_csv(file)
print(df.head())
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated().sum())
df = df.drop_duplicates().copy()
df['homework'] = df['homework'].fillna(df['homework'].mean())
print(df.isna().sum())

mean_att = df['attendance'].mean()
max_hours = df['study_hours'].max()
passed_cnt = int((df['passed'] == 1).sum())
passed_pct = float((df['passed'] == 1).mean() * 100)
low_att_ids = df[df['attendance'] < 50]['student_id'].tolist()
print(f'Средняя посещаемость: {mean_att:.2f}%')
print(f'Максимум часов подготовки: {max_hours}')
print(f'Сдали: {passed_cnt} ({passed_pct:.2f}%)')
print(f'ID с посещаемостью < 50%: {low_att_ids}, количество: {len(low_att_ids)}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df['attendance'], bins=15, color='#4C72B0', edgecolor='black')
axes[0].set_title('Распределение посещаемости студентов')
axes[0].set_xlabel('Посещаемость, %')
axes[0].set_ylabel('Количество студентов')
counts = df['passed'].map({0: 'Не сдал (0)', 1: 'Сдал (1)'}).value_counts().reindex(['Сдал (1)', 'Не сдал (0)'])
axes[1].bar(counts.index, counts.values, color=['#55A868', '#C44E52'], edgecolor='black')
axes[1].set_title('Результаты экзамена')
axes[1].set_xlabel('Статус сдачи')
axes[1].set_ylabel('Количество студентов')
plt.tight_layout()
plt.show()

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
group_data = df[['attendance', 'study_hours']].copy()
scaled = StandardScaler().fit_transform(group_data)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
group_data['cluster'] = km.fit_predict(scaled)
print(group_data['cluster'].value_counts())
summary = group_data.groupby('cluster')['attendance'].mean()
print(summary)

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

source = pd.read_csv(file).drop_duplicates()
features = ['attendance', 'homework', 'study_hours']
X = source[features]
y = source['passed']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
train = scaler.fit_transform(imputer.fit_transform(X_train))
test = scaler.transform(imputer.transform(X_test))
tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree3.fit(train, y_train)

tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
tree5.fit(train, y_train)
lr = LogisticRegression(max_iter=1000)
lr.fit(train, y_train)
models = {'tree3': tree3, 'tree5': tree5, 'lr': lr}
scores = {}
for name, model in models.items():
    prediction = model.predict(test)
    scores[name] = accuracy_score(y_test, prediction)
    print(name, scores[name])

student = pd.DataFrame([[72, 13, 14]], columns=features)
prepared = scaler.transform(imputer.transform(student))
best = models['tree5']
result = best.predict(prepared)[0]
print('Прогноз', result)

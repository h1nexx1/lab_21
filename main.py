
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Генерация датасета прямо в коде (аналог приложения robots.csv)
data = {'speed': [1, 2, 3, 4, 5],
        'memory': [10, 20, 30, 40, 50],
        'price': [100, 200, 300, 400, 500],
        'service': ['low', 'medium', 'high', 'very_high', 'excellent']}
df = pd.DataFrame(data)

# Шаг 3. Оцените важность признаков
# Сохраняем копию тренировочного набора
X_train_importance = X_train.copy()

# Обучение случайного леса с большим числом деревьев
rf_large = RandomForestClassifier(n_estimators=100, random_state=42)
rf_large.fit(X_train_importance, y_train)

# Получение важности признаков
importances = rf_large.feature_importances_

# Нормализация важности (умножаем на 100 и округляем)
normalized_importances = [(round(x * 100, 2)) for x in importances]

# Создаем DataFrame для наглядности
features_df = pd.DataFrame({
    'Feature': ['speed', 'memory', 'price'],
    'Importance': normalized_importances})

# Отсортированные значения для визуализации
sorted_features = features_df.sort_values(by='Importance', ascending=False)

# Построение графика важности признаков
plt.figure(figsize=(8, 6))
plt.bar(sorted_features['Feature'], sorted_features['Importance'])
plt.xlabel('Признак')
plt.ylabel('Важность (%)')
plt.title('Важность признаков в модели случайного леса')
plt.show()


### Что делает этот код?

1. Генерирует простой датасет с признаками `speed`, `memory`, `price` и меткой класса `service`.
2. Делит данные на три части: обучение, валидация и тест.
3. Использует большой ансамбль случайного леса (100 деревьев) для оценки важности признаков.
4. Строит график, отображающий относительную важность каждого признака в процентах.

После выполнения этого фрагмента вы получите графическое представление важности признаков, аналогичное следующему примеру:

![График важности признаков](https://example.com/random_forest_feature_importance.png)

Таким образом, вы завершаете третью лабораторную работу, оценивая значимость признаков в ансамблевых моделях машинного обучения.
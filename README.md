# Predicting Heart Disease 💓

Предсказание сердечных заболеваний с использованием машинного обучения.

**ROC-AUC: 0.9553** (без ручного подбора гиперпараметров с PyTabKit)

## 📁 Структура проекта

```
Predicting_Heart_Disease/
├── README.md                          # Этот файл
├── .gitignore                         # Игнорируемые файлы
├── best-of-both-models.ipynb          # Основной ноутбук (EDA + PyTabKit)
├── zero-tuning-local.ipynb            # Упрощённая версия (только модель)
├── EDA.ipynb                          # Исследовательский анализ данных
├── train.csv                          # Обучающий набор (не коммитим)
├── test.csv                           # Тестовый набор (не коммитим)
├── sample_submission.csv              # Пример submission (не коммитим)
└── submission.csv                     # Финальные предсказания (не коммитим)
```

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
pip install pytabkit pandas numpy scikit-learn matplotlib seaborn torch
```

### 2. Подготовка данных

Поместите файлы `train.csv`, `test.csv`, `sample_submission.csv` в корневую папку проекта.

### 3. Запуск

**Рекомендуется:** `best-of-both-models.ipynb` - содержит EDA и сравнение моделей

**Быстрый запуск:** `zero-tuning-local.ipynb` - только обучение и предсказание

## 📊 Описание данных

### Признаки (13):

**Категориальные (8):**
- `Sex` - пол (0/1)
- `Chest pain type` - тип боли в груди (1-4)
- `FBS over 120` - уровень сахара натощак > 120 (0/1)
- `EKG results` - результаты ЭКГ (0-2)
- `Exercise angina` - стенокардия при нагрузке (0/1)
- `Slope of ST` - наклон ST (1-3)
- `Number of vessels fluro` - количество сосудов (0-3)
- `Thallium` - результаты теста с таллием (3, 6, 7)

**Числовые (5):**
- `Age` - возраст
- `BP` - артериальное давление
- `Cholesterol` - уровень холестерина
- `Max HR` - максимальная частота сердечных сокращений
- `ST depression` - депрессия ST сегмента

### Целевая переменная:
- `Heart Disease`: Presence (1) / Absence (0)

## 🎯 Модели

### PyTabKit - Tuned Defaults

Ноутбук использует библиотеку **PyTabKit** с автоматически подобранными гиперпараметрами ("Tuned Defaults"):

| Модель | ROC-AUC | Особенности |
|--------|---------|-------------|
| **CatBoost TD** | ~0.956 | Лучшая модель, отлично работает с категориями |
| **XGBoost TD** | ~0.955 | Стандарт качества для табличных данных |

### Преимущества PyTabKit:
- ✅ **Zero tuning** - гиперпараметры уже подобраны
- ✅ **Автоматическая preprocessing** - масштабирование и кодирование
- ✅ **SOTA качество** - результаты на уровне лучших решений Kaggle
- ✅ **Простой интерфейс** - как в Scikit-Learn (`.fit()`, `.predict()`)

## 📝 Результаты

```
CatBoost TD Validation ROC-AUC: 0.95607
XGBoost TD Validation ROC-AUC: 0.95567
```

## 🔧 Использование

```python
import pandas as pd
from pytabkit import CatBoost_TD_Classifier
from sklearn.model_selection import train_test_split

# Загрузка данных
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Подготовка
train['Heart Disease'] = train['Heart Disease'].map({'Absence': 0, 'Presence': 1})

# Label Encoding для категорий
categorical_cols = ['Sex', 'Chest pain type', 'FBS over 120',
                    'EKG results', 'Exercise angina', 'Slope of ST',
                    'Number of vessels fluro', 'Thallium']

for col in categorical_cols:
    train[col] = train[col].astype('category').cat.codes
    test[col] = test[col].astype('category').cat.codes

# Подготовка X, y
X = train.drop(columns=['id', 'Heart Disease'])
y = train['Heart Disease']
X_test = test.drop(columns=['id'])

# Разделение
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Обучение модели
model = CatBoost_TD_Classifier(
    device='cpu',  # или 'cuda' если есть GPU
    random_state=42,
    verbosity=0
)

model.fit(X_train, y_train, X_val, y_val, cat_col_names=categorical_cols)

# Предсказание
predictions = model.predict_proba(test_df.drop(columns=['id']))[:, 1]
binary_predictions = (predictions >= 0.5).astype(int)

# Сохранение
submission = pd.DataFrame({
    'id': test['id'],
    'Heart Disease': binary_predictions
})
submission.to_csv('submission.csv', index=False)
```

## 📚 Ноутбуки

### `best-of-both-models.ipynb`
Полный анализ с EDA:
- Загрузка и первичный анализ данных
- Корреляционный анализ
- Распределение признаков
- Обучение CatBoost TD и XGBoost TD
- Сравнение моделей
- Формирование submission

### `zero-tuning-local.ipynb`
Упрощённая версия для быстрого запуска:
- Минимальный EDA
- Обучение лучшей модели (CatBoost TD)
- Формирование submission

### `EDA.ipynb`
Исследовательский анализ данных с визуализациями и статистиками.

## 🏆 Метрики

| Метрика | Значение |
|---------|----------|
| ROC-AUC | 0.956 |
| Accuracy | ~0.89 |
| Размер train | 630,000 |
| Размер test | 270,000 |

## 📖 Источники

- [PyTabKit Documentation](https://github.com/pfistfl/pytabkit)
- [CatBoost Documentation](https://catboost.ai/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)


# Digital Inspector - Детекция объектов на строительных документах 🏗️

Система детекции подписей, печатей и QR-кодов на строительных документах с использованием YOLOv8 и метода Background Class.

## 📋 Содержание

- [Описание](#описание)
- [Установка](#установка)
- [Структура проекта](#структура-проекта)
- [Быстрый старт](#быстрый-старт)
- [Подробное использование](#подробное-использование)
- [Метод Background Class](#метод-background-class)
- [Настройка](#настройка)
- [Проверка результатов](#проверка-результатов)

## 🎯 Описание

Проект детектирует 3 типа объектов на строительных документах:
- **Класс 0**: Подписи (signature) - Зеленый цвет
- **Класс 1**: Печати (stamp) - Синий цвет
- **Класс 2**: QR-коды (qr_code) - Красный цвет
- **Класс 3**: Фоновый шум (background) - используется при обучении, но НЕ показывается

### Метод Background Class

Специальный класс 3 (background) обучает модель игнорировать текст, таблицы и линии, что значительно снижает количество ложных срабатываний (false positives).

## 🚀 Установка

### 1. Клонируйте репозиторий или создайте структуру проекта

```bash
cd DamirKot
```

### 2. Создайте виртуальное окружение (рекомендуется)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Установите зависимости

```bash
pip install -r requirements.txt
```

### 4. Установите Poppler (для Windows)

Для конвертации PDF в изображения требуется Poppler:

1. Скачайте Poppler для Windows: https://github.com/oschwartz10612/poppler-windows/releases/
2. Распакуйте архив (например, в `C:\poppler`)
3. Добавьте `C:\poppler\Library\bin` в PATH:
   - Откройте "Система" → "Дополнительные параметры системы"
   - "Переменные среды" → "Path" → "Изменить"
   - Добавьте путь к папке bin

Для проверки:
```bash
pdftoppm -v
```

## 📁 Структура проекта

```
DamirKot/
├── pdfs/                          # Исходные PDF документы
├── selected_annotations.json      # Аннотации нужных объектов (0, 1, 2)
├── masked_annotations.json        # Аннотации шума (класс 3)
│
├── config.yaml                    # Конфигурация проекта
├── requirements.txt               # Зависимости
│
├── utils.py                       # Вспомогательные функции
├── data_preparation.py            # Подготовка YOLO датасета
├── model_trainer.py               # Обучение модели
├── inference.py                   # Детекция на новых документах
├── main.py                        # Главный скрипт
│
├── yolo_dataset/                  # Создается автоматически
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── dataset.yaml
│
├── models/                        # Созданные модели
│   └── best.pt
│
└── inference_results/             # Результаты детекции
```

## ⚡ Быстрый старт

### Полный пайплайн (подготовка данных + обучение)

```bash
python main.py --mode full
```

Это выполнит:
1. Конвертацию PDF в изображения (DPI: 300)
2. Создание YOLO датасета с 4 классами
3. Обучение YOLOv8 модели (100 эпох)
4. Валидацию модели

### Запуск по этапам

#### 1. Только подготовка данных

```bash
python main.py --mode prepare
```

#### 2. Только обучение

```bash
python main.py --mode train
```

#### 3. Детекция на новом документе

```bash
python main.py --mode inference --model models/best.pt --document test_document.pdf
```

#### 4. Batch-детекция на папке

```bash
python main.py --mode inference --model models/best.pt --batch-dir test_docs/
```

## 📖 Подробное использование

### Настройка параметров (config.yaml)

```yaml
# Пути
paths:
  pdfs: "pdfs"
  yolo_dataset: "yolo_dataset"
  models_output: "models"
  inference_output: "inference_results"

# Параметры датасета
dataset:
  pdf_dpi: 300              # Разрешение конвертации PDF
  train_split: 0.8          # 80% train, 20% val
  random_seed: 42

# Классы
classes:
  0: "signature"
  1: "stamp"
  2: "qr_code"
  3: "background"           # Фоновый шум

# Обучение
training:
  model: "yolov8n.pt"       # n/s/m/l/x
  epochs: 100
  imgsz: 640
  batch: 16
  patience: 20

# Инференс
inference:
  conf_threshold: 0.25      # Порог уверенности
  target_classes: [0, 1, 2] # Показывать только эти классы
```

### Использование Python API

#### Подготовка данных

```python
from data_preparation import DataPreparation

data_prep = DataPreparation(config_path="config.yaml")
data_prep.prepare_dataset()
```

#### Обучение модели

```python
from model_trainer import ModelTrainer

trainer = ModelTrainer(config_path="config.yaml")
best_model = trainer.train()

# Валидация
trainer.validate(best_model)

# Экспорт в ONNX
trainer.export_model(best_model, format="onnx")
```

#### Детекция

```python
from inference import DocumentDetector

detector = DocumentDetector(model_path="models/best.pt")

# Одиночный документ
results = detector.detect_on_document("test.pdf")

# Batch обработка
all_results = detector.batch_detect("test_docs/", file_pattern="*.pdf")
```

## 🎨 Визуализация результатов

Результаты детекции сохраняются в `inference_results/` с цветными bounding boxes:

- 🟢 **Зеленый** - Подписи (signature)
- 🔵 **Синий** - Печати (stamp)
- 🔴 **Красный** - QR-коды (qr_code)

Класс 3 (background) **НЕ отображается** на результатах!

## 🔍 Проверка результатов

### После подготовки данных

```bash
# Проверить структуру датасета
ls yolo_dataset/images/train/ | wc -l  # Количество изображений
ls yolo_dataset/labels/train/ | wc -l  # Количество меток

# Проверить содержимое метки (должны быть классы 0, 1, 2, 3)
cat yolo_dataset/labels/train/document_page0.txt
```

### После обучения

Метрики сохраняются в `models/digital_inspector/`:
- `results.png` - графики обучения
- `confusion_matrix.png` - матрица ошибок
- `val_batch*.jpg` - примеры валидации

### Важные метрики

- **mAP@0.5** для классов 0, 1, 2 должен быть > 0.7
- Класс 3 (background) не важен для оценки качества

## ⚙️ Настройка для лучшего качества

### Если нужно больше точности

```yaml
training:
  model: "yolov8s.pt"  # Или yolov8m.pt
  epochs: 150
  imgsz: 1280          # Больше разрешение
  batch: 8             # Меньше batch для больших изображений
```

### Если модель переобучается

```yaml
training:
  patience: 30         # Больше терпения для early stopping
```

### Если слишком много/мало детекций

```yaml
inference:
  conf_threshold: 0.35  # Больше → меньше детекций
  conf_threshold: 0.15  # Меньше → больше детекций
```

## 🐛 Устранение проблем

### "Model not found"
Убедитесь, что обучение завершилось успешно и файл `models/best.pt` существует.

### "PDF conversion error"
Проверьте установку Poppler (см. раздел Установка).

### "CUDA out of memory"
Уменьшите batch size в `config.yaml`:
```yaml
training:
  batch: 8  # Или 4
```

### Низкая точность
- Увеличьте количество эпох
- Используйте более мощную модель (yolov8m.pt или yolov8l.pt)
- Проверьте качество аннотаций

## 📊 Ожидаемые результаты

После успешного обучения:
- **Датасет**: ~100-500 изображений (train + val)
- **Время обучения**: 1-3 часа (зависит от GPU)
- **mAP@0.5**: > 0.7 для классов signature, stamp, qr_code
- **Скорость инференса**: ~50-100 мс на изображение (GPU)

## 📝 Лицензия

Проект создан для хакатона.

## 🤝 Контакты

Если есть вопросы или проблемы - открывайте Issue!

---

**Удачи на хакатоне! 🚀**



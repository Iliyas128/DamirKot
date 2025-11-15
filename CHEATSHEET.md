# 📝 Шпаргалка по командам

## Основные команды

### Полный пайплайн
```bash
python main.py --mode full
```

### Пошаговое выполнение

#### 1. Только подготовка данных
```bash
python main.py --mode prepare
```

#### 2. Только обучение
```bash
python main.py --mode train
```

#### 3. Продолжить обучение с checkpoint
```bash
python main.py --mode train --resume
```

#### 4. Детекция на одном документе
```bash
python main.py --mode inference --model models/best.pt --document test.pdf
```

#### 5. Batch детекция на папке
```bash
python main.py --mode inference --model models/best.pt --batch-dir test_docs/
```

## Дополнительные инструменты

### Проверка установки
```bash
python check_setup.py
```

### Визуализация аннотаций
```bash
python visualize_annotations.py
```

## Windows скрипты

### Запуск полного пайплайна
```cmd
run_full_pipeline.bat
```

### Быстрый инференс
```cmd
run_inference.bat test_document.pdf
```

## Python API

### Подготовка данных
```python
from data_preparation import DataPreparation

data_prep = DataPreparation(config_path="config.yaml")
data_prep.prepare_dataset()
```

### Обучение
```python
from model_trainer import ModelTrainer

trainer = ModelTrainer(config_path="config.yaml")
best_model = trainer.train()
trainer.validate(best_model)
```

### Инференс
```python
from inference import DocumentDetector

detector = DocumentDetector(model_path="models/best.pt")
results = detector.detect_on_document("test.pdf")
```

## Настройка параметров (config.yaml)

### Изменить модель
```yaml
training:
  model: "yolov8s.pt"  # n/s/m/l/x (от быстрого к точному)
```

### Изменить количество эпох
```yaml
training:
  epochs: 150  # Больше = дольше обучение, потенциально лучше качество
```

### Изменить batch size (если не хватает памяти)
```yaml
training:
  batch: 8  # Уменьшите если "CUDA out of memory"
```

### Изменить порог уверенности
```yaml
inference:
  conf_threshold: 0.35  # Больше = меньше детекций, но точнее
```

### Изменить разрешение изображений
```yaml
dataset:
  pdf_dpi: 300  # Больше = лучше качество, но медленнее
```

## Структура файлов

### Входные данные
```
pdfs/                           # PDF документы
selected_annotations.json       # Нужные объекты (0, 1, 2)
masked_annotations.json         # Шум (класс 3)
```

### Выходные данные
```
yolo_dataset/                   # YOLO датасет
  ├── images/
  │   ├── train/
  │   └── val/
  ├── labels/
  │   ├── train/
  │   └── val/
  └── dataset.yaml

models/                         # Обученные модели
  ├── best.pt                   # Лучшая модель (копия)
  └── digital_inspector/        # Полные результаты
      ├── weights/
      │   ├── best.pt
      │   └── last.pt
      └── results.png

inference_results/              # Результаты детекции
  └── document_page0_detected.jpg
```

## Метрики качества

### После обучения
- **mAP@0.5** > 0.7 для классов 0, 1, 2 (хорошо)
- **mAP@0.5** > 0.8 (отлично)

### Файлы с метриками
```
models/digital_inspector/
  ├── results.png              # Графики обучения
  ├── confusion_matrix.png     # Матрица ошибок
  └── val_batch*.jpg          # Примеры валидации
```

## Классы детекции

| ID | Название   | Цвет    | Источник              | Показывать? |
|----|------------|---------|-----------------------|-------------|
| 0  | signature  | Зеленый | selected_annotations  | ✅ ДА       |
| 1  | stamp      | Синий   | selected_annotations  | ✅ ДА       |
| 2  | qr_code    | Красный | selected_annotations  | ✅ ДА       |
| 3  | background | Серый   | masked_annotations    | ❌ НЕТ      |

## Troubleshooting

### "Model not found"
```bash
# Проверьте что обучение завершилось
ls models/best.pt

# Если файла нет - запустите обучение
python main.py --mode train
```

### "Poppler not found"
```bash
# Windows: Проверьте PATH
pdftoppm -v

# Если ошибка - переустановите Poppler
# https://github.com/oschwartz10612/poppler-windows/releases/
```

### "CUDA out of memory"
```yaml
# В config.yaml уменьшите batch size:
training:
  batch: 8  # Было 16
```

### Низкая точность
```yaml
# Попробуйте:
training:
  model: "yolov8s.pt"  # Более мощная модель
  epochs: 150          # Больше эпох
  imgsz: 1280          # Больше разрешение
```

## Полезные пути

| Что                  | Где                                    |
|----------------------|----------------------------------------|
| Лог обучения         | `digital_inspector.log`                |
| Датасет              | `yolo_dataset/`                        |
| Лучшая модель        | `models/best.pt`                       |
| Результаты обучения  | `models/digital_inspector/`            |
| Результаты детекции  | `inference_results/`                   |
| Визуализация аннот.  | `annotation_visualizations/`           |

---

**Сохраните этот файл - пригодится! 💾**



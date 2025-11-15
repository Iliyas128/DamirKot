# 📂 Структура проекта Digital Inspector

## Основные файлы

### Конфигурация
- **`config.yaml`** - Главный конфигурационный файл
- **`requirements.txt`** - Зависимости Python

### Основные модули
- **`utils.py`** - Вспомогательные функции
- **`data_preparation.py`** - Подготовка YOLO датасета
- **`model_trainer.py`** - Обучение YOLOv8
- **`inference.py`** - Детекция на документах
- **`main.py`** - Главный скрипт запуска

### Инструменты
- **`check_setup.py`** - Проверка установки
- **`visualize_annotations.py`** - Визуализация аннотаций

### Документация
- **`README.md`** - Полная документация
- **`QUICK_START.md`** - Быстрый старт
- **`CHEATSHEET.md`** - Шпаргалка по командам
- **`PROJECT_STRUCTURE.md`** - Этот файл

### Windows скрипты
- **`run_full_pipeline.bat`** - Запуск полного пайплайна
- **`run_inference.bat`** - Быстрый инференс

### Git
- **`.gitignore`** - Исключения для Git

## Структура данных

```
DamirKot/
│
├── 📁 pdfs/                              # ВХОДНЫЕ ДАННЫЕ
│   ├── document1.pdf
│   ├── document2.pdf
│   └── ...
│
├── 📄 selected_annotations.json          # ВХОДНЫЕ ДАННЫЕ
│   └── Аннотации: signature, stamp, qr_code
│
├── 📄 masked_annotations.json            # ВХОДНЫЕ ДАННЫЕ
│   └── Аннотации: background (шум)
│
├── 📁 yolo_dataset/                      # СОЗДАЕТСЯ АВТОМАТИЧЕСКИ
│   ├── images/
│   │   ├── train/                        # 80% изображений
│   │   │   ├── doc1_page0.jpg
│   │   │   ├── doc1_page1.jpg
│   │   │   └── ...
│   │   └── val/                          # 20% изображений
│   │       └── ...
│   │
│   ├── labels/
│   │   ├── train/                        # YOLO аннотации для train
│   │   │   ├── doc1_page0.txt
│   │   │   └── ...
│   │   └── val/                          # YOLO аннотации для val
│   │       └── ...
│   │
│   └── dataset.yaml                      # Конфигурация датасета
│
├── 📁 models/                            # СОЗДАЕТСЯ ПОСЛЕ ОБУЧЕНИЯ
│   ├── best.pt                           # Лучшая модель (копия)
│   └── digital_inspector/                # Полные результаты
│       ├── weights/
│       │   ├── best.pt                   # Лучшая модель
│       │   └── last.pt                   # Последний checkpoint
│       ├── results.png                   # Графики обучения
│       ├── confusion_matrix.png          # Матрица ошибок
│       ├── F1_curve.png
│       ├── P_curve.png
│       ├── R_curve.png
│       ├── PR_curve.png
│       └── val_batch*.jpg                # Примеры валидации
│
├── 📁 inference_results/                 # СОЗДАЕТСЯ ПРИ ИНФЕРЕНСЕ
│   ├── document_page0_detected.jpg       # Результаты с bbox
│   ├── document_page1_detected.jpg
│   └── ...
│
├── 📁 annotation_visualizations/         # СОЗДАЕТСЯ ПРИ ВИЗУАЛИЗАЦИИ
│   ├── doc1_page0_annotated.jpg          # Визуализация аннотаций
│   └── ...
│
└── 📄 digital_inspector.log              # Лог работы системы
```

## Формат данных

### Selected Annotations (selected_annotations.json)

```json
{
  "document.pdf": {
    "page_0": {
      "annotations": [
        {
          "annotation_123": {
            "category": "signature",
            "bbox": {
              "x": 100,
              "y": 200,
              "width": 150,
              "height": 50
            },
            "area": 7500
          }
        }
      ],
      "page_size": {
        "width": 1684,
        "height": 1190
      }
    }
  }
}
```

### Masked Annotations (masked_annotations.json)

```json
{
  "document.pdf": {
    "page_0": {
      "annotations": [
        {
          "annotation_456": {
            "category": "label_39",
            "bbox": {
              "x": 300,
              "y": 400,
              "width": 200,
              "height": 100
            },
            "area": 20000
          }
        }
      ],
      "page_size": {
        "width": 1684,
        "height": 1190
      }
    }
  }
}
```

### YOLO Format (labels/*.txt)

```
# class_id x_center y_center width height (нормализованные 0-1)
0 0.458333 0.354167 0.125000 0.041667
1 0.625000 0.375000 0.166667 0.083333
3 0.300000 0.450000 0.200000 0.050000
3 0.500000 0.600000 0.300000 0.100000
```

## Маппинг классов

| Class ID | Название   | Источник               | Отображение  | Цвет    |
|----------|------------|------------------------|--------------|---------|
| 0        | signature  | selected_annotations   | ✅ ДА        | 🟢 Зеленый |
| 1        | stamp      | selected_annotations   | ✅ ДА        | 🔵 Синий |
| 2        | qr_code    | selected_annotations   | ✅ ДА        | 🔴 Красный |
| 3        | background | masked_annotations     | ❌ НЕТ       | ⚪ Серый |

## Поток данных

```
┌─────────────┐
│   PDFs      │
└──────┬──────┘
       │
       │ data_preparation.py
       ├──────────────────────────────────┐
       ▼                                  ▼
┌──────────────┐                  ┌──────────────┐
│  Images      │                  │ Annotations  │
│  (JPG 300dpi)│                  │ (YOLO format)│
└──────┬───────┘                  └──────┬───────┘
       │                                 │
       └────────────┬────────────────────┘
                    ▼
            ┌───────────────┐
            │ YOLO Dataset  │
            │ (train + val) │
            └───────┬───────┘
                    │
                    │ model_trainer.py
                    ▼
            ┌───────────────┐
            │ Trained Model │
            │   (best.pt)   │
            └───────┬───────┘
                    │
                    │ inference.py
                    ▼
            ┌───────────────┐
            │  Detections   │
            │  (Classes 0-2)│
            └───────────────┘
```

## Зависимости модулей

```
main.py
  ├── data_preparation.py
  │   └── utils.py
  ├── model_trainer.py
  │   └── utils.py
  └── inference.py
      └── utils.py

check_setup.py (standalone)

visualize_annotations.py
  └── utils.py
```

## Размеры файлов (примерно)

| Компонент          | Размер         |
|--------------------|----------------|
| PDFs (40 docs)     | ~100-500 MB    |
| Images (300 DPI)   | ~200-800 MB    |
| YOLO labels        | ~1-5 MB        |
| Model weights      | ~6 MB (yolov8n)|
| Results/logs       | ~10-50 MB      |

## Время выполнения (примерно)

| Этап                | Время (CPU)  | Время (GPU)  |
|---------------------|--------------|--------------|
| PDF → Images        | 5-10 мин     | 5-10 мин     |
| Create annotations  | 1-2 мин      | 1-2 мин      |
| Training (100 ep)   | 4-8 часов    | 1-3 часа     |
| Inference (1 page)  | ~1-2 сек     | ~0.05-0.1 сек|

---

**Этот файл поможет быстро понять структуру проекта! 📚**



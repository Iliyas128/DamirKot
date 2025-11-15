# 🚀 Быстрый старт

## 1. Установка зависимостей

```bash
# Активируйте виртуальное окружение (если используете)
venv\Scripts\activate

# Установите пакеты
pip install -r requirements.txt
```

## 2. Установка Poppler (Windows)

1. Скачайте: https://github.com/oschwartz10612/poppler-windows/releases/
2. Распакуйте в `C:\poppler`
3. Добавьте `C:\poppler\Library\bin` в PATH

## 3. Проверка установки

```bash
python check_setup.py
```

Если все ✅ - можно продолжать!

## 4. (Опционально) Визуализация аннотаций

Проверьте, что аннотации корректны:

```bash
python visualize_annotations.py
```

Результаты в папке `annotation_visualizations/`

## 5. Запуск полного пайплайна

```bash
python main.py --mode full
```

Это выполнит:
- ✅ Конвертацию PDF → изображения
- ✅ Создание YOLO датасета
- ✅ Обучение модели (~1-3 часа)
- ✅ Валидацию

## 6. Детекция на новом документе

```bash
python main.py --mode inference --model models/best.pt --document test.pdf
```

Результаты в `inference_results/`

---

## Пошаговый запуск

Если хотите запускать по этапам:

### Шаг 1: Подготовка данных

```bash
python main.py --mode prepare
```

### Шаг 2: Обучение

```bash
python main.py --mode train
```

### Шаг 3: Инференс

```bash
python main.py --mode inference --model models/best.pt --document test.pdf
```

---

## Проблемы?

### "Poppler not found"
Убедитесь, что добавили путь к Poppler в PATH и перезапустили терминал.

### "CUDA out of memory"
Уменьшите batch size в `config.yaml`:
```yaml
training:
  batch: 8  # Было 16
```

### Низкая точность
- Увеличьте epochs до 150-200
- Используйте более мощную модель: `yolov8s.pt` или `yolov8m.pt`

---

## Быстрая настройка

### Изменить модель (больше точности)

В `config.yaml`:
```yaml
training:
  model: "yolov8s.pt"  # Вместо yolov8n.pt
```

### Изменить порог детекции

В `config.yaml`:
```yaml
inference:
  conf_threshold: 0.35  # Больше = меньше детекций, но точнее
```

---

**Удачи! 🎯**



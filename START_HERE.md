# 🎯 НАЧНИТЕ ЗДЕСЬ!

Добро пожаловать в Digital Inspector - систему детекции объектов на строительных документах.

## ✅ Быстрая проверка

У вас уже есть:
- ✅ **43 PDF документа** в папке `pdfs/`
- ✅ **Аннотации** в `selected_annotations.json` и `masked_annotations.json`
- ✅ **Все необходимые скрипты**

## 🚀 Что делать дальше?

### Шаг 1: Установка зависимостей (5 минут)

1. **Откройте PowerShell/CMD** в этой папке

2. **Создайте виртуальное окружение** (рекомендуется):
```bash
python -m venv venv
venv\Scripts\activate
```

3. **Установите пакеты**:
```bash
pip install -r requirements.txt
```

4. **Установите Poppler** (для конвертации PDF):
   - Скачайте: https://github.com/oschwartz10612/poppler-windows/releases/
   - Распакуйте в `C:\poppler`
   - Добавьте `C:\poppler\Library\bin` в PATH
   - Перезапустите терминал

### Шаг 2: Проверка установки (1 минута)

```bash
python check_setup.py
```

Если все ✅ - отлично! Идем дальше.

### Шаг 3: (Опционально) Проверка аннотаций (2 минуты)

```bash
python visualize_annotations.py
```

Посмотрите результаты в папке `annotation_visualizations/`

### Шаг 4: Запуск полного пайплайна (1-3 часа)

**Вариант A: Через скрипт (Windows)**
```bash
run_full_pipeline.bat
```

**Вариант B: Через Python**
```bash
python main.py --mode full
```

Это выполнит:
1. ✅ Конвертацию PDF → изображения
2. ✅ Создание YOLO датасета
3. ✅ Обучение модели
4. ✅ Валидацию

### Шаг 5: Детекция на документе (10 секунд)

**После обучения** модель будет в `models/best.pt`

**Вариант A: Через скрипт (Windows)**
```bash
run_inference.bat pdfs\письмо-.pdf
```

**Вариант B: Через Python**
```bash
python main.py --mode inference --model models/best.pt --document pdfs\письмо-.pdf
```

Результаты в `inference_results/`

---

## 📚 Документация

- **README.md** - Полная документация
- **QUICK_START.md** - Быстрый старт
- **CHEATSHEET.md** - Шпаргалка по командам
- **PROJECT_STRUCTURE.md** - Структура проекта

---

## ⚡ Если торопитесь

### 1 команда для всего:
```bash
# Установите зависимости
pip install -r requirements.txt

# Проверьте установку
python check_setup.py

# Запустите всё
python main.py --mode full
```

---

## 🎨 Что детектируется?

- 🟢 **Подписи** (signature) - Класс 0
- 🔵 **Печати** (stamp) - Класс 1
- 🔴 **QR-коды** (qr_code) - Класс 2
- ⚪ **Фон** (background) - Класс 3 (не показывается)

---

## 💡 Полезные команды

### Только подготовить данные (без обучения)
```bash
python main.py --mode prepare
```

### Только обучить модель (данные уже готовы)
```bash
python main.py --mode train
```

### Batch детекция на папке
```bash
python main.py --mode inference --model models\best.pt --batch-dir test_docs\
```

---

## 🐛 Проблемы?

### "Poppler not found"
→ Установите Poppler и добавьте в PATH (см. Шаг 1)

### "CUDA out of memory"
→ В `config.yaml` измените:
```yaml
training:
  batch: 8  # Было 16
```

### Низкая точность
→ В `config.yaml` измените:
```yaml
training:
  model: "yolov8s.pt"  # Вместо yolov8n.pt
  epochs: 150          # Вместо 100
```

---

## 📊 Ожидаемые результаты

- **Датасет**: ~150-300 изображений
- **Время обучения**: 1-3 часа (GPU) или 4-8 часов (CPU)
- **Точность (mAP@0.5)**: > 0.7 для классов 0, 1, 2
- **Скорость детекции**: ~50-100 мс на страницу (GPU)

---

## 🎯 Следующие шаги

1. ✅ Установите зависимости
2. ✅ Запустите `check_setup.py`
3. ✅ (Опционально) Визуализируйте аннотации
4. ✅ Запустите полный пайплайн
5. ✅ Тестируйте на новых документах

---

**Удачи на хакатоне! 🚀**

Если застряли - откройте **README.md** для подробной инструкции.



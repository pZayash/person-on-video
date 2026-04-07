# person-on-video

Поиск людей на видео (YOLOv8 + OpenVINO, Intel GPU).

Скрипт обходит `.mp4` в выбранной папке, с заданным шагом по времени ищет на кадрах класс «человек» (YOLOv8m), пишет интервалы обнаружений в `report.txt` и сохраняет скриншоты с разметкой в отдельную папку `detections_report_<дата-время>/`.

Инференс выполняется через **OpenVINO** на **Intel GPU** (`device='intel:gpu'`) с **батчингом** кадров из нескольких параллельных потоков чтения видео.

## Требования

- Python 3.10+ (рекомендуется)
- Видеокарта Intel с поддержкой OpenVINO GPU и установленными драйверами
- [Ultralytics](https://github.com/ultralytics/ultralytics) подтянет зависимости, включая OpenVINO, при установке

> **Другая видеокарта (NVIDIA/CUDA и т.д.):** в коде зашито использование Intel GPU. Для другого железа нужно менять устройство и, при необходимости, убрать экспорт/загрузку OpenVINO и вызывать модель на `cuda` или `cpu` — это отдельная доработка.

## Установка

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Положите рядом со скриптом файлы `.mp4` или укажите конкретные имена в настройках (см. ниже).

## Запуск

Из каталога с видео (или измените логику `target_dir` в `process_videos` при необходимости):

```bash
python detect_people.py
```

При первом запуске:

1. Скачается вес `yolov8m.pt` (через Ultralytics).
2. В каталоге появится экспорт OpenVINO `yolov8m_openvino_model/` (FP16, размер батча и `imgsz` задаются в скрипте).

Папки с весами и OpenVINO не нужно коммитить — они перечислены в `.gitignore`.

## Настройки

Все параметры — в начале файла `detect_people.py`:

| Переменная | Назначение |
|------------|------------|
| `TARGET_FILE` | `None` — все подходящие `.mp4`; или одно имя файла, или список имён |
| `MODEL_BATCH_SIZE` | Размер батча для GPU; при смене удалите папку `yolov8m_openvino_model` для переэкспорта |
| `NUM_WORKERS` | Число потоков чтения видео (не больше `MODEL_BATCH_SIZE`) |
| `START_DATE` / `END_DATE` | Фильтр по дате **изменения** файла на диске; `None` — без фильтра |
| `CONFIDENCE_THRESHOLD` | Порог уверенности детекции |
| `IMAGE_SIZE` | 640 быстрее, 1024 лучше для мелких фигур |
| `FRAME_STEP_SEC` | Как часто брать кадр (в секундах видео) |
| `SCREENSHOT_INTERVAL_SEC` | Интервал сохранения скринов, пока человек в кадре |
| `MIN_BBOX_WIDTH` / `MIN_BBOX_HEIGHT` | Отсев слишком мелких рамок |

## Структура репозитория

```
detect_people.py   # основной скрипт
requirements.txt
README.md
```

## Лицензия

Укажите лицензию по своему выбору (например MIT) при публикации на GitHub.

## Автор

Павел ([pZayash](https://github.com/pZayash/))

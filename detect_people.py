import cv2
import os
# Отключаем назойливые логи FFmpeg (ошибки HEVC)
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
os.environ['FFREPORT'] = 'level=8' # Принудительно глушим логи FFmpeg на уровне системных переменных

from ultralytics import YOLO
from datetime import timedelta
from typing import List, Dict
from threading import Thread, Lock
from queue import Queue, Empty

# ====================== НАСТРОЙКИ ======================

# Обработка конкретных файлов. Если None — обрабатываются все .mp4 в папке.
# Один файл: "hiv00073.mp4"
# Несколько файлов: ["hiv00073.mp4", "hiv00074.mp4", "hiv00075.mp4"]
TARGET_FILE = None

# Размер батча для GPU. Модель экспортируется с этим фиксированным значением.
# При изменении нужно удалить папку yolov8m_openvino_model для переэкспорта.
MODEL_BATCH_SIZE = 3

# Количество параллельных потоков чтения видео.
# Каждый поток декодирует своё видео, кадры объединяются в батч для GPU.
# Не должно превышать MODEL_BATCH_SIZE.
NUM_WORKERS = 4

# Фильтр по дате изменения файла.
# Формат: "ГГГГ-ММ-ДД" или "ГГГГ-ММ-ДД ЧЧ:ММ:СС". None — фильтр отключен.
START_DATE = None  # Например: "2026-03-16"
END_DATE = None    # Например: "2026-03-17"

# Порог уверенности нейросети (0.1 — 1.0).
# Чем выше — тем меньше ложных срабатываний, но можно пропустить человека вдалеке.
# 0.25 — оптимальный баланс.
CONFIDENCE_THRESHOLD = 0.25

# Размер изображения для нейросети в пикселях.
# 640 — стандарт (быстрее), 1024 — видит мелких людей вдалеке (медленнее).
IMAGE_SIZE = 1024

# Как часто анализировать кадры (в секундах).
# 1 — каждую секунду, 3 — каждые 3 секунды (быстрее, но можно пропустить короткое появление).
FRAME_STEP_SEC = 1

# Интервал сохранения скриншотов при обнаружении человека (в секундах).
# Пока человек в кадре, скриншот делается каждые N секунд.
SCREENSHOT_INTERVAL_SEC = 3

# Минимальный размер рамки обнаружения в пикселях.
# Отсекает ложные срабатывания на мелкие объекты (кусты, тени).
MIN_BBOX_WIDTH = 30
MIN_BBOX_HEIGHT = 90

# ========================================================

def format_time(seconds: float) -> str:
    """Форматирует секунды в строку ЧЧ:ММ:СС"""
    return str(timedelta(seconds=int(seconds)))


class BatchInferenceEngine:
    """Собирает кадры от нескольких воркеров в батч и делает один вызов модели на GPU."""

    def __init__(self, model, batch_size: int, conf: float, imgsz: int):
        import numpy as np
        self.model = model
        self.batch_size = batch_size
        self.conf = conf
        self.imgsz = imgsz
        self.request_queue = Queue()
        self.running = True
        self.thread = Thread(target=self._loop, daemon=True)
        # Пустой кадр для добивания батча до нужного размера
        self._dummy_frame = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    def start(self):
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()

    def infer(self, frame):
        """Вызывается из воркера. Блокирует до получения результата."""
        result_queue = Queue(maxsize=1)
        self.request_queue.put((frame, result_queue))
        return result_queue.get()

    def _loop(self):
        while self.running:
            batch_frames = []
            batch_queues = []

            # Ждём первый кадр (блокирующе, с таймаутом для проверки self.running)
            try:
                frame, rq = self.request_queue.get(timeout=1.0)
                batch_frames.append(frame)
                batch_queues.append(rq)
            except Empty:
                continue

            # Пробуем добрать ещё кадры для батча (короткий таймаут)
            while len(batch_frames) < self.batch_size:
                try:
                    frame, rq = self.request_queue.get(timeout=0.02)
                    batch_frames.append(frame)
                    batch_queues.append(rq)
                except Empty:
                    break

            # Добиваем батч пустыми кадрами до batch_size (модель экспортирована с фиксированным batch)
            real_count = len(batch_frames)
            while len(batch_frames) < self.batch_size:
                batch_frames.append(self._dummy_frame)

            # Batch inference — один вызов GPU на весь батч
            results = self.model(
                batch_frames, classes=[0], verbose=False,
                device='intel:gpu', conf=self.conf, imgsz=self.imgsz
            )

            # Раздаём только реальные результаты (без padding)
            for rq, result in zip(batch_queues, results[:real_count]):
                rq.put(result)


def process_single_video(
    worker_id: int,
    video_file: str,
    target_dir: str,
    output_dir: str,
    engine: BatchInferenceEngine,
    config: dict,
    print_lock: Lock,
) -> Dict[str, object]:
    """Обрабатывает одно видео. Возвращает dict с данными для отчёта."""
    import time

    video_path = os.path.join(target_dir, video_file)
    tag = f"[Worker {worker_id}]"

    with print_lock:
        print(f"  {tag} Анализ файла: {video_file}...")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0:
        with print_lock:
            print(f"  {tag} Не удалось определить FPS для {video_file}, пропускаем.")
        cap.release()
        return {"video_file": video_file, "lines": [], "error": True}

    video_duration = total_frames / fps
    with print_lock:
        print(f"  {tag} {video_file}: длительность {format_time(video_duration)}")

    frame_step = int(fps * config["frame_step_sec"])
    frame_count = 0
    processed_frames = 0

    in_event = False
    event_start = 0.0
    last_seen = 0.0
    last_screenshot_time = 0.0

    report_lines = []
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if frame_count % frame_step == 0:
            processed_frames += 1

            if processed_frames % 500 == 0:
                with print_lock:
                    print(f"  {tag} {video_file}: обработано {processed_frames} кадров (время видео: {format_time(current_time)})")

            # Отправляем кадр в батч-движок (блокирует до получения результата)
            result = engine.infer(frame)

            has_person = False
            if len(result.boxes) > 0:
                for box in result.boxes:
                    w, h = float(box.xywh[0][2]), float(box.xywh[0][3])
                    if w >= config["min_bbox_width"] and h >= config["min_bbox_height"]:
                        has_person = True
                        break

            if has_person:
                if not in_event:
                    in_event = True
                    event_start = current_time
                    with print_lock:
                        print(f"  {tag} -> Человек обнаружен в {video_file} на {format_time(current_time)}")

                if current_time - last_screenshot_time >= config["screenshot_interval_sec"]:
                    safe_time_str = format_time(current_time).replace(':', '-')
                    base_name = os.path.splitext(video_file)[0]
                    screenshot_name = f"{base_name}_{safe_time_str}.jpg"
                    screenshot_path = os.path.join(output_dir, screenshot_name)
                    cv2.imwrite(screenshot_path, result.plot())
                    last_screenshot_time = current_time

                last_seen = current_time
            else:
                if in_event and (current_time - last_seen > 5):
                    report_lines.append(f"  - Обнаружены люди: {format_time(event_start)} - {format_time(last_seen)}")
                    in_event = False

        frame_count += 1

    if in_event:
        report_lines.append(f"  - Обнаружены люди: {format_time(event_start)} - {format_time(last_seen)}")

    cap.release()

    end_time = time.time()
    elapsed = end_time - start_time
    speed = video_duration / elapsed if elapsed > 0 else 0

    with print_lock:
        print(f"  {tag} {video_file}: завершено за {elapsed:.1f} сек. | {processed_frames} кадров | {speed:.1f}x скорость")

    return {"video_file": video_file, "lines": report_lines, "error": False}


def process_videos(target_dir: str = ".") -> None:
    import datetime

    # Парсинг дат для фильтра
    start_dt = None
    end_dt = None
    if START_DATE:
        try:
            start_dt = datetime.datetime.fromisoformat(START_DATE)
        except ValueError:
            print(f"Ошибка формата START_DATE: {START_DATE}. Используйте формат YYYY-MM-DD или YYYY-MM-DD HH:MM:SS")
            return

    if END_DATE:
        try:
            if len(END_DATE) <= 10:
                end_dt = datetime.datetime.fromisoformat(END_DATE + " 23:59:59")
            else:
                end_dt = datetime.datetime.fromisoformat(END_DATE)
        except ValueError:
            print(f"Ошибка формата END_DATE: {END_DATE}. Используйте формат YYYY-MM-DD или YYYY-MM-DD HH:MM:SS")
            return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(target_dir, f"detections_report_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "report.txt")

    # Загрузка модели YOLOv8m
    print("Загрузка модели YOLOv8m...")
    model = YOLO('yolov8m.pt')

    # Экспорт и загрузка OpenVINO модели для ускорения на Intel (batch = NUM_WORKERS)
    export_dir = "yolov8m_openvino_model"
    if not os.path.exists(export_dir):
        print(f"Оптимизация модели для видеокарты Intel (OpenVINO FP16, imgsz={IMAGE_SIZE}, batch={MODEL_BATCH_SIZE})...")
        model.export(format="openvino", half=True, imgsz=IMAGE_SIZE, batch=MODEL_BATCH_SIZE)

    print("Загрузка оптимизированной OpenVINO модели...")
    model = YOLO(export_dir, task='detect')

    # "Прогрев" модели на батче пустых кадров
    print("Инициализация видеокарты (GPU)...")
    import numpy as np
    dummy_batch = [np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)] * MODEL_BATCH_SIZE
    model(dummy_batch, classes=[0], verbose=False, device='intel:gpu', imgsz=IMAGE_SIZE)
    print("✅ Видеокарта успешно подключена!")

    # Поиск файлов
    if TARGET_FILE:
        # Поддержка строки (один файл) и списка (несколько файлов)
        targets = [TARGET_FILE] if isinstance(TARGET_FILE, str) else list(TARGET_FILE)
        video_files = [f for f in targets if os.path.exists(os.path.join(target_dir, f))]
    else:
        video_files = []
        for f in os.listdir(target_dir):
            if f.lower().endswith('.mp4'):
                file_path = os.path.join(target_dir, f)
                mtime = os.path.getmtime(file_path)
                file_dt = datetime.datetime.fromtimestamp(mtime)

                if start_dt and file_dt < start_dt:
                    continue
                if end_dt and file_dt > end_dt:
                    continue

                video_files.append(f)

        video_files.sort(key=lambda f: os.path.getmtime(os.path.join(target_dir, f)))

    if not video_files:
        print("В текущей папке не найдено файлов .mp4, подходящих под условия")
        return

    print(f"Найдено файлов для обработки: {len(video_files)}")
    print(f"Параллельных воркеров: {NUM_WORKERS}")

    # Конфиг для воркеров
    config = {
        "frame_step_sec": FRAME_STEP_SEC,
        "screenshot_interval_sec": SCREENSHOT_INTERVAL_SEC,
        "min_bbox_width": MIN_BBOX_WIDTH,
        "min_bbox_height": MIN_BBOX_HEIGHT,
    }

    # Запуск батч-движка инференса
    engine = BatchInferenceEngine(
        model=model,
        batch_size=MODEL_BATCH_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=IMAGE_SIZE,
    )
    engine.start()

    # Очередь видео для воркеров
    video_queue = Queue()
    for vf in video_files:
        video_queue.put(vf)

    # Результаты: {video_file -> dict}
    all_results: Dict[str, dict] = {}
    results_lock = Lock()
    print_lock = Lock()

    import time
    total_start = time.time()

    def worker(worker_id: int):
        while True:
            try:
                video_file = video_queue.get_nowait()
            except Empty:
                break
            result = process_single_video(
                worker_id=worker_id,
                video_file=video_file,
                target_dir=target_dir,
                output_dir=output_dir,
                engine=engine,
                config=config,
                print_lock=print_lock,
            )
            with results_lock:
                all_results[result["video_file"]] = result

    # Запускаем воркеры
    threads = []
    for i in range(NUM_WORKERS):
        t = Thread(target=worker, args=(i + 1,))
        threads.append(t)
        t.start()

    # Ждём завершения всех воркеров
    for t in threads:
        t.join()

    # Останавливаем движок инференса
    engine.stop()

    total_elapsed = time.time() - total_start

    # Записываем отчёт в порядке оригинальной сортировки файлов
    with open(report_path, 'w', encoding='utf-8') as report:
        for video_file in video_files:
            if video_file not in all_results:
                continue
            data = all_results[video_file]
            if data["error"]:
                continue
            report.write(f"Файл: {video_file}\n")
            for line in data["lines"]:
                report.write(line + "\n")
            report.write("\n")

    print(f"\nАнализ завершен за {total_elapsed:.1f} сек.!")
    print(f"Отчет и скриншоты сохранены в папку: {output_dir}")

if __name__ == "__main__":
    process_videos()

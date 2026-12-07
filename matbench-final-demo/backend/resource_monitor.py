
import os
import time
import psutil


def get_model_size(model_path):
    if not os.path.exists(model_path):
        return None

    total_size = 0

    if os.path.isfile(model_path):
        total_size = os.path.getsize(model_path)
    else:
        for root, dirs, files in os.walk(model_path):
            for file in files:
                path = os.path.join(root, file)
                total_size += os.path.getsize(path)

    return round(total_size / (1024 * 1024), 3)


def get_parameter_count(model):
    if not hasattr(model, "parameters"):
        return None

    return sum(
        p.numel() for p in model.parameters()
    )


def start_monitoring():
    process = psutil.Process(os.getpid())

    return {
        "start_time": time.perf_counter(),
        "start_ram_mb": process.memory_info().rss / (1024 ** 2)
    }


def stop_monitoring(start_data):
    process = psutil.Process(os.getpid())

    elapsed = time.perf_counter() - start_data["start_time"]

    current_ram = process.memory_info().rss / (1024 ** 2)

    return {
        "inference_time_seconds": round(elapsed, 5),
        "current_ram_mb": round(current_ram, 3),
        "ram_change_mb": round(
            current_ram - start_data["start_ram_mb"], 3
        )
    }

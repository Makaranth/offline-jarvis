import platform
import shutil


def handler(parameters):
    parts = [f"{platform.system()} {platform.release()}"]
    try:
        import psutil
        parts.append(f"CPU {psutil.cpu_percent(interval=0.3):.0f} percent")
        vm = psutil.virtual_memory()
        parts.append(f"memory {vm.percent:.0f} percent used")
        bat = psutil.sensors_battery()
        if bat:
            parts.append(f"battery {bat.percent:.0f} percent{', charging' if bat.power_plugged else ''}")
    except ImportError:
        parts.append("install psutil for CPU, memory and battery details")
    d = shutil.disk_usage(".")
    parts.append(f"disk {d.used * 100 // d.total} percent full")
    return ", ".join(parts) + "."


TOOL = {
    "name": "system_status",
    "description": "Report CPU load, memory use, battery level and disk usage of this computer.",
    "brief": "CPU, memory, battery, disk status.",
    "tier": "extra",
    "parameters": {"type": "object", "properties": {}},
    "handler": handler,
}

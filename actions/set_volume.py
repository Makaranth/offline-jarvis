"""System volume (Windows: pycaw, macOS: osascript, Linux: pactl/amixer). Reversible."""
import platform
import re
import subprocess

_SYS = platform.system()


def _win_vol():
    from ctypes import POINTER, cast
    try:
        import comtypes
        comtypes.CoInitialize()
    except Exception:
        pass
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    dev = AudioUtilities.GetSpeakers()
    if hasattr(dev, "EndpointVolume"):            # newer pycaw
        return dev.EndpointVolume
    from comtypes import CLSCTX_ALL
    iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(iface, POINTER(IAudioEndpointVolume))


def _get() -> int:
    if _SYS == "Windows":
        return round(_win_vol().GetMasterVolumeLevelScalar() * 100)
    if _SYS == "Darwin":
        out = subprocess.check_output(["osascript", "-e", "output volume of (get volume settings)"], text=True)
        return int(out.strip())
    try:
        out = subprocess.check_output(["pactl", "get-sink-volume", "@DEFAULT_SINK@"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        out = subprocess.check_output(["amixer", "get", "Master"], text=True)
    return int(re.search(r"(\d+)%", out).group(1))


def _set(level: int) -> None:
    level = max(0, min(100, int(level)))
    if _SYS == "Windows":
        _win_vol().SetMasterVolumeLevelScalar(level / 100.0, None)
    elif _SYS == "Darwin":
        subprocess.check_call(["osascript", "-e", f"set volume output volume {level}"])
    else:
        try:
            subprocess.check_call(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"])
        except (FileNotFoundError, subprocess.CalledProcessError):
            subprocess.check_call(["amixer", "set", "Master", f"{level}%"])


def handler(parameters, undo_stack):
    try:
        before = _get()
        if "level" in parameters:
            target = int(parameters["level"])
        elif "change" in parameters:
            target = before + int(parameters["change"])
        else:
            return f"Volume is {before} percent."
        target = max(0, min(100, target))
        _set(target)
    except Exception as e:
        return f"Error: volume control unavailable ({type(e).__name__}: {e}). On Windows: pip install pycaw."
    undo_stack.push("volume change", lambda: _set(before))
    return f"Volume set to {target} percent."


TOOL = {
    "name": "set_volume",
    "description": "Get or change the system speaker volume. Give 'level' (0-100) to set it, or 'change' "
                   "(e.g. 10 or -10) to adjust it; give neither to read the current volume.",
    "brief": "Get/set system volume.",
    "tier": "core",
    "parameters": {"type": "object",
                   "properties": {"level": {"type": "integer", "description": "Absolute volume 0-100"},
                                  "change": {"type": "integer", "description": "Relative change, e.g. -10"}}},
    "handler": handler,
}

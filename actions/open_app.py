"""Open a desktop application by name (no shell, strict name validation)."""
import os
import platform
import re
import shutil
import subprocess
import webbrowser

_WIN = {"notepad": ["notepad.exe"], "calculator": ["calc.exe"], "paint": ["mspaint.exe"],
        "file explorer": ["explorer.exe"], "explorer": ["explorer.exe"], "terminal": ["wt.exe", "cmd.exe"],
        "command prompt": ["cmd.exe"], "task manager": ["taskmgr.exe"], "word": ["winword.exe"],
        "excel": ["excel.exe"], "powerpoint": ["powerpnt.exe"], "vscode": ["code.cmd", "code.exe"],
        "chrome": ["chrome.exe"], "edge": ["msedge.exe"], "firefox": ["firefox.exe"]}
_LIN = {"calculator": ["gnome-calculator", "kcalc", "galculator", "mate-calc"],
        "terminal": ["gnome-terminal", "konsole", "xfce4-terminal", "xterm"],
        "file manager": ["nautilus", "dolphin", "thunar", "pcmanfm"], "files": ["nautilus", "dolphin", "thunar"],
        "text editor": ["gedit", "kate", "mousepad"], "vscode": ["code"], "chrome": ["google-chrome", "chromium"],
        "firefox": ["firefox"], "settings": ["gnome-control-center", "systemsettings"]}
_BROWSER = {"browser", "web browser", "internet"}


def handler(parameters):
    name = str(parameters.get("name", "")).strip().lower()
    if not re.fullmatch(r"[\w .+\-]{1,40}", name):
        return "Error: that doesn't look like a valid application name."
    system = platform.system()
    if name in _BROWSER:
        webbrowser.open_new_tab("about:blank")
        return "Opened the web browser."
    try:
        if system == "Windows":
            for cand in _WIN.get(name, [name]):
                exe = shutil.which(cand)
                if exe:
                    subprocess.Popen([exe], close_fds=True)
                    return f"Opened {name}."
            os.startfile(name)                       # App Paths lookup; name is regex-validated
            return f"Opened {name}."
        if system == "Darwin":
            r = subprocess.run(["open", "-a", name], capture_output=True, text=True, timeout=10)
            return f"Opened {name}." if r.returncode == 0 else f"I couldn't find an app called {name}."
        for cand in _LIN.get(name, [name, name.replace(" ", "-")]):
            exe = shutil.which(cand)
            if exe:
                subprocess.Popen([exe], start_new_session=True, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                return f"Opened {name}."
    except Exception as e:
        return f"I couldn't open {name}: {e}"
    return f"I couldn't find an application called {name}."


TOOL = {
    "name": "open_app",
    "description": "Open an application on the computer by its common name, e.g. notepad, calculator, "
                   "terminal, file explorer, chrome, browser.",
    "brief": "Open an application by name.",
    "tier": "core",
    "parameters": {"type": "object",
                   "properties": {"name": {"type": "string", "description": "Application name, e.g. 'calculator'"}},
                   "required": ["name"]},
    "handler": handler,
}

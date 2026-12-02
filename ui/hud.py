"""Desktop HUD (tkinter): state, waveform, activity log, confirmation banner, lip-sync avatar."""
from __future__ import annotations

import collections
import math
import queue
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

BG, PANEL, FG, DIM = "#070b14", "#0d1426", "#d6e4ff", "#6b7a99"
STATE_COLOR = {"listening": "#00e5ff", "thinking": "#ffb300", "speaking": "#d500f9", "sleeping": "#546e7a"}
# (mouth width, max height) per viseme
MOUTH = {"rest": (30, 2), "aa": (34, 26), "ee": (48, 12), "oo": (18, 24), "ss": (40, 8)}


class HUD:
    W, H = 840, 660

    def __init__(self, app, cfg):
        self.app, self.cfg = app, cfg
        self.q: queue.Queue = queue.Queue()
        self.state = "listening"
        self.levels = collections.deque([0.0] * 72, maxlen=72)
        self.mouth = (0.0, "rest")
        self._mw, self._mh = 30.0, 2.0
        self._ptt_release = None
        self._overlay_win: tk.Toplevel | None = None
        self._overlay_clear_id = None
        self.root = tk.Tk()
        self.root.title(f"{cfg.assistant_name} - offline voice assistant")
        self.root.configure(bg=BG)
        self.root.geometry(f"{self.W}x{self.H}")
        self.root.minsize(640, 520)
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.bind("<KeyPress-space>", self._space_down)
        self.root.bind("<KeyRelease-space>", self._space_up)
        self.root.bind("<Escape>", lambda e: self.app.stop_speaking())
        hotkey = getattr(cfg, "emergency_stop_hotkey", "<Control-Shift-Escape>")
        try:
            self.root.bind(hotkey, lambda e: self.app.emergency_stop())
        except Exception:
            pass
        self.root.after(200, self._register_hud_capture_exclusion)
        self.root.after(33, self._tick)

    # thread-safe entry point used by the app -----------------------------------
    def post(self, kind: str, payload=None) -> None:
        self.q.put((kind, payload))

    def run(self) -> None:
        self.root.mainloop()

    # ---- layout ---------------------------------------------------------------------
    def _build(self) -> None:
        r = self.root
        self.banner = tk.Frame(r, bg="#ff6d00")
        self.banner_title = tk.Label(self.banner, bg="#ff6d00", fg="black", font=("Segoe UI", 12, "bold"))
        self.banner_detail = tk.Label(self.banner, bg="#ff6d00", fg="black", font=("Segoe UI", 9))
        self.banner_title.pack(side="left", padx=12, pady=6)
        self.banner_detail.pack(side="left", padx=4)
        tk.Button(self.banner, text="No", width=7, command=lambda: self.app.confirm(False)).pack(side="right", padx=6, pady=6)
        tk.Button(self.banner, text="Yes", width=7, command=lambda: self.app.confirm(True)).pack(side="right", pady=6)

        self.canvas = tk.Canvas(r, height=230, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="x", padx=10, pady=(10, 0))
        status_row = tk.Frame(r, bg=BG)
        status_row.pack(fill="x", padx=16)
        self.status = tk.Label(status_row, text="LISTENING", bg=BG, fg=STATE_COLOR["listening"], font=("Consolas", 12, "bold"))
        self.status.pack(side="left")
        self.vision_badge = tk.Label(status_row, text="OFFLINE MODE", bg=BG, fg="#00e676", font=("Consolas", 10, "bold"))
        self.vision_badge.pack(side="right")

        self.log = ScrolledText(r, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                                font=("Consolas", 10), state="disabled")
        self.log.pack(fill="both", expand=True, padx=10, pady=8)
        for tag, col in (("user", "#00e5ff"), ("assistant", "#e040fb"), ("tool", "#ffb300"),
                         ("tool_result", "#8d99ae"), ("log", DIM), ("error", "#ff5252")):
            self.log.tag_configure(tag, foreground=col)

        bar = tk.Frame(r, bg=BG)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        self.entry = tk.Entry(bar, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", font=("Consolas", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", self._send)
        tk.Button(bar, text="Send", command=self._send).pack(side="left", padx=4)
        talk = tk.Button(bar, text="Hold to talk")
        talk.pack(side="left", padx=4)
        talk.bind("<ButtonPress-1>", lambda e: self.app.ptt(True))
        talk.bind("<ButtonRelease-1>", lambda e: self.app.ptt(False))
        tk.Button(bar, text="Stop", command=self.app.stop_speaking).pack(side="left", padx=4)
        self.mode_var = tk.StringVar(value=self.cfg.input_mode)
        cb = ttk.Combobox(bar, textvariable=self.mode_var, values=["vad", "ptt", "wake"], width=6, state="readonly")
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.app.set_mode(self.mode_var.get()))

    # ---- input handlers ---------------------------------------------------------------
    def _send(self, _e=None) -> None:
        text = self.entry.get().strip()
        if text:
            self.entry.delete(0, "end")
            self.app.submit_text(text)

    def _space_down(self, _e) -> None:
        if self.root.focus_get() is self.entry:
            return
        if self._ptt_release:
            self.root.after_cancel(self._ptt_release)
            self._ptt_release = None
        self.app.ptt(True)

    def _space_up(self, _e) -> None:
        if self.root.focus_get() is self.entry:
            return
        # debounce X11 auto-repeat (release/press pairs)
        self._ptt_release = self.root.after(60, lambda: self.app.ptt(False))

    def _close(self) -> None:
        try:
            self.root.title("shutting down...")
            self.root.update_idletasks()
            self.app.shutdown_sync()
        finally:
            self.root.destroy()

    # ---- message pump / drawing -----------------------------------------------------------
    def _append(self, tag: str, text: str) -> None:
        prefix = {"user": "You: ", "assistant": "AI:  ", "tool": "-> ", "tool_result": "   ",
                  "log": "· ", "error": "! "}.get(tag, "")
        self.log.configure(state="normal")
        self.log.insert("end", prefix + text + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _handle(self, kind: str, payload) -> None:
        if kind == "state":
            self.state = payload
            self.status.configure(text=str(payload).upper(), fg=STATE_COLOR.get(payload, FG))
        elif kind == "viseme":
            self.mouth = payload
        elif kind == "confirm":
            self.banner_title.configure(text=payload[0])
            self.banner_detail.configure(text=payload[1][:70])
            self.banner.pack(fill="x", before=self.canvas)
        elif kind == "confirm_done":
            self.banner.pack_forget()
        elif kind == "vision_status":
            txt = str(payload or "").strip()
            if txt:
                col = "#ff5252" if "unavailable" in txt.lower() or "stop" in txt.lower() else "#00e5ff"
                self.vision_badge.configure(text=txt.upper(), fg=col)
            else:
                self.vision_badge.configure(text="OFFLINE MODE", fg="#00e676")
        elif kind == "vision_overlay":
            if isinstance(payload, list):
                self._show_overlay(payload)
        elif kind in ("user", "assistant", "tool", "tool_result", "log", "error"):
            self._append(kind, str(payload))

    def _register_hud_capture_exclusion(self) -> None:
        try:
            if hasattr(self.app, "vision"):
                self.app.vision.screen.register_hud(hwnd=self.root.winfo_id())
        except Exception:
            pass

    def _clear_overlay(self) -> None:
        if self._overlay_win is not None:
            try:
                self._overlay_win.destroy()
            except Exception:
                pass
            self._overlay_win = None

    def _show_overlay(self, boxes: list[dict]) -> None:
        self._clear_overlay()
        if not boxes or not getattr(self.cfg, "hud_debug_overlay", False):
            return
        try:
            win = tk.Toplevel(self.root)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.attributes("-alpha", 0.35)
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            win.geometry(f"{sw}x{sh}+0+0")
            win.configure(bg="black")
            try:
                win.wm_attributes("-transparentcolor", "black")
            except Exception:
                pass
            c = tk.Canvas(win, bg="black", highlightthickness=0)
            c.pack(fill="both", expand=True)
            for item in boxes:
                bbox = item.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x, y, w, h = [int(v) for v in bbox]
                label = str(item.get("label", ""))[:32]
                c.create_rectangle(x, y, x + w, y + h, outline="#00e5ff", width=2)
                if label:
                    c.create_text(x + 4, max(10, y - 10), text=label, fill="#00e5ff", anchor="w", font=("Consolas", 9, "bold"))
            self._overlay_win = win
            try:
                from core.vision.screen import exclude_window_from_capture
                exclude_window_from_capture(win.winfo_id())
            except Exception:
                pass
            if self._overlay_clear_id:
                self.root.after_cancel(self._overlay_clear_id)
            self._overlay_clear_id = self.root.after(2500, self._clear_overlay)
        except Exception:
            pass

    def _tick(self) -> None:
        try:
            for _ in range(80):
                self._handle(*self.q.get_nowait())
        except queue.Empty:
            pass
        lin, lout = self.app.engine.get_levels()
        self.levels.append(min(1.0, (lout if self.state == "speaking" else lin) / 3500.0))
        self._draw()
        self.root.after(33, self._tick)

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")
        col = STATE_COLOR.get(self.state, "#00e5ff")
        w = max(c.winfo_width(), 600)
        cx, cy = 120, 115
        for i, rad in enumerate((84, 76, 68)):                 # holographic rings
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, outline=col, width=1 if i else 2,
                          dash=(2, 4) if i else ())
        for ex in (-24, 24):                                    # eyes
            c.create_oval(cx + ex - 7, cy - 28, cx + ex + 7, cy - 14, outline=col, fill=col if self.state != "sleeping" else BG)
        openness, shape = self.mouth
        tw, th = MOUTH.get(shape, MOUTH["rest"])
        self._mw += (tw - self._mw) * 0.5
        self._mh += (max(2, th * openness) - self._mh) * 0.5
        my = cy + 28
        c.create_oval(cx - self._mw / 2, my - self._mh / 2, cx + self._mw / 2, my + self._mh / 2,
                      outline=col, fill=col if self._mh > 4 else "", width=2)
        # waveform
        x0, x1, base = 250, w - 20, cy
        n = len(self.levels)
        step = (x1 - x0) / n
        for i, v in enumerate(self.levels):
            h = 4 + v * 90 * (0.6 + 0.4 * math.sin(i * 0.6))
            x = x0 + i * step
            c.create_line(x, base - h, x, base + h, fill=col, width=max(2, step * 0.6))

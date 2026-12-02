"""Offline OCR engine using Tesseract OCR + OpenCV preprocessing (dark mode, fuzzy match, cache)."""
from __future__ import annotations

import difflib
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .screen import CapturedImage

log = logging.getLogger("jarvis.vision.ocr")

_COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
]


def find_tesseract_cmd(configured_path: str = "") -> str | None:
    """Locate the local tesseract executable without downloading anything."""
    if configured_path and Path(configured_path).is_file():
        return configured_path
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    for p in _COMMON_TESSERACT_PATHS:
        if os.path.isfile(p):
            return p
    return None


@dataclass
class OCRWord:
    text: str
    bbox: tuple[int, int, int, int]    # physical screen (left, top, width, height)
    center: tuple[int, int]            # physical screen (cx, cy)
    confidence: float                  # 0..100
    line_num: int = 0
    block_num: int = 0
    par_num: int = 0


@dataclass
class OCRMatch:
    text: str
    query: str
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    confidence: float
    match_score: float                 # 0..1
    index: int = 0


@dataclass
class OCRResult:
    full_text: str
    words: list[OCRWord] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    image_hash: str = ""
    dark_mode: bool = False
    ocr_ms: float = 0.0
    error: str = ""


class OCREngine:
    """Lazy-loaded offline Tesseract OCR engine with OpenCV preprocessing."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._tesseract_cmd: str | None = None
        self._checked = False
        self._cache: dict[str, tuple[float, OCRResult]] = {}

    def is_available(self) -> bool:
        if not self._checked:
            cmd = getattr(self.cfg, "ocr_cmd_path", "") if self.cfg else ""
            self._tesseract_cmd = find_tesseract_cmd(cmd)
            self._checked = True
            if self._tesseract_cmd:
                try:
                    import pytesseract
                    pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
                except ImportError:
                    self._tesseract_cmd = None
        return self._tesseract_cmd is not None

    def tesseract_path(self) -> str | None:
        self.is_available()
        return self._tesseract_cmd

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Convert to grayscale, handle dark-mode inversion, upscale small text if needed."""
        import cv2

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        dark_mode = mean_luma < 115.0
        if dark_mode:
            gray = cv2.bitwise_not(gray)

        h, w = gray.shape[:2]
        scale = 1.0
        if max(h, w) < 900:
            scale = 1.5
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return gray, scale, dark_mode

    def parse_tsv_data(
        self,
        data: dict,
        img: CapturedImage,
        scale_up: float = 1.0,
        conf_threshold: float = 40.0,
    ) -> tuple[list[OCRWord], list[str], str]:
        """Parse pytesseract image_to_data Output.DICT into physical-coordinate OCRWords."""
        words: list[OCRWord] = []
        lines_map: dict[tuple[int, int, int], list[str]] = {}
        n = len(data.get("text", []))
        for i in range(n):
            raw = str(data["text"][i] or "").strip()
            if not raw:
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0
            if conf < conf_threshold:
                continue

            ix = int(round(int(data["left"][i]) / scale_up))
            iy = int(round(int(data["top"][i]) / scale_up))
            iw = max(1, int(round(int(data["width"][i]) / scale_up)))
            ih = max(1, int(round(int(data["height"][i]) / scale_up)))

            sx, sy, sw, sh = img.bbox_to_screen(ix, iy, iw, ih)
            cx, cy = sx + sw // 2, sy + sh // 2
            blk = int(data.get("block_num", [0] * n)[i])
            par = int(data.get("par_num", [0] * n)[i])
            ln = int(data.get("line_num", [0] * n)[i])

            words.append(OCRWord(
                text=raw,
                bbox=(sx, sy, sw, sh),
                center=(cx, cy),
                confidence=round(conf, 1),
                line_num=ln,
                block_num=blk,
                par_num=par,
            ))
            lines_map.setdefault((blk, par, ln), []).append(raw)

        lines = [" ".join(tokens) for tokens in lines_map.values() if tokens]
        full_text = "\n".join(lines)
        return words, lines, full_text

    def read(
        self,
        img: CapturedImage,
        region: tuple[int, int, int, int] | None = None,
        lang: str | None = None,
        use_cache: bool = True,
    ) -> OCRResult:
        """Run offline OCR on a CapturedImage (or cropped physical-screen region)."""
        if not self.is_available():
            return OCRResult(
                full_text="",
                image_hash=img.image_hash,
                error="Tesseract OCR is not installed or not found. Run scripts/setup_vision.py or install Tesseract-OCR.",
            )

        target_img = img.crop_screen_region(*region) if region is not None else img
        use_lang = lang or (getattr(self.cfg, "ocr_lang", "eng") if self.cfg else "eng")
        conf_thresh = float(getattr(self.cfg, "ocr_confidence_threshold", 40.0) if self.cfg else 40.0)
        ttl = float(getattr(self.cfg, "vision_cache_ttl_s", 1.5) if self.cfg else 1.5)

        cache_key = f"{target_img.image_hash}:{use_lang}:{conf_thresh}"
        if use_cache and ttl > 0:
            with self._lock:
                hit = self._cache.get(cache_key)
                if hit and (time.monotonic() - hit[0]) <= ttl:
                    return hit[1]

        t0 = time.perf_counter()
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
            proc, scale_up, dark_mode = self._preprocess(target_img.bgr)
            data = pytesseract.image_to_data(
                proc,
                lang=use_lang,
                config="--psm 6",
                output_type=pytesseract.Output.DICT,
            )
            words, lines, full_text = self.parse_tsv_data(data, target_img, scale_up, conf_thresh)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            res = OCRResult(
                full_text=full_text,
                words=words,
                lines=lines,
                image_hash=target_img.image_hash,
                dark_mode=dark_mode,
                ocr_ms=elapsed_ms,
            )
        except Exception as e:
            log.exception("OCR failed")
            return OCRResult(full_text="", image_hash=target_img.image_hash, error=f"OCR failed: {e}")

        with self._lock:
            if len(self._cache) > 16:
                self._cache.clear()
            self._cache[cache_key] = (time.monotonic(), res)
        return res

    def find_text(
        self,
        ocr_result: OCRResult,
        query: str,
        case_sensitive: bool = False,
        fuzzy: bool = True,
        fuzzy_threshold: float = 0.78,
    ) -> list[OCRMatch]:
        """Locate words or multi-word phrases in an OCRResult, handling duplicates & minor OCR errors."""
        q = query.strip()
        if not q or not ocr_result.words:
            return []

        q_cmp = q if case_sensitive else q.lower()
        q_tokens = q_cmp.split()
        words = ocr_result.words
        matches: list[OCRMatch] = []

        if len(q_tokens) == 1:
            for w in words:
                wt = w.text if case_sensitive else w.text.lower()
                wt_clean = wt.strip(".,:;!?\"'()[]{}")
                score = 0.0
                if wt == q_cmp or wt_clean == q_cmp:
                    score = 1.0
                elif q_cmp in wt_clean and len(q_cmp) >= 3:
                    score = 0.92
                elif fuzzy:
                    ratio = difflib.SequenceMatcher(None, q_cmp, wt_clean).ratio()
                    if ratio >= fuzzy_threshold:
                        score = ratio
                if score > 0:
                    matches.append(OCRMatch(
                        text=w.text,
                        query=query,
                        bbox=w.bbox,
                        center=w.center,
                        confidence=w.confidence,
                        match_score=round(score, 3),
                    ))
        else:
            n = len(q_tokens)
            for i in range(0, len(words) - n + 1):
                window = words[i:i + n]
                phrase = " ".join(w.text for w in window)
                p_cmp = phrase if case_sensitive else phrase.lower()
                score = 0.0
                if p_cmp == q_cmp:
                    score = 1.0
                elif q_cmp in p_cmp:
                    score = 0.93
                elif fuzzy:
                    ratio = difflib.SequenceMatcher(None, q_cmp, p_cmp).ratio()
                    if ratio >= fuzzy_threshold:
                        score = ratio
                if score > 0:
                    left = min(w.bbox[0] for w in window)
                    top = min(w.bbox[1] for w in window)
                    right = max(w.bbox[0] + w.bbox[2] for w in window)
                    bottom = max(w.bbox[1] + w.bbox[3] for w in window)
                    bw, bh = max(1, right - left), max(1, bottom - top)
                    avg_conf = sum(w.confidence for w in window) / len(window)
                    matches.append(OCRMatch(
                        text=phrase,
                        query=query,
                        bbox=(left, top, bw, bh),
                        center=(left + bw // 2, top + bh // 2),
                        confidence=round(avg_conf, 1),
                        match_score=round(score, 3),
                    ))

        matches.sort(key=lambda m: (m.match_score, m.confidence), reverse=True)
        for idx, m in enumerate(matches):
            m.index = idx
        return matches

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()

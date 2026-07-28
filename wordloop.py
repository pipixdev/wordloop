#!/usr/bin/env python3
"""从 PDF 单词表提取词条，并在终端中循环轮播。"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pdfplumber


APP_VERSION = 1
DEFAULT_BOOK_DIR = "wordbooks"
PROJECT_STATE_FILE = ".wordloop-state.json"
DEFAULT_BLOCK_SIZE = 30
DEFAULT_INTERVAL = 60.0
HEADER_RE = re.compile(r"^\s*序号\s+发音\s+单词\s+释义\s*$")


@dataclass(frozen=True)
class WordEntry:
    number: int
    reading: str
    word: str
    meaning: str


def _extract_page_layout(task: tuple[str, int]) -> list[dict]:
    """在独立进程中提取一页，隔离 pdfminer 的全局字体映射缓存。"""
    pdf_name, page_index = task
    with pdfplumber.open(pdf_name) as document:
        raw_lines = document.pages[page_index].extract_text_lines(return_chars=True)
        return [
            {
                "text": line["text"],
                "x0": float(line["x0"]),
                "top": float(line["top"]),
                "char_x0s": [float(char["x0"]) for char in line["chars"]],
            }
            for line in raw_lines
        ]


def default_book_dir() -> Path:
    return Path(__file__).resolve().parent / DEFAULT_BOOK_DIR


def project_state_path() -> Path:
    """返回项目内部的界面状态文件。"""
    return Path(__file__).resolve().parent / PROJECT_STATE_FILE


def load_project_state() -> dict:
    path = project_state_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        print(f"警告：无法读取项目状态 {path.name}，将使用默认设置。", file=sys.stderr)
        return {}


def save_project_state(data: dict) -> None:
    path = project_state_path()
    payload = {
        **data,
        "schema_version": APP_VERSION,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def metadata_path(pdf_path: Path) -> Path:
    # Unity 风格旁车文件，例如 book.pdf.meta.json。
    return pdf_path.with_name(pdf_path.name + ".meta.json")


def load_metadata(pdf_path: Path) -> dict:
    path = metadata_path(pdf_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        print(f"警告：无法读取元数据 {path.name}，将使用默认设置。", file=sys.stderr)
        return {}


def save_metadata(pdf_path: Path, data: dict) -> None:
    path = metadata_path(pdf_path)
    source = {}
    if pdf_path.exists():
        stat = pdf_path.stat()
        source = {"size_bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
    payload = {
        "schema_version": APP_VERSION,
        "pdf": pdf_path.name,
        "source": source,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **data,
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def parse_pdf(pdf_path: Path) -> list[WordEntry]:
    """按正确的行文本和列坐标解析 PDF，并拼合四列中的跨行内容。"""
    entries: dict[int, WordEntry] = {}

    # 该样本在不同页复用了字体资源名；pdfminer 顺序读取时会污染后页的字体缓存。
    # 每页使用短生命周期进程，确保日文字符始终采用本页自己的映射表。
    with pdfplumber.open(pdf_path) as document:
        page_count = len(document.pages)
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(4, page_count), maxtasksperchild=1) as pool:
        page_layouts = pool.map(
            _extract_page_layout,
            [(str(pdf_path), page_index) for page_index in range(page_count)],
        )
    for lines in page_layouts:
        header_index = next(
            (i for i, line in enumerate(lines) if HEADER_RE.match(line["text"].strip())),
            None,
        )
        if header_index is None:
            continue
        # 此 PDF 的低层字符映射偶有乱码，但行文本正确；坐标仍可安全使用。
        # 页眉固定为四个双字列名，取第 3/5/7 个字符的横坐标作为列起点。
        header_x0s = sorted(lines[header_index]["char_x0s"])
        if len(header_x0s) < 8:
            continue
        reading_col = header_x0s[2]
        word_col = header_x0s[4]
        meaning_col = header_x0s[6]
        body = lines[header_index + 1 :]

        # 数字所在行是词条的纵向锚点；同一词条的其他列可能高一行或低一行。
        anchors: list[tuple[int, float]] = []
        for line in body:
            match = re.match(r"^(\d+)\b", line["text"].strip())
            if match and float(line["x0"]) < reading_col:
                anchors.append((int(match.group(1)), float(line["top"])))
        if not anchors:
            continue

        grouped: dict[int, list[dict]] = {number: [] for number, _ in anchors}
        for line in body:
            stripped = line["text"].strip()
            if stripped.startswith("词单：") or stripped.isdigit():
                continue
            number, _ = min(anchors, key=lambda anchor: abs(float(line["top"]) - anchor[1]))
            grouped[number].append(line)

        for number, _ in anchors:
            reading_parts: list[str] = []
            word_parts: list[str] = []
            meaning_parts: list[str] = []
            for line in sorted(grouped[number], key=lambda item: item["top"]):
                text = line["text"].strip()
                x0 = float(line["x0"])
                numbered = re.match(r"^(\d+)\s*(.*)$", text)
                if numbered and int(numbered.group(1)) == number:
                    rest = numbered.group(2).strip()
                    if rest.startswith("["):
                        meaning_parts.append(rest)
                    elif rest:
                        parts = rest.split(maxsplit=2)
                        if len(parts) >= 1:
                            reading_parts.append(parts[0])
                        if len(parts) >= 2:
                            word_parts.append(parts[1])
                        if len(parts) >= 3:
                            meaning_parts.append(parts[2])
                elif x0 >= meaning_col - 1:
                    meaning_parts.append(text)
                elif x0 >= word_col - 1:
                    word_parts.append(text.replace(" ", ""))
                elif x0 >= reading_col - 1:
                    parts = text.split(maxsplit=2)
                    if parts:
                        reading_parts.append(parts[0])
                    if len(parts) >= 2:
                        word_parts.append(parts[1])
                    if len(parts) >= 3:
                        meaning_parts.append(parts[2])
            reading = "".join(part for part in reading_parts if part)
            word = "".join(part for part in word_parts if part)
            meaning = "".join(part for part in meaning_parts if part)
            if reading and word and meaning:
                entries[number] = WordEntry(number, reading, word, meaning)

    if not entries:
        raise ValueError("未解析到词条。该 PDF 可能是扫描件，或版式与‘序号 发音 单词 释义’不一致。")
    return [entries[number] for number in sorted(entries)]


def parse_range(value: str, minimum: int, maximum: int, block_size: int) -> tuple[int, int]:
    value = value.strip().replace("—", "-").replace("–", "-")
    if re.fullmatch(r"\d+", value):
        start = int(value)
        end = start + block_size - 1
    else:
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", value)
        if not match:
            raise ValueError("区间格式无效。正确格式：501-530。")
        start, end = map(int, match.groups())
    if start > end:
        raise ValueError("起始序号不能大于结束序号。")
    if start < minimum or start > maximum:
        raise ValueError(f"起始序号应在 {minimum}-{maximum} 内。")
    return start, min(end, maximum)


def entries_in_range(entries: Iterable[WordEntry], start: int, end: int) -> list[WordEntry]:
    selected = [entry for entry in entries if start <= entry.number <= end]
    if not selected:
        raise ValueError(f"区间 {start}-{end} 没有可用词条。")
    return selected


def list_books(book_dir: Path) -> list[Path]:
    book_dir.mkdir(parents=True, exist_ok=True)
    return sorted(book_dir.glob("*.pdf"), key=lambda path: path.name.casefold())


def choose_book(books: list[Path], preferred: str | None = None) -> Path:
    if preferred:
        matches = [book for book in books if preferred.casefold() in book.name.casefold()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"--book 匹配到 {len(matches)} 本书，请提供更精确的名称。")
    if len(books) == 1:
        print(f"已选择：{books[0].name}")
        return books[0]
    print("\n单词书列表：")
    for index, book in enumerate(books, 1):
        meta = load_metadata(book)
        last = meta.get("last_range", {})
        suffix = f"（上次 {last.get('start')}-{last.get('end')}）" if last else ""
        print(f"  {index}. {book.name} {suffix}")
    while True:
        value = input("选择序号（q 退出）：").strip().lower()
        if value == "q":
            raise KeyboardInterrupt
        if value.isdigit() and 1 <= int(value) <= len(books):
            return books[int(value) - 1]
        print("请输入列表中的序号。")


def last_opened_book(books: list[Path]) -> Path | None:
    """返回上次打开的书；旧状态缺少记录时按元数据更新时间迁移。"""
    state = load_project_state()
    saved_name = state.get("last_book")
    if isinstance(saved_name, str):
        match = next((book for book in books if book.name == saved_name), None)
        if match is not None:
            return match

    dated_books: list[tuple[str, Path]] = []
    for book in books:
        updated_at = load_metadata(book).get("updated_at")
        if isinstance(updated_at, str):
            dated_books.append((updated_at, book))
    return max(dated_books, default=(None, None), key=lambda item: item[0])[1]


def remember_opened_book(pdf_path: Path) -> None:
    state = load_project_state()
    state["last_book"] = pdf_path.name
    save_project_state(state)


def set_console_visible(visible: bool) -> bool:
    """在 Windows 上隐藏或重新显示当前进程的控制台窗口。"""
    if os.name != "nt":
        return False
    try:
        import ctypes

        console_window = ctypes.windll.kernel32.GetConsoleWindow()
        if not console_window:
            return False
        ctypes.windll.user32.ShowWindow(console_window, 5 if visible else 0)
        return True
    except (AttributeError, OSError):
        return False


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def terminal_width() -> int:
    # 留出最后一列，避免部分 Windows 终端在右下角自动换行。
    columns = shutil.get_terminal_size((88, 24)).columns
    return max(12, min(columns - 1, 110))


def display_width(text: str) -> int:
    """计算终端显示列宽；中日韩全角字符按两列计算。"""
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def wrap_display(text: str, width: int) -> list[str]:
    """按终端显示列宽换行，不在全角字符中间产生错位。"""
    width = max(1, width)
    lines: list[str] = []
    current: list[str] = []
    current_width = 0
    for char in text:
        char_width = display_width(char)
        if current and current_width + char_width > width:
            lines.append("".join(current).rstrip())
            current = []
            current_width = 0
        current.append(char)
        current_width += char_width
    if current or not lines:
        lines.append("".join(current).rstrip())
    return lines


def print_wrapped(text: str, width: int, indent: str = "") -> None:
    available = max(1, width - display_width(indent))
    for line in wrap_display(text, available):
        print(indent + line)


def render(
    entry: WordEntry,
    position: int,
    total: int,
    start: int,
    end: int,
    interval: float,
    paused: bool,
    compact_mode: bool = False,
) -> None:
    clear_screen()
    width = terminal_width()
    rule = "═" * width
    state = "已暂停" if paused else f"每 {interval:g} 秒自动切换"
    print(rule)
    compact_status = "    【小窗模式已开启】" if compact_mode else ""
    title = f"WordLoop  {start}-{end}    {position + 1}/{total}    {state}{compact_status}"
    print_wrapped(title, width, "  ")
    print(rule)
    print()
    print_wrapped(f"#{entry.number}  {entry.word}  {entry.reading}", width, "  ")
    print()
    print_wrapped(entry.meaning, width, "    ")
    print("\n" + "─" * width)
    controls = "L 小窗模式  空格 暂停  +/- 调速  r 选区间  b 选书  q 退出"
    print_wrapped(controls, width, "  ")


def read_key(timeout: float) -> str | None:
    """在 timeout 内读取单键；无输入则返回 None。"""
    deadline = time.monotonic() + max(0.0, timeout)
    if os.name == "nt":
        import msvcrt

        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    # 扩展键由前缀和第二字节组成；完整吞掉，避免 Page Down
                    # 的第二字节 Q 被误判为退出键 q。
                    extended_deadline = time.monotonic() + 0.1
                    while not msvcrt.kbhit() and time.monotonic() < extended_deadline:
                        time.sleep(0.005)
                    if msvcrt.kbhit():
                        msvcrt.getwch()
                    return None
                return key
            time.sleep(0.05)
        return None

    import select
    ready, _, _ = select.select([sys.stdin], [], [], max(0.0, timeout))
    return sys.stdin.read(1) if ready else None


def shifted_range(start: int, direction: int, minimum: int, maximum: int, block_size: int) -> tuple[int, int]:
    candidate = start + direction * block_size
    if candidate > maximum:
        candidate = minimum
    elif candidate < minimum:
        candidate = max(minimum, maximum - block_size + 1)
    return candidate, min(candidate + block_size - 1, maximum)


def show_compact_window(
    pdf_path: Path,
    all_entries: list[WordEntry],
    start: int,
    end: int,
    interval: float,
    initial_number: int,
    paused: bool,
) -> tuple[str, int, int, float, int, bool]:
    """显示无标题栏的双行小窗，关闭后把播放状态交还给终端。"""
    try:
        import tkinter as tk
    except ImportError as exc:
        raise RuntimeError("当前 Python 环境没有 Tk 图形界面支持。") from exc

    selected = entries_in_range(all_entries, start, end)
    index = next((i for i, item in enumerate(selected) if item.number == initial_number), 0)
    action = "terminal"
    next_switch = time.monotonic() + interval
    closing = False
    tick_after_id: str | None = None
    focus_after_id: str | None = None

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"无法创建小窗：{exc}") from exc

    # 先在隐藏状态完成布局；控制台隐藏后再显示，避免两个界面短暂重叠。
    root.withdraw()
    root.title("WordLoop 小窗模式")
    root.overrideredirect(True)
    root.configure(bg="white")
    root.attributes("-topmost", True)
    root.lift()

    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    default_width = min(760, max(480, int(screen_width * 0.46)))
    default_height = 64
    saved_geometry = load_project_state().get("compact_window", {})
    if not isinstance(saved_geometry, dict):
        saved_geometry = {}
    try:
        width = max(320, int(saved_geometry.get("width", default_width)))
        height = max(56, int(saved_geometry.get("height", default_height)))
        x = int(saved_geometry.get("x", max(0, (screen_width - width) // 2)))
        y = int(saved_geometry.get("y", max(0, screen_height - height - 112)))
    except (TypeError, ValueError):
        width, height = default_width, default_height
        x = max(0, (screen_width - width) // 2)
        y = max(0, screen_height - height - 112)
    # Tk 的绝对负坐标写作 "+-100"；"-100" 表示距屏幕右边缘 100 像素。
    # 保留前导加号，才能把窗口放到主屏左侧/上方的显示器。
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.minsize(320, 56)

    panel = tk.Frame(
        root,
        bg="white",
        highlightbackground="#D9DDE3",
        highlightthickness=1,
    )
    panel.pack(fill="both", expand=True)
    panel.grid_columnconfigure(0, weight=1)
    panel.grid_rowconfigure(0, weight=1)
    panel.grid_rowconfigure(1, weight=1)

    word_label = tk.Label(
        panel,
        bg="white",
        fg="#111318",
        font=("Yu Gothic UI", 11, "bold"),
        anchor="center",
    )
    word_label.grid(row=0, column=0, sticky="nsew", padx=18, pady=(4, 0))

    meaning_label = tk.Label(
        panel,
        bg="white",
        fg="#555B65",
        font=("Microsoft YaHei UI", 10),
        anchor="center",
        justify="center",
    )
    meaning_label.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 4))

    def persist() -> None:
        save_metadata(
            pdf_path,
            {
                "last_range": {"start": start, "end": end},
                "last_word": selected[index].number,
                "interval_seconds": interval,
                "entry_count": len(all_entries),
            },
        )

    def persist_geometry() -> None:
        root.update_idletasks()
        state = load_project_state()
        state["compact_window"] = {
            "x": root.winfo_x(),
            "y": root.winfo_y(),
            "width": root.winfo_width(),
            "height": root.winfo_height(),
        }
        save_project_state(state)

    def render_view() -> None:
        entry = selected[index]
        state = "  ·  已暂停" if paused else ""
        word_label.config(text=f"{entry.word}  {entry.reading}{state}")
        meaning_label.config(text=entry.meaning)

    def reset_timer() -> None:
        nonlocal next_switch
        next_switch = time.monotonic() + interval

    def move(step: int) -> None:
        nonlocal index
        index = (index + step) % len(selected)
        reset_timer()
        render_view()
        persist()

    def move_range(direction: int) -> None:
        nonlocal start, end, selected, index
        start, end = shifted_range(
            start,
            direction,
            all_entries[0].number,
            all_entries[-1].number,
            DEFAULT_BLOCK_SIZE,
        )
        selected = entries_in_range(all_entries, start, end)
        index = 0
        reset_timer()
        render_view()
        persist()

    def set_interval(delta: float) -> None:
        nonlocal interval
        interval = max(1.0, min(3600.0, interval + delta))
        reset_timer()
        persist()

    def toggle_pause() -> None:
        nonlocal paused
        paused = not paused
        reset_timer()
        render_view()
        persist()

    def finish(next_action: str = "terminal") -> None:
        nonlocal action, closing, tick_after_id, focus_after_id
        if closing:
            return
        closing = True
        action = next_action
        persist()
        persist_geometry()
        for after_id in (tick_after_id, focus_after_id):
            if after_id is not None:
                try:
                    root.after_cancel(after_id)
                except tk.TclError:
                    pass
        tick_after_id = None
        focus_after_id = None
        root.destroy()

    def handle_key(event: object) -> str:
        nonlocal paused
        keysym = str(getattr(event, "keysym", "")).lower()
        char = str(getattr(event, "char", "")).lower()
        if char == "l":
            finish("terminal")
        elif char == "q":
            finish("quit")
        elif char == "b":
            finish("book")
        elif char == "r":
            finish("range")
        elif keysym == "space":
            toggle_pause()
        elif keysym == "right" or char == "d":
            move(1)
        elif keysym == "left" or char == "a":
            move(-1)
        elif keysym == "down" or char == "s":
            move_range(1)
        elif keysym == "up" or char == "w":
            move_range(-1)
        elif char in {"+", "="}:
            set_interval(-10.0)
        elif char == "-":
            set_interval(10.0)
        return "break"

    resize_margin = 7
    drag_origin: dict[str, int | str] = {
        "mouse_x": 0,
        "mouse_y": 0,
        "window_x": 0,
        "window_y": 0,
        "window_width": width,
        "window_height": height,
        "edges": "",
    }

    def pointer_edges(event: object) -> str:
        local_x = int(getattr(event, "x_root", 0)) - root.winfo_rootx()
        local_y = int(getattr(event, "y_root", 0)) - root.winfo_rooty()
        edges = ""
        if local_y <= resize_margin:
            edges += "n"
        elif local_y >= root.winfo_height() - resize_margin:
            edges += "s"
        if local_x <= resize_margin:
            edges += "w"
        elif local_x >= root.winfo_width() - resize_margin:
            edges += "e"
        return edges

    def update_pointer(event: object) -> None:
        cursors = {
            "n": "size_ns",
            "s": "size_ns",
            "e": "size_we",
            "w": "size_we",
            "nw": "size_nw_se",
            "se": "size_nw_se",
            "ne": "size_ne_sw",
            "sw": "size_ne_sw",
        }
        root.configure(cursor=cursors.get(pointer_edges(event), "arrow"))

    def begin_drag(event: object) -> None:
        drag_origin["mouse_x"] = int(getattr(event, "x_root", 0))
        drag_origin["mouse_y"] = int(getattr(event, "y_root", 0))
        drag_origin["window_x"] = root.winfo_x()
        drag_origin["window_y"] = root.winfo_y()
        drag_origin["window_width"] = root.winfo_width()
        drag_origin["window_height"] = root.winfo_height()
        drag_origin["edges"] = pointer_edges(event)

    def drag_window(event: object) -> None:
        dx = int(getattr(event, "x_root", 0)) - int(drag_origin["mouse_x"])
        dy = int(getattr(event, "y_root", 0)) - int(drag_origin["mouse_y"])
        edges = str(drag_origin["edges"])
        if not edges:
            x = int(drag_origin["window_x"]) + dx
            y = int(drag_origin["window_y"]) + dy
            root.geometry(f"+{x}+{y}")
            return

        x = int(drag_origin["window_x"])
        y = int(drag_origin["window_y"])
        new_width = int(drag_origin["window_width"])
        new_height = int(drag_origin["window_height"])
        min_width, min_height = 320, 56
        if "e" in edges:
            new_width = max(min_width, new_width + dx)
        if "s" in edges:
            new_height = max(min_height, new_height + dy)
        if "w" in edges:
            candidate_width = max(min_width, new_width - dx)
            x += new_width - candidate_width
            new_width = candidate_width
        if "n" in edges:
            candidate_height = max(min_height, new_height - dy)
            y += new_height - candidate_height
            new_height = candidate_height
        root.geometry(f"{new_width}x{new_height}+{x}+{y}")

    context_menu = tk.Menu(root, tearoff=False)
    context_menu.add_command(label="返回终端模式 (L)", command=lambda: finish("terminal"))
    context_menu.add_separator()
    context_menu.add_command(label="暂停 (空格)", command=toggle_pause)
    context_menu.add_command(label="上一个词 (← / A)", command=lambda: move(-1))
    context_menu.add_command(label="下一个词 (→ / D)", command=lambda: move(1))
    context_menu.add_command(label="前 30 个词 (↑ / W)", command=lambda: move_range(-1))
    context_menu.add_command(label="后 30 个词 (↓ / S)", command=lambda: move_range(1))
    context_menu.add_separator()
    context_menu.add_command(label="加快 10 秒 (+)", command=lambda: set_interval(-10.0))
    context_menu.add_command(label="减慢 10 秒 (-)", command=lambda: set_interval(10.0))
    context_menu.add_separator()
    context_menu.add_command(label="重新选择区间 (R)", command=lambda: finish("range"))
    context_menu.add_command(label="返回书籍选择 (B)", command=lambda: finish("book"))
    context_menu.add_command(label="保存并退出 (Q)", command=lambda: finish("quit"))

    def show_context_menu(event: object) -> str:
        context_menu.entryconfigure(2, label="继续 (空格)" if paused else "暂停 (空格)")
        try:
            context_menu.tk_popup(
                int(getattr(event, "x_root", 0)),
                int(getattr(event, "y_root", 0)),
            )
        finally:
            try:
                context_menu.grab_release()
            except tk.TclError:
                pass
        return "break"

    def tick() -> None:
        nonlocal index, next_switch, tick_after_id
        tick_after_id = None
        if closing:
            return
        if not paused and time.monotonic() >= next_switch:
            index = (index + 1) % len(selected)
            next_switch = time.monotonic() + interval
            render_view()
            persist()
        if not closing:
            tick_after_id = root.after(100, tick)

    def focus_window() -> None:
        nonlocal focus_after_id
        focus_after_id = None
        if not closing:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()

    for widget in (root, panel, word_label, meaning_label):
        widget.bind("<Motion>", update_pointer)
        widget.bind("<ButtonPress-1>", begin_drag)
        widget.bind("<B1-Motion>", drag_window)
        widget.bind("<ButtonRelease-1>", lambda _event: persist_geometry())
        widget.bind("<Button-3>", show_context_menu)
    root.bind("<Key>", handle_key)
    root.bind("<Alt-F4>", lambda _event: finish("terminal"))
    root.protocol("WM_DELETE_WINDOW", lambda: finish("terminal"))

    render_view()
    persist()
    tick_after_id = root.after(100, tick)
    focus_after_id = root.after_idle(focus_window)
    console_hidden = set_console_visible(False)
    try:
        root.deiconify()
        root.mainloop()
    finally:
        # 返回终端、选书、改区间或异常退出小窗时，恢复控制台。
        # 直接保存并退出时不再让控制台闪现。
        if console_hidden and action != "quit":
            set_console_visible(True)
    return action, start, end, interval, selected[index].number, paused


def play(
    pdf_path: Path,
    all_entries: list[WordEntry],
    start: int,
    end: int,
    interval: float,
    initial_number: int | None,
    start_compact: bool = False,
) -> tuple[str, int, int, float, int]:
    selected = entries_in_range(all_entries, start, end)
    index = 0
    if initial_number is not None:
        index = next((i for i, item in enumerate(selected) if item.number == initial_number), 0)
    paused = False
    action = "range"
    next_switch = time.monotonic() + interval
    last_width: int | None = None
    dirty = True

    def persist() -> None:
        save_metadata(
            pdf_path,
            {
                "last_range": {"start": start, "end": end},
                "last_word": selected[index].number,
                "interval_seconds": interval,
                "entry_count": len(all_entries),
            },
        )

    try:
        # 播放开始即记录一次，之后每次状态变化立即更新。
        persist()
        if start_compact:
            try:
                (
                    compact_action,
                    start,
                    end,
                    interval,
                    current_number,
                    paused,
                ) = show_compact_window(
                    pdf_path,
                    all_entries,
                    start,
                    end,
                    interval,
                    selected[index].number,
                    paused,
                )
            except RuntimeError as exc:
                print(f"无法进入小窗模式：{exc}", file=sys.stderr)
            else:
                selected = entries_in_range(all_entries, start, end)
                index = next(
                    (i for i, item in enumerate(selected) if item.number == current_number),
                    0,
                )
                if compact_action != "terminal":
                    return compact_action, start, end, interval, selected[index].number
                next_switch = time.monotonic() + interval
                dirty = True
        while True:
            current_width = terminal_width()
            if dirty or current_width != last_width:
                render(selected[index], index, len(selected), start, end, interval, paused)
                last_width = current_width
                dirty = False
            wait = 0.25 if paused else min(0.25, max(0.0, next_switch - time.monotonic()))
            key = read_key(wait)
            if key is None:
                if not paused and time.monotonic() >= next_switch:
                    index = (index + 1) % len(selected)
                    next_switch = time.monotonic() + interval
                    dirty = True
                    persist()
                continue
            key = key.lower()
            if key == "q":
                action = "quit"
                break
            if key == "b":
                action = "book"
                break
            if key == "r":
                action = "range"
                break
            if key == "l":
                render(
                    selected[index],
                    index,
                    len(selected),
                    start,
                    end,
                    interval,
                    paused,
                    compact_mode=True,
                )
                try:
                    (
                        compact_action,
                        start,
                        end,
                        interval,
                        current_number,
                        paused,
                    ) = show_compact_window(
                        pdf_path,
                        all_entries,
                        start,
                        end,
                        interval,
                        selected[index].number,
                        paused,
                    )
                except RuntimeError as exc:
                    print(f"无法进入小窗模式：{exc}", file=sys.stderr)
                    time.sleep(1.5)
                    dirty = True
                    continue
                selected = entries_in_range(all_entries, start, end)
                index = next(
                    (i for i, item in enumerate(selected) if item.number == current_number),
                    0,
                )
                if compact_action != "terminal":
                    action = compact_action
                    break
                next_switch = time.monotonic() + interval
                last_width = None
                dirty = True
                continue
            if key == " ":
                paused = not paused
            elif key == "d":
                index = (index + 1) % len(selected)
            elif key == "a":
                index = (index - 1) % len(selected)
            elif key in ("+", "="):
                interval = max(1.0, interval - 10.0)
            elif key == "-":
                interval = min(3600.0, interval + 10.0)
            elif key in ("s", "w"):
                start, end = shifted_range(
                    start,
                    1 if key == "s" else -1,
                    all_entries[0].number,
                    all_entries[-1].number,
                    DEFAULT_BLOCK_SIZE,
                )
                selected = entries_in_range(all_entries, start, end)
                index = 0
            next_switch = time.monotonic() + interval
            dirty = True
            persist()
    finally:
        persist()
    return action, start, end, interval, selected[index].number


def prompt_range(entries: list[WordEntry], meta: dict, supplied: str | None = None) -> tuple[int, int]:
    minimum, maximum = entries[0].number, entries[-1].number
    last = meta.get("last_range", {})
    default_start = int(last.get("start", minimum))
    default_end = int(last.get("end", min(default_start + DEFAULT_BLOCK_SIZE - 1, maximum)))
    if supplied:
        return parse_range(supplied, minimum, maximum, DEFAULT_BLOCK_SIZE)
    while True:
        value = input(f"词条区间 [{default_start}-{default_end}]：").strip()
        if not value:
            return parse_range(f"{default_start}-{default_end}", minimum, maximum, DEFAULT_BLOCK_SIZE)
        try:
            return parse_range(value, minimum, maximum, DEFAULT_BLOCK_SIZE)
        except ValueError as exc:
            print(exc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="循环显示 PDF 单词表中的指定词条")
    parser.add_argument("--dir", type=Path, default=default_book_dir(), help="PDF 目录")
    parser.add_argument("--book", help="按文件名选择一本书")
    parser.add_argument("--range", dest="word_range", help="指定词条区间（格式：501-530）")
    parser.add_argument("--interval", type=float, help="切换秒数（默认沿用元数据或 60）")
    parser.add_argument("--list", action="store_true", help="列出扫描到的 PDF 后退出")
    parser.add_argument("--dump-range", help="解析并打印区间后退出，用于检查 PDF")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    book_dir = args.dir.resolve()
    prompt_for_book = False
    while True:
        books = list_books(book_dir)
        if args.list:
            for book in books:
                print(book.name)
            return 0
        if not books:
            print(f"未找到 PDF。PDF 目录：{book_dir}", file=sys.stderr)
            return 2
        try:
            preferred_book = args.book
            if preferred_book is None and not prompt_for_book:
                previous_book = last_opened_book(books)
                if previous_book is not None:
                    preferred_book = previous_book.name
            pdf_path = choose_book(books, preferred_book)
            prompt_for_book = False
            remember_opened_book(pdf_path)
            print("正在解析 PDF……")
            entries = parse_pdf(pdf_path)
            meta = load_metadata(pdf_path)
            if not meta:
                initial_end = min(entries[0].number + DEFAULT_BLOCK_SIZE - 1, entries[-1].number)
                save_metadata(
                    pdf_path,
                    {
                        "last_range": {"start": entries[0].number, "end": initial_end},
                        "last_word": entries[0].number,
                        "interval_seconds": DEFAULT_INTERVAL,
                        "entry_count": len(entries),
                    },
                )
                meta = load_metadata(pdf_path)
            print(f"已解析 {len(entries)} 条（{entries[0].number}-{entries[-1].number}）。")
            if args.dump_range:
                start, end = parse_range(args.dump_range, entries[0].number, entries[-1].number, DEFAULT_BLOCK_SIZE)
                for entry in entries_in_range(entries, start, end):
                    print(json.dumps(asdict(entry), ensure_ascii=False))
                return 0
            if args.word_range is not None:
                start, end = prompt_range(entries, meta, args.word_range)
            else:
                last_range = meta.get("last_range", {})
                start = int(last_range.get("start", entries[0].number))
                end = int(
                    last_range.get(
                        "end",
                        min(start + DEFAULT_BLOCK_SIZE - 1, entries[-1].number),
                    )
                )
                start, end = parse_range(
                    f"{start}-{end}",
                    entries[0].number,
                    entries[-1].number,
                    DEFAULT_BLOCK_SIZE,
                )
            interval = args.interval if args.interval is not None else float(meta.get("interval_seconds", DEFAULT_INTERVAL))
            if interval <= 0:
                raise ValueError("切换秒数必须大于 0。")
            initial = meta.get("last_word") if meta.get("last_range") == {"start": start, "end": end} else None
            first_play = True
            while True:
                action, start, end, interval, initial = play(
                    pdf_path,
                    entries,
                    start,
                    end,
                    interval,
                    initial,
                    start_compact=first_play,
                )
                first_play = False
                if action == "quit":
                    return 0
                if action == "book":
                    args.book = None
                    args.word_range = None
                    prompt_for_book = True
                    break
                meta = load_metadata(pdf_path)
                start, end = prompt_range(entries, meta)
                initial = None
        except KeyboardInterrupt:
            print("\n已退出。")
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())

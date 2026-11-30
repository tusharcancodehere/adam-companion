# Jarvis real-time system, web, timer, and configurable OS-action tools.

import asyncio
import ctypes
import html
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from google.genai import types

from ai_assistant.config import Settings


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    # Win32 BYTE fields are unsigned (255 = unknown); c_byte would misread them as -1.
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def _read_windows_memory_and_battery() -> dict[str, Any]:
    info: dict[str, Any] = {"cpu_cores": os.cpu_count() or 1}
    if os.name != "nt":
        return info
    mem = _MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        gb = 1024.0**3
        info["ram_used_pct"] = int(mem.dwMemoryLoad)
        info["ram_total_gb"] = round(mem.ullTotalPhys / gb, 1)
        info["ram_free_gb"] = round(mem.ullAvailPhys / gb, 1)
    pwr = _SYSTEM_POWER_STATUS()
    if (
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(pwr))
        and pwr.BatteryLifePercent <= 100
    ):
        info["battery_pct"] = int(pwr.BatteryLifePercent)
        info["ac_plugged"] = pwr.ACLineStatus == 1
    return info


def _read_gpu_status() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
    except Exception:
        return None
    if not out:
        return None
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 4:
        return None
    return {
        "gpu_name": parts[0],
        "vram_used_mb": parts[1],
        "vram_total_mb": parts[2],
        "gpu_util_pct": parts[3],
    }


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DDG_SNIPPET_RE = re.compile(
    r'class="result__snippet"[^>]*>(.*?)</a>|class="result__a"[^>]*>(.*?)</a>',
    re.DOTALL,
)


def _clean_html(raw: str) -> str:
    return " ".join(html.unescape(_HTML_TAG_RE.sub(" ", raw)).split())


def _fetch_google_news(query: str, headers: dict[str, str]) -> list[str]:
    q_low = query.lower()
    if q_low in ("news", "news today", "latest news", "top news", "headlines"):
        rss_url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
    else:
        rss_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
    req = urllib.request.Request(rss_url, headers=headers)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        root = ET.fromstring(resp.read())
    titles = [item.findtext("title", "").strip() for item in root.findall(".//item")[:4]]
    return [t for t in titles if t]


def _fetch_ddg_summary(query: str) -> dict[str, Any]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    snippets: list[str] = []
    source = ""

    # Use Google News RSS directly for news/headline queries.
    if any(k in query.lower() for k in ("news", "headline", "today", "latest")):
        try:
            snippets.extend(_fetch_google_news(query, headers))
            if snippets:
                source = "https://news.google.com"
        except Exception:
            pass

    if not snippets:
        url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        source = str(data.get("AbstractURL") or "")
        if data.get("AbstractText"):
            snippets.append(str(data["AbstractText"]))
        if data.get("Answer"):
            snippets.append(str(data["Answer"]))
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                snippets.append(str(topic["Text"]))

    # Fall back to DuckDuckGo HTML results, then Google News RSS if still empty.
    if not snippets:
        html_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
        html_req = urllib.request.Request(html_url, headers=headers)
        with urllib.request.urlopen(html_req, timeout=5.0) as resp:
            page = resp.read().decode("utf-8", errors="replace")
        for m in _DDG_SNIPPET_RE.finditer(page):
            txt = _clean_html(m.group(1) or m.group(2) or "")
            if txt:
                snippets.append(txt)
            if len(snippets) >= 4:
                break

    if not snippets:
        try:
            snippets.extend(_fetch_google_news(query, headers))
        except Exception:
            pass

    return {
        "query": query,
        "summary": " | ".join(snippets) if snippets else "No web results found.",
        "source": source,
    }


class JarvisToolkit:
    # Exposes safe, config-gated local & web tools to Gemini function calling.

    def __init__(
        self,
        settings: Settings,
        on_timer_done: Callable[[str], Awaitable[None]] | None = None,
        repo: Any | None = None,
        get_active_user_id: Callable[[], int | None] | None = None,
        get_latest_frame: Callable[[], Any] | None = None,
        vision_router: Any | None = None,
    ) -> None:
        self._settings = settings
        self._on_timer_done = on_timer_done
        self._repo = repo
        self._get_active_user_id = get_active_user_id
        self._get_latest_frame = get_latest_frame
        self._vision_router = vision_router
        self._timers: set[asyncio.Task[None]] = set()

    def gemini_tools(self) -> list[types.Tool]:
        decls = [
            types.FunctionDeclaration(
                name="get_current_datetime",
                description="Get the current local date, day of the week, and time.",
            ),
            types.FunctionDeclaration(
                name="get_system_status",
                description="Get local PC CPU, RAM, GPU VRAM, and battery status.",
            ),
        ]
        if self._settings.allow_web_search:
            decls.append(
                types.FunctionDeclaration(
                    name="web_search",
                    description=(
                        "Search the web for quick current facts, definitions, or news summaries."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(
                                type=types.Type.STRING, description="Concise search query"
                            )
                        },
                        required=["query"],
                    ),
                )
            )
        if self._settings.enable_os_actions and self._settings.allow_timers:
            decls.append(
                types.FunctionDeclaration(
                    name="set_timer",
                    description="Set a countdown timer in seconds with a short label.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "seconds": types.Schema(
                                type=types.Type.INTEGER,
                                description="Duration in seconds (1 to 86400)",
                            ),
                            "label": types.Schema(
                                type=types.Type.STRING, description="Short timer label"
                            ),
                        },
                        required=["seconds"],
                    ),
                )
            )
        if self._settings.enable_os_actions and self._settings.allow_open_urls:
            decls.append(
                types.FunctionDeclaration(
                    name="open_url",
                    description="Open an http or https website URL in the user's default browser.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "url": types.Schema(
                                type=types.Type.STRING, description="Full http(s) URL to open"
                            )
                        },
                        required=["url"],
                    ),
                )
            )
        if self._settings.enable_os_actions and self._settings.allow_open_apps:
            apps_csv = ", ".join(sorted(self._settings.allowed_apps.keys()))
            decls.append(
                types.FunctionDeclaration(
                    name="open_application",
                    description=f"Launch an allowed desktop app. Allowed names: {apps_csv}.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "app_name": types.Schema(
                                type=types.Type.STRING,
                                description="Allowed application name from the configured list",
                            )
                        },
                        required=["app_name"],
                    ),
                )
            )
        if self._repo is not None:
            decls.extend(
                [
                    types.FunctionDeclaration(
                        name="remember_fact",
                        description="Save an important user fact or preference long-term.",
                        parameters=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "fact": types.Schema(
                                    type=types.Type.STRING,
                                    description="Short factual note to remember across sessions",
                                )
                            },
                            required=["fact"],
                        ),
                    ),
                    types.FunctionDeclaration(
                        name="recall_facts",
                        description="List saved long-term facts about the current user.",
                    ),
                    types.FunctionDeclaration(
                        name="forget_fact",
                        description="Delete saved long-term facts matching a keyword.",
                        parameters=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "keyword": types.Schema(
                                    type=types.Type.STRING,
                                    description="Keyword to match facts to forget",
                                )
                            },
                            required=["keyword"],
                        ),
                    ),
                ]
            )
        if (
            self._settings.allow_camera_vision
            and self._get_latest_frame is not None
            and self._vision_router is not None
        ):
            decls.append(
                types.FunctionDeclaration(
                    name="look_at_camera",
                    description=(
                        "Inspect the current live webcam frame to answer what the user "
                        "is holding, showing, or looking at."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "question": types.Schema(
                                type=types.Type.STRING,
                                description="What to look for or read in the webcam image",
                            )
                        },
                        required=["question"],
                    ),
                )
            )
        return [types.Tool(function_declarations=decls)]

    async def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        params = args or {}
        handlers = {
            "get_current_datetime": self._get_current_datetime,
            "get_system_status": self._get_system_status,
            "web_search": self._web_search,
            "set_timer": self._set_timer,
            "open_url": self._open_url,
            "open_application": self._open_application,
            "remember_fact": self._remember_fact,
            "recall_facts": self._recall_facts,
            "forget_fact": self._forget_fact,
            "look_at_camera": self._look_at_camera,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        return await handler(params)

    async def _get_current_datetime(self, _: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now()
        return {
            "ok": True,
            "date": now.strftime("%A, %B %d, %Y"),
            "time": now.strftime("%I:%M %p").lstrip("0"),
        }

    async def _get_system_status(self, _: dict[str, Any]) -> dict[str, Any]:
        status = await asyncio.to_thread(_read_windows_memory_and_battery)
        gpu = await asyncio.to_thread(_read_gpu_status)
        if gpu:
            status.update(gpu)
        status["ok"] = True
        return status

    async def _web_search(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self._settings.allow_web_search:
            return {"ok": False, "error": "Web search is disabled in config."}
        query = str(params.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "Search query cannot be empty."}
        try:
            res = await asyncio.to_thread(_fetch_ddg_summary, query)
            return {"ok": True, **res}
        except Exception as exc:
            return {"ok": False, "error": f"Web lookup failed: {exc}"}

    async def _set_timer(self, params: dict[str, Any]) -> dict[str, Any]:
        if not (self._settings.enable_os_actions and self._settings.allow_timers):
            return {"ok": False, "error": "Timers are disabled in config."}
        try:
            seconds = int(params.get("seconds", 0))
        except (TypeError, ValueError):
            return {"ok": False, "error": "Timer seconds must be a whole number."}
        if seconds < 1 or seconds > 86400:
            return {"ok": False, "error": "Timer must be between 1 second and 24 hours."}
        label = str(params.get("label") or "Timer").strip()[:60]

        async def _run_timer() -> None:
            await asyncio.sleep(seconds)
            if self._on_timer_done is not None:
                await self._on_timer_done(label)

        task = asyncio.create_task(_run_timer())
        self._timers.add(task)
        task.add_done_callback(self._timers.discard)
        return {"ok": True, "seconds": seconds, "label": label}

    async def _open_url(self, params: dict[str, Any]) -> dict[str, Any]:
        if not (self._settings.enable_os_actions and self._settings.allow_open_urls):
            return {"ok": False, "error": "Opening URLs is disabled in config."}
        url = str(params.get("url", "")).strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return {"ok": False, "error": "Only valid http or https URLs are allowed."}
        opened = await asyncio.to_thread(webbrowser.open, url)
        return {"ok": bool(opened), "url": url}

    async def _open_application(self, params: dict[str, Any]) -> dict[str, Any]:
        if not (self._settings.enable_os_actions and self._settings.allow_open_apps):
            return {"ok": False, "error": "Opening applications is disabled in config."}
        key = str(params.get("app_name", "")).strip().lower()
        target = self._settings.allowed_apps.get(key)
        if not target:
            allowed = ", ".join(sorted(self._settings.allowed_apps.keys()))
            return {"ok": False, "error": f"'{key}' is not in allowed_apps ({allowed})."}
        # Resolve PATH shims (e.g. code.cmd on Windows) without enabling shell=True.
        resolved = shutil.which(target) or target
        try:
            await asyncio.to_thread(subprocess.Popen, [resolved], shell=False)
            return {"ok": True, "app": key, "target": resolved}
        except OSError as exc:
            return {"ok": False, "error": f"Could not launch {key}: {exc}"}

    def _active_uid(self) -> int | None:
        return self._get_active_user_id() if self._get_active_user_id is not None else None

    async def _remember_fact(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._repo is None:
            return {"ok": False, "error": "Long-term memory store is not configured."}
        fact = str(params.get("fact", "")).strip()
        if not fact:
            return {"ok": False, "error": "Fact cannot be empty."}
        mem_id = await self._repo.save_memory(fact, user_id=self._active_uid())
        return {"ok": True, "id": mem_id, "fact": fact}

    async def _recall_facts(self, _: dict[str, Any]) -> dict[str, Any]:
        if self._repo is None:
            return {"ok": False, "error": "Long-term memory store is not configured."}
        facts = await self._repo.list_memories(user_id=self._active_uid(), limit=12)
        return {"ok": True, "facts": facts}

    async def _forget_fact(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._repo is None:
            return {"ok": False, "error": "Long-term memory store is not configured."}
        kw = str(params.get("keyword", "")).strip()
        if not kw:
            return {"ok": False, "error": "Keyword cannot be empty."}
        deleted = await self._repo.forget_memory(kw, user_id=self._active_uid())
        return {"ok": True, "deleted": deleted}

    async def _look_at_camera(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self._settings.allow_camera_vision:
            return {"ok": False, "error": "Camera vision is disabled in config."}
        if self._get_latest_frame is None or self._vision_router is None:
            return {"ok": False, "error": "Camera vision is not connected."}
        frame = self._get_latest_frame()
        if frame is None:
            return {"ok": False, "error": "No camera frame is available yet."}

        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return {"ok": False, "error": "Failed to encode camera frame."}
        question = str(params.get("question") or "Describe briefly what you see.").strip()
        desc = await self._vision_router.analyze_image(bytes(buf), question)
        return {"ok": True, "observation": desc}

    def cancel_timers(self) -> None:
        for t in list(self._timers):
            t.cancel()
        self._timers.clear()


if __name__ == "__main__":

    async def _self_test() -> None:
        cfg = Settings(_env_file=None)
        tk = JarvisToolkit(cfg)
        dt = await tk.execute("get_current_datetime")
        st = await tk.execute("get_system_status")
        bad_url = await tk.execute("open_url", {"url": "file:///C:/Windows"})
        bad_app = await tk.execute("open_application", {"app_name": "rm_rf"})
        assert dt["ok"] and st["ok"]
        assert not bad_url["ok"] and not bad_app["ok"]
        print("tools/system.py self-test passed:", dt, st)

    asyncio.run(_self_test())

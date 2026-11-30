# Unit tests for JarvisToolkit system, timer, and configurable OS-action guardrails.

import asyncio

from ai_assistant.config import Settings
from ai_assistant.tools import JarvisToolkit


async def test_toolkit_datetime_and_system_status() -> None:
    tk = JarvisToolkit(Settings(_env_file=None))
    dt = await tk.execute("get_current_datetime")
    st = await tk.execute("get_system_status")
    assert dt["ok"] is True and dt["date"] and dt["time"]
    assert st["ok"] is True and st["cpu_cores"] >= 1


async def test_toolkit_respects_config_os_action_toggles() -> None:
    disabled_cfg = Settings(_env_file=None, enable_os_actions=False, allow_web_search=False)
    tk = JarvisToolkit(disabled_cfg)

    decl_names = {d.name for d in tk.gemini_tools()[0].function_declarations}
    assert decl_names == {"get_current_datetime", "get_system_status"}

    assert (await tk.execute("open_url", {"url": "https://example.com"}))["ok"] is False
    assert (await tk.execute("open_application", {"app_name": "notepad"}))["ok"] is False
    assert (await tk.execute("set_timer", {"seconds": 1}))["ok"] is False
    assert (await tk.execute("web_search", {"query": "python"}))["ok"] is False


async def test_toolkit_rejects_unsafe_url_and_unlisted_app() -> None:
    cfg = Settings(_env_file=None, allowed_apps={"notepad": "notepad.exe"})
    tk = JarvisToolkit(cfg)

    bad_url = await tk.execute("open_url", {"url": "file:///C:/Windows/System32"})
    bad_app = await tk.execute("open_application", {"app_name": "powershell"})
    assert bad_url["ok"] is False
    assert bad_app["ok"] is False


async def test_toolkit_timer_fires_callback() -> None:
    fired: list[str] = []

    async def _on_done(label: str) -> None:
        fired.append(label)

    tk = JarvisToolkit(Settings(_env_file=None), on_timer_done=_on_done)
    res = await tk.execute("set_timer", {"seconds": 1, "label": "tea"})
    assert res["ok"] is True
    await asyncio.sleep(1.15)
    assert fired == ["tea"]


async def test_web_search_falls_back_to_html_results(monkeypatch) -> None:
    import io
    import urllib.request

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=4.0):
        if "api.duckduckgo.com" in req.full_url:
            return _Resp(b'{"AbstractText": "", "Answer": "", "RelatedTopics": []}')
        return _Resp(
            b'<a class="result__a">Latest AI News</a>'
            b'<a class="result__snippet">Open-source local models &amp; CUDA tools surge.</a>'
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    tk = JarvisToolkit(Settings(_env_file=None))
    res = await tk.execute("web_search", {"query": "latest AI news"})
    assert res["ok"] is True
    assert "Latest AI News" in res["summary"]
    assert "CUDA tools surge" in res["summary"]


async def test_toolkit_memory_tools(tmp_path) -> None:
    from ai_assistant.db import Repository, open_db

    conn = await open_db(tmp_path / "tk_mem.db")
    try:
        repo = Repository(conn)
        await repo.init_schema()
        uid = await repo.get_or_create_user("Tushar")
        tk = JarvisToolkit(
            Settings(_env_file=None),
            repo=repo,
            get_active_user_id=lambda: uid,
        )
        assert (await tk.execute("remember_fact", {"fact": "Likes green tea"}))["ok"] is True
        recalled = await tk.execute("recall_facts")
        assert recalled["ok"] is True and recalled["facts"] == ["Likes green tea"]
        forgot = await tk.execute("forget_fact", {"keyword": "green tea"})
        assert forgot["ok"] is True and forgot["deleted"] == 1
    finally:
        await conn.close()


async def test_toolkit_look_at_camera() -> None:
    import numpy as np

    class _FakeVisionRouter:
        def __init__(self) -> None:
            self.seen_prompt = ""
            self.seen_bytes = 0

        async def analyze_image(self, image_bytes: bytes, prompt: str) -> str:
            self.seen_bytes = len(image_bytes)
            self.seen_prompt = prompt
            return "You are holding a blue coffee mug."

    fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    vr = _FakeVisionRouter()
    tk = JarvisToolkit(
        Settings(_env_file=None),
        get_latest_frame=lambda: fake_frame,
        vision_router=vr,
    )
    res = await tk.execute("look_at_camera", {"question": "What am I holding?"})
    assert res["ok"] is True
    assert "blue coffee mug" in res["observation"]
    assert vr.seen_bytes > 100 and vr.seen_prompt == "What am I holding?"


async def test_web_search_uses_google_news_rss_for_news(monkeypatch) -> None:
    import io
    import urllib.request

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=5.0):
        assert "news.google.com/rss" in req.full_url
        return _Resp(
            b"<rss><channel><item><title>AI Breakthrough Announced</title></item></channel></rss>"
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    tk = JarvisToolkit(Settings(_env_file=None))
    res = await tk.execute("web_search", {"query": "news today"})
    assert res["ok"] is True
    assert "AI Breakthrough Announced" in res["summary"]


def test_system_power_status_uses_unsigned_bytes() -> None:
    # Ensure Win32 BYTE fields (e.g. 255 = unknown) are unsigned, not negative.
    from ai_assistant.tools.system import _SYSTEM_POWER_STATUS

    pwr = _SYSTEM_POWER_STATUS(
        ACLineStatus=255,
        BatteryFlag=255,
        BatteryLifePercent=255,
        SystemStatusFlag=1,
    )
    assert pwr.BatteryLifePercent == 255
    assert pwr.ACLineStatus == 255


async def test_open_application_resolves_via_shutil_which(monkeypatch) -> None:
    # Ensure open_application resolves PATH shims via shutil.which with shell=False.
    import shutil
    import subprocess

    launched: list[tuple[list[str], bool]] = []

    monkeypatch.setattr(shutil, "which", lambda name: f"C:\\Tools\\{name}.cmd")
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, shell=False: launched.append((cmd, shell)),
    )

    cfg = Settings(
        _env_file=None,
        enable_os_actions=True,
        allow_open_apps=True,
        allowed_apps={"vscode": "code"},
    )
    tk = JarvisToolkit(cfg)
    res = await tk.execute("open_application", {"app_name": "vscode"})
    assert res["ok"] is True
    assert res["target"] == "C:\\Tools\\code.cmd"
    assert launched == [(["C:\\Tools\\code.cmd"], False)]

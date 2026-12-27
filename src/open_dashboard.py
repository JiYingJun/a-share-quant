#!/usr/bin/env python3
"""龙图腾看板本地启动器 + 更新服务。

每次启动：
  1. 检测当前日期与 16:00 截止规则（第二天 16:00 前只显示前一交易日数据）；
  2. 若本地缺少截至当前可见交易日的日线，自动增量下载（多源补缺）并合并本地文件；
  3. 同步下载涨停原因、重算跟踪池、重建看板（HTML/JSON/单文件）；
  4. 提供本地 HTTP 服务与 /api/status、/api/update 接口，页面实时显示下载/更新进度；
  5. 默认打开浏览器到看板页面；页面定时轮询状态，跨过 16:00 后自动触发更新并刷新数据。
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
import webbrowser
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

try:
    from . import update_daily as ud
except ImportError:
    import update_daily as ud

STATE_LOCK = threading.Lock()
STATUS: dict = {
    "ok": True,
    "updating": False,
    "percent": 0.0,
    "stage": "启动中",
    "message": "读取交易日历与本地数据日期",
    "current": None,
    "total": None,
    "cutoff_date": None,
    "master_max": None,
    "data_end": None,
    "missing_dates": [],
    "error": None,
    "last_updated": None,
    "data_version": None,
    "now": None,
}
NOW_OVERRIDE: datetime | None = None
LAST_ERROR_TIME = 0.0


def snapshot() -> dict:
    with STATE_LOCK:
        return json.loads(json.dumps(STATUS, ensure_ascii=False, default=str))


def dash_version() -> str | None:
    try:
        return str(ud.DASH_JSON.stat().st_mtime_ns)
    except Exception:
        return None


def _current_now() -> datetime:
    return NOW_OVERRIDE or datetime.now()


def refresh_quick_status() -> None:
    """不联网快速刷新状态（日历缓存+工作日兜底）。"""
    try:
        sched = ud.get_schedule(_current_now(), use_network=False)
    except Exception:
        sched = {}
    with STATE_LOCK:
        if sched.get("cutoff_date"):
            STATUS["cutoff_date"] = sched.get("cutoff_date")
        STATUS["master_max"] = sched.get("master_max") or ud.master_max_date()
        STATUS["data_end"] = STATUS["master_max"]
        STATUS["missing_dates"] = sched.get("missing_dates") or []
        STATUS["now"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not STATUS.get("data_version"):
            STATUS["data_version"] = dash_version()


def start_update(force_rebuild: bool = False) -> bool:
    with STATE_LOCK:
        if STATUS.get("updating"):
            return False
        STATUS.update({
            "updating": True, "percent": 0.0, "stage": "准备更新",
            "message": "检查交易日历与本地数据", "current": None, "total": None,
            "error": None, "now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    threading.Thread(target=_worker, args=(force_rebuild,), daemon=True).start()
    return True


def _worker(force_rebuild: bool) -> None:
    def cb(percent, stage="", message="", current=None, total=None):
        with STATE_LOCK:
            STATUS["percent"] = float(percent)
            STATUS["stage"] = stage or "更新中"
            STATUS["message"] = message or ""
            STATUS["current"] = current
            STATUS["total"] = total
            STATUS["now"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[页面进度 {float(percent):5.1f}%] {stage} · {message}", flush=True)

    try:
        res = ud.check_and_update(now=NOW_OVERRIDE, force_rebuild=force_rebuild,
                                  reporter=cb)
        with STATE_LOCK:
            STATUS["cutoff_date"] = res.get("cutoff_date") or STATUS.get("cutoff_date")
            STATUS["master_max"] = res.get("master_max_after") or ud.master_max_date()
            STATUS["data_end"] = STATUS["master_max"]
            STATUS["missing_dates"] = []
            STATUS["error"] = None
            STATUS["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            STATUS["data_version"] = dash_version()
    except Exception as exc:
        with STATE_LOCK:
            STATUS["error"] = str(exc)
            STATUS["stage"] = "更新失败"
            STATUS["message"] = str(exc)
            try:
                STATUS["cutoff_date"] = ud.get_schedule(
                    _current_now(), use_network=False).get("cutoff_date")
            except Exception:
                pass
            STATUS["master_max"] = ud.master_max_date()
            STATUS["data_end"] = STATUS["master_max"]
            STATUS["data_version"] = dash_version()
        global LAST_ERROR_TIME
        LAST_ERROR_TIME = time.time()
        print(f"[更新失败] {exc}", flush=True)
    finally:
        with STATE_LOCK:
            STATUS["updating"] = False
            STATUS["now"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def monitor_loop(stop_event: threading.Event) -> None:
    """后台定时检查：跨过 16:00 或出现遗漏交易日时自动更新。"""
    while not stop_event.wait(15):
        try:
            sched = ud.get_schedule(_current_now(), use_network=False)
        except Exception:
            continue
        with STATE_LOCK:
            upd = STATUS.get("updating")
            if not upd:
                if sched.get("cutoff_date"):
                    STATUS["cutoff_date"] = sched.get("cutoff_date")
                STATUS["master_max"] = sched.get("master_max") or ud.master_max_date()
                STATUS["data_end"] = STATUS["master_max"]
                STATUS["missing_dates"] = sched.get("missing_dates") or []
                STATUS["data_version"] = dash_version()
                STATUS["now"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            err = STATUS.get("error")
        if upd:
            continue
        need = bool(sched.get("missing_dates")) or sched.get("cutoff_date") and (
            not STATUS.get("master_max") or sched.get("cutoff_date") > STATUS.get("master_max"))
        if not need:
            continue
        if err and time.time() - LAST_ERROR_TIME < 600:
            continue
        start_update(force_rebuild=False)


def find_free_port(host: str, start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"{start}~{start + 49} 端口均被占用")


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ud.DASHBOARD_DIR), **kwargs)

    def log_message(self, fmt, *args):  # 静默静态请求日志
        pass

    def _json(self, obj, code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self._json(snapshot())
            return
        if path == "/api/update":
            self._json({"ok": False, "error": "请使用 POST /api/update"}, 405)
            return
        if path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/tracking_dashboard.html")
            self.end_headers()
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/update":
            start_update(force_rebuild=False)
            self._json(snapshot())
            return
        self._json({"ok": False, "error": "not found"}, 404)


def parse_now(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"无法解析时间：{s}")


def main() -> None:
    global NOW_OVERRIDE, LAST_ERROR_TIME
    p = argparse.ArgumentParser(description="龙图腾看板本地启动器与自动更新服务")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认本机）")
    p.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765，被占用自动顺延）")
    p.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    p.add_argument("--no-update", action="store_true", help="启动时不检查/下载数据，仅提供页面服务")
    p.add_argument("--no-monitor", action="store_true", help="关闭后台定时自动检查更新")
    p.add_argument("--force-rebuild", action="store_true",
                   help="启动时即使无新交易日也重算跟踪池与看板")
    p.add_argument("--now", type=str, default=None,
                   help="覆盖当前时间（测试用，如 '2026-12-28 15:30'）")
    args = p.parse_args()

    NOW_OVERRIDE = parse_now(args.now)
    refresh_quick_status()
    port = args.port if args.port else 8765
    # 端口被占用时自动顺延
    if not _can_bind(args.host, port):
        port = find_free_port(args.host, port + 1)
    httpd = ThreadingHTTPServer((args.host, port), DashboardHandler)
    url = f"http://{args.host}:{port}/tracking_dashboard.html"

    sched = snapshot()
    print("龙图腾看板本地服务已启动", flush=True)
    print(f"  页面地址：{url}", flush=True)
    print(f"  当前时间：{_current_now().strftime('%Y-%m-%d %H:%M:%S')}（16:00 前只显示前一交易日）", flush=True)
    print(f"  可见截止交易日：{sched.get('cutoff_date') or '-'} | 本地最新：{sched.get('master_max') or '-'}", flush=True)
    print("  按 Ctrl+C 停止服务", flush=True)

    if not args.no_update:
        LAST_ERROR_TIME = 0.0
        start_update(force_rebuild=args.force_rebuild)
        if not args.no_monitor:
            stop = threading.Event()
            threading.Thread(target=monitor_loop, args=(stop,), daemon=True).start()
    else:
        stop = threading.Event()

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        stop.set()
        httpd.server_close()


def _can_bind(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False




if __name__ == "__main__":
    main()

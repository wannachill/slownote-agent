"""阶段 2 本地命令行：只用合成数据，离线模式不请求任何外部服务。"""

import argparse
import sqlite3
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import dotenv_values
from openai import OpenAI

from src.agents.main_agent import TextAgent
from src.graph.services import RuntimeServices
from src.graph.state import PendingConfirmation, TurnResult
from src.models.deepseek import DeepSeekTurnModel, OfflineTurnModel, TurnModel
from src.tools.sqlite_feeding import open_feeding_tools

ROOT = Path(__file__).resolve().parent.parent
DEEPSEEK_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
ACTIONS: dict[str, Literal["approve", "cancel", "revise"]] = {
    "/确认": "approve", "/取消": "cancel", "/更正": "revise",
}


def project_path(relative: str) -> Path:
    """拒绝解析后离开项目的绝对路径、越级路径和符号链接。"""
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("运行文件必须放在当前项目下。")
    return path


def demo_db_path(*, offline: bool, configured: str | None) -> Path:
    """离线演示库与在线演示库分开；不接受 SQLite URI 或项目外数据库。"""
    runtime = project_path("data/runtime")
    if runtime != ROOT / "data" / "runtime":
        raise ValueError("data/runtime 不能链接到其它目录。")
    path = project_path("data/runtime/offline-records.sqlite3" if offline else (
        configured or "data/runtime/records.sqlite3"
    ))
    if not path.is_relative_to(runtime) or path.suffix != ".sqlite3":
        raise ValueError("本地记录库必须位于 data/runtime 下，且扩展名为 .sqlite3。")
    if not offline and path == project_path("data/runtime/offline-records.sqlite3"):
        raise ValueError("在线与离线演示必须使用不同的记录库。")
    if any(path.with_name(path.name + suffix).is_symlink() for suffix in ("-journal", "-wal", "-shm")):
        raise ValueError("SQLite 临时文件不能是符号链接。")
    return path


def run_session(agent: TextAgent, zone: ZoneInfo) -> None:
    """只在明确的待确认状态处理斜杠指令；普通文字不会自动变成授权。"""
    thread_id = uuid4().hex
    pending: PendingConfirmation | None = None
    while True:
        try:
            text = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出；未确认草稿不会写入。")
            return
        if text == "/退出":
            print("已退出；未确认草稿不会写入。")
            return
        if pending:
            action = ACTIONS.get(text)
            if action is None:
                print("尚有待确认草稿。输入 /确认、/取消 或 /更正。")
                continue
            result = agent.resume_confirmation(thread_id=thread_id, decision={
                "action": action, "draft_version": pending["draft_version"],
            })
        elif text.startswith("/"):
            print("当前无待确认草稿。请直接输入记录或查询，或用 /退出。")
            continue
        else:
            result = agent.handle_turn(thread_id=thread_id, turn={
                "turn_id": uuid4().hex, "baby_id": "demo-baby", "text": text, "source": "text",
                "received_at": datetime.now(zone).replace(microsecond=0),
            })
        pending = result.get("confirmation")
        print_result(result)


def print_result(result: TurnResult) -> None:
    print(f"助手 > {result['text']}")
    if result["status"] == "needs_confirmation":
        print("         输入 /确认、/取消 或 /更正。")


def main() -> int:
    parser = argparse.ArgumentParser(description="SlowNote Agent 阶段 2 · 喂养文字演示")
    parser.add_argument("--offline", action="store_true", help="仅用本地规则，不使用 DeepSeek")
    parser.add_argument("--timezone", default="Asia/Shanghai", help="自然日查询时区（默认 Asia/Shanghai）")
    args = parser.parse_args()

    with ExitStack() as stack:
        try:
            zone = ZoneInfo(args.timezone)
            # 不搜索父目录，不载入整份 .env 到进程环境，不插值。
            settings = {} if args.offline else dotenv_values(project_path(".env"), interpolate=False)
            db_path = demo_db_path(offline=args.offline, configured=settings.get("SLOWNOTE_RECORDS_DB"))
            model: TurnModel
            if args.offline:
                model = OfflineTurnModel()
            else:
                key = (settings.get("DEEPSEEK_API_KEY") or "").strip()
                if not key:
                    raise ValueError("请在本项目 .env 配置 DEEPSEEK_API_KEY，或追加 --offline。")
                if (settings.get("DEEPSEEK_BASE_URL") or DEEPSEEK_URL).rstrip("/") not in {DEEPSEEK_URL, f"{DEEPSEEK_URL}/v1"}:
                    raise ValueError("演示只允许 DeepSeek 官方 API 地址，不向其它地址发送密钥。")
                client = stack.enter_context(OpenAI(api_key=key, base_url=DEEPSEEK_URL, timeout=15, max_retries=0))
                model = DeepSeekTurnModel(client, (settings.get("DEEPSEEK_MODEL") or "").strip() or DEFAULT_MODEL)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tools = stack.enter_context(open_feeding_tools(db_path))
        except (ValueError, OSError, sqlite3.Error, ZoneInfoNotFoundError) as error:
            print(f"无法启动本地演示：{error}")
            return 2

        mode = "离线规则（无模型调用）" if args.offline else "DeepSeek 在线模型"
        print(f"SlowNote Agent · {mode} · 只输入合成样本；/退出 结束。")
        run_session(TextAgent(RuntimeServices(model=model, feeding=tools)), zone)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""阶段 3 本地命令行：只用合成数据，离线模式不请求任何外部服务。"""

import argparse
import sqlite3
from datetime import datetime
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.agents.main_agent import TextAgent
from src.graph.state import PendingConfirmation, TurnResult
from src.runtime import open_runtime

ACTIONS: dict[str, Literal["approve", "cancel", "revise"]] = {
    "/确认": "approve", "/取消": "cancel", "/更正": "revise",
}


def run_session(agent: TextAgent, zone: ZoneInfo, thread_id: str) -> None:
    """只在明确的待确认状态处理斜杠指令；普通文字不会自动变成授权。"""
    pending: PendingConfirmation | None = agent.pending(thread_id=thread_id)
    if pending:
        print_result({"status": "needs_confirmation", "text": pending["preview"]})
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
    for i, item in enumerate(result.get("evidence", []), 1):
        print(f"[{i}] {item['title']} · {item['locator']} · {item.get('url', '')}")
    if result["status"] == "needs_confirmation":
        print("         输入 /确认、/取消 或 /更正。")


def main() -> int:
    parser = argparse.ArgumentParser(description="SlowNote Agent 阶段 3 · 育儿记录演示")
    parser.add_argument("--offline", action="store_true", help="仅用本地规则，不使用 DeepSeek")
    parser.add_argument("--timezone", default="Asia/Shanghai", help="自然日查询时区（默认 Asia/Shanghai）")
    parser.add_argument("--session", help="使用上次的 32 位会话 ID 恢复待确认草稿")
    args = parser.parse_args()
    if args.session and (len(args.session) != 32 or any(c not in "0123456789abcdef" for c in args.session)):
        parser.error("--session 必须为 32 位小写十六进制")
    session = args.session or uuid4().hex

    try:
        zone = ZoneInfo(args.timezone)
        with open_runtime(offline=args.offline) as (agent, _):
            mode = "离线规则（无模型调用）" if args.offline else "DeepSeek 在线模型"
            print(f"SlowNote Agent · {mode} · 只输入合成样本；/退出 结束。")
            print(f"会话 ID：{session}")
            run_session(agent, zone, session)
    except (ValueError, OSError, sqlite3.Error, ZoneInfoNotFoundError) as error:
        print(f"无法启动本地演示：{error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

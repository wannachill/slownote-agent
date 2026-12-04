r"""自主 Agent 命令行：走 harness 的多轮工具循环，非旧版确定性工作流。

启动：
    .\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline
    .\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli           # 需 .env 配 DEEPSEEK_API_KEY
"""

import argparse
import json
import logging
import re
from contextlib import ExitStack

from harness import AutonomousAgent, open_harness
from harness.agent import is_control
from harness.runtime import HarnessConfigError
from src.memory.profile import ProfileConflict
from src.observability.ledger import capture, usage_summary

LOGGER = logging.getLogger(__name__)


def keep_in_history(text: str) -> bool:
    # 控制命令不进历史：它们不携带事实，进了只会占掉最近 4 轮的原文额度。
    return not is_control(text)


def _configure_default(agent: AutonomousAgent, baby_id: str, command: str) -> None:
    match = re.fullmatch(r"/设置默认奶量\s+([0-9]{1,3})", command)
    if not match or not 1 <= int(match[1]) <= 500:
        print("用法：/设置默认奶量 120（单位固定为 mL，范围 1–500）。")
        return
    amount = int(match[1])
    try:
        current = agent.load_profile(baby_id=baby_id)
        before = f"{current['confirmed_defaults']['amount_ml']} mL" if current else "未设置"
        print(f"默认奶量：{before} → {amount} mL。不会新增喂养记录。")
        if input("输入『确认设置』保存，其他输入取消 > ").strip() != "确认设置":
            print("已取消设置。")
            return
        agent.save_confirmed_profile(baby_id=baby_id, amount_ml=amount,
                                     expected_version=current['version'] if current else None)
        print("默认奶量已保存，可说『还是老样子』生成待确认草稿。")
    except (EOFError, KeyboardInterrupt):
        print("\n已取消设置。")
    except ProfileConflict:
        print("设置已在别处变更，请重新查看并确认。")
    except Exception:
        LOGGER.warning("cli.profile_setting_failed")
        print("默认奶量设置不可用，未保存。")


def main() -> None:
    parser = argparse.ArgumentParser(description="SlowNote 自主育儿 Agent")
    parser.add_argument("--offline", action="store_true", help="不调用模型，用规则替身演示 agent loop")
    parser.add_argument("--baby", default="demo-baby", help="宝宝 ID")
    parser.add_argument("--namespace", default="", help="独立运行命名空间")
    parser.add_argument("--session", help="显式命名本地会话，跨进程恢复待确认草稿（/草稿）和会话撤销", default=None)
    parser.add_argument('--trace', action='store_true', help='逐轮在终端输出脱敏本地调用账本，不上传')
    parser.add_argument('--jev-synthetic', action='store_true',
                        help='试验：只允许向 TypeSafe 发送预置白名单中的合成问题')
    args = parser.parse_args()
    if args.offline and args.jev_synthetic:
        parser.exit(2, '配置错误：--jev-synthetic 不能与 --offline 同用。\n')

    mode = "离线规则替身，不调用模型" if args.offline else "DeepSeek 接口，使用合成数据"
    if args.jev_synthetic:
        mode += '；Jev 只接收白名单中的预置合成问句，请勿输入真实或可识别信息'
    with ExitStack() as stack:
        try:
            agent, _ = stack.enter_context(open_harness(offline=args.offline, namespace=args.namespace,
                                                         session=args.session, jev_synthetic=args.jev_synthetic))
        except HarnessConfigError as error:
            parser.exit(2, f'配置错误：{error}\n')
        except ValueError:
            parser.exit(2, '配置错误：无法初始化本地运行环境，请检查运行路径与配置。\n')
        print(f"SlowNote 自主 Agent（{mode}；输入 /退出 结束）")
        tools = [t["function"]["name"] for t in agent.registry.schemas()]
        print(f"模型侧工具：{', '.join(tools)}")
        history: list[dict] = []
        while True:
            try:
                text = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出。")
                return
            if text in ("/退出", "exit", "quit"):
                print("已退出。")
                return
            if not text:
                continue
            if text.startswith("/设置默认奶量"):
                _configure_default(agent, args.baby, text)
                continue
            if args.trace:
                with capture() as trace:
                    result = agent.run(text, baby_id=args.baby, history=history)
                print('trace > ' + json.dumps({**trace.export(), 'usage': usage_summary(trace.spans)}))
            else:
                result = agent.run(text, baby_id=args.baby, history=history)
            if keep_in_history(text):
                # 只把「这句话」和「这句回复」记进历史；压缩发生在下一轮的拼装里。
                history.extend([{'role': 'user', 'content': text},
                                {'role': 'assistant', 'content': result.text}])
            print(f"agent > {result.text}")
            for step in result.steps:
                if step.tool_calls:
                    print(f"    [轮{step.turn}] 工具: {', '.join(step.tool_calls)}")


if __name__ == "__main__":
    main()

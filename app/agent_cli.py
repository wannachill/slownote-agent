r"""自主 Agent 命令行：走 harness 的多轮工具循环，非旧版确定性工作流。

启动：
    .\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli --offline
    .\.venv\Scripts\python.exe -B -X utf8 -m app.agent_cli           # 需 .env 配 DEEPSEEK_API_KEY
"""

import argparse

from harness import open_harness


def main() -> None:
    parser = argparse.ArgumentParser(description="SlowNote 自主育儿 Agent")
    parser.add_argument("--offline", action="store_true", help="不调用模型，用规则替身演示 agent loop")
    parser.add_argument("--baby", default="demo-baby", help="宝宝 ID")
    parser.add_argument("--namespace", default="", help="独立运行命名空间")
    args = parser.parse_args()

    print("SlowNote 自主 Agent（输入 /退出 结束；说「撤销」可回滚最近一次写入）")
    with open_harness(offline=args.offline, namespace=args.namespace) as (agent, audit):
        tools = [t["function"]["name"] for t in agent.registry.schemas(include_commit=True)]
        print(f"可用工具：{', '.join(tools)}")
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
            result = agent.run(text, baby_id=args.baby)
            print(f"agent > {result.text}")
            for step in result.steps:
                if step.tool_calls:
                    print(f"    [轮{step.turn}] 工具: {', '.join(step.tool_calls)}")


if __name__ == "__main__":
    main()

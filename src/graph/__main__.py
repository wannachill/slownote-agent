"""离线检查图：只编译和输出 Mermaid，不调用任何业务节点。"""

from .workflow import build_graph


def main() -> None:
    print(build_graph().compile().get_graph().draw_mermaid())


if __name__ == "__main__":
    main()

"""CLI、Streamlit 和 MCP 共享路径与能力配置；不搜索父目录或连接云数据库。"""
import logging
import os
from contextlib import ExitStack, contextmanager
from typing import Iterator

from dotenv import dotenv_values
from openai import OpenAI

from src.agents.health_advisor import HealthAdvisor
from src.agents.main_agent import TextAgent
from src.graph.services import RuntimeServices
from src.memory.checkpoint import open_checkpointer
from src.memory.profile import SQLiteProfileStore
from src.models.deepseek import DeepSeekTurnModel, OfflineTurnModel
from rag.wiki import WikiGuide, WikiResult
from src.tools.mcp_client import LocalMcpReadTools, LocalMcpWriteTools
from src.tools.sqlite_feeding import open_feeding_tools

from src.paths import ROOT, project_path, validate_runtime_path

LOGGER = logging.getLogger(__name__)
DEEPSEEK_URL = "https://api.deepseek.com"


def _build_model(stack: ExitStack, offline: bool, settings: dict):
    if offline:
        return OfflineTurnModel(), None
    key = (settings.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise ValueError("请配置本项目 .env 的 DEEPSEEK_API_KEY，或改用离线模式。")
    url = (settings.get("DEEPSEEK_BASE_URL") or DEEPSEEK_URL).rstrip("/")
    if url not in {DEEPSEEK_URL, f"{DEEPSEEK_URL}/v1"}:
        raise ValueError("演示只允许 DeepSeek 官方 API 地址。")
    client = stack.enter_context(OpenAI(api_key=key, base_url=url, timeout=15, max_retries=0))
    model = DeepSeekTurnModel(client, (settings.get("DEEPSEEK_MODEL") or "").strip() or "deepseek-v4-flash")
    return model, model.json_decision


@contextmanager
def open_runtime(*, offline: bool, namespace: str = "") -> Iterator[tuple[TextAgent, SQLiteProfileStore]]:
    """所有入口共用本地 Wiki；指南分有据、无据、不可用三态，不可用不冒充无据。"""
    if namespace and (not namespace.isascii() or not namespace.replace("-", "").replace("_", "").isalnum()):
        raise ValueError("invalid namespace")
    with ExitStack() as stack:
        settings = {} if offline else dotenv_values(project_path(".env"), interpolate=False)
        model, decision = _build_model(stack, offline, settings)
        prefix = f"data/runtime/{namespace}/" if namespace else "data/runtime/"
        mode = "offline-" if offline else ""
        files = {
            name: validate_runtime_path((settings.get(var) if not namespace else None) or f"{prefix}{mode}{name}.sqlite3", suffix=".sqlite3")
            for name, var in (("records", "SLOWNOTE_RECORDS_DB"), ("checkpoints", "SLOWNOTE_CHECKPOINT_DB"), ("profiles", "SLOWNOTE_PROFILE_DB"))
        }
        if len(set(files.values())) != len(files) or (not offline and any(p.name.startswith("offline-") for p in files.values())):
            raise ValueError("记录、画像和 checkpoint 文件须分开，且不可复用离线库。")
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        with open_feeding_tools(files["records"]):
            pass  # 初始化 schema；正式业务读/写走 stdio MCP。
        saver = stack.enter_context(open_checkpointer(files["checkpoints"]))
        profiles = SQLiteProfileStore(files["profiles"])
        read = LocalMcpReadTools(files["records"], ROOT)
        advisor = HealthAdvisor(select=decision)

        wiki_guide: WikiGuide | None = None
        wiki_init_failed = False

        def guide_search(question: str) -> WikiResult:
            nonlocal wiki_guide, wiki_init_failed
            try:
                if wiki_guide is None and not wiki_init_failed:
                    candidate = WikiGuide(project_path("data/guides"))
                    candidate.load()
                    wiki_guide = candidate
                if wiki_guide is None:
                    return WikiResult("unavailable")
                return wiki_guide.search(question)
            except Exception:
                wiki_init_failed = True
                LOGGER.warning("runtime.guide_index_unavailable")
                return WikiResult("unavailable")

        services = RuntimeServices(model=model, read=read, write=LocalMcpWriteTools(read), profiles=profiles,
                                   advisor=advisor, reflect=decision, guide_search=guide_search)
        yield TextAgent(services, saver=saver), profiles

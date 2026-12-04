"""上下文工程：一次请求窗口内的取舍，保证不超预算、关键事实不丢。

设计边界（面试可讲）：
1. 本模块只回答「这次请求放什么」，不回答「该不该长期记住」。跨会话的记忆召回
   属于 memory 模块；两者混在一起会让「为什么忘了」无法归因。
2. 压缩用抽取式而非生成式摘要：抽取式可离线逐条断言，生成式每次输出不同，
   只能靠人眼验收。代价是摘要读起来不连贯，收益是「事实没丢」能被写成测试。
3. token 数是上界估算，不是真实分词器：项目没有 tokenizer 依赖，宁可高估让请求
   更保守，也不假装精确。

模块分层：estimate（怎么数）→ facts（抽什么）→ budget（分多少）→ compact（怎么裁）
→ pipeline（怎么拼）→ store（怎么存）。六层都已落地。`observe` 不在六层里：它管的是
「进去的观测有多大」，两条手段（产生时截断、变旧后遮蔽）分别落在 compact 的两侧。
`store` 里有两件东西、两个库：`CompressionStore` 只存派生摘要（可丢），`TurnLog` 存页面
会话的原始轮次（删了就没了），用不同文件是为了让「删掉它安不安全」一眼可判。
"""

from .budget import DEFAULT_RESERVE_OUTPUT, DEFAULT_TOTAL, Budget, BudgetExceeded, Plan
from .compact import KEEP_RECENT_TURNS, Compression, Seed, compress, digest_of
from .estimate import estimate_messages, estimate_text
from .facts import Fact, extract_facts, missing, retention, retention_ratio
from .observe import KEEP_OBSERVATIONS, OBSERVATION_TOKENS, Clip, Masked, clip_payload, clip_text, mask_observations
from .pipeline import Assembly, assemble
from .store import DIALOG_KEEP, CachedSummary, CompressionStore, TurnLog

__all__ = [
    "DEFAULT_RESERVE_OUTPUT",
    "DEFAULT_TOTAL",
    "DIALOG_KEEP",
    "KEEP_OBSERVATIONS",
    "KEEP_RECENT_TURNS",
    "OBSERVATION_TOKENS",
    "Assembly",
    "Budget",
    "BudgetExceeded",
    "CachedSummary",
    "Clip",
    "Compression",
    "CompressionStore",
    "Fact",
    "Masked",
    "Plan",
    "Seed",
    "TurnLog",
    "assemble",
    "clip_payload",
    "clip_text",
    "compress",
    "digest_of",
    "estimate_messages",
    "estimate_text",
    "extract_facts",
    "mask_observations",
    "missing",
    "retention",
    "retention_ratio",
]

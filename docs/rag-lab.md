# 本地指南 Wiki 控制台

`app/rag_lab.py` 是一个只读的 Streamlit 页面，用于检查本地 Wiki 编译产物；它不执行向量检索、不读业务记录，也不会自动修改指南。

## 启动

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m streamlit run app/rag_lab.py
```

## 页面

| 页签 | 内容 |
|---|---|
| 目录浏览 | 展示 `index.md` 的标题、page_id、相对路径、摘要和节数；index 缺失时提示已降级扫描页面 |
| 读页预览 | 选择页面，查看 frontmatter 摘要与各英文原始 heading 下的中文摘要 |
| 一致性检查 | 对比 index 与页面文件，再对比编译页面与只读 `nhs.json` |

控制台只报告差异，不调用编译器修复。需要更新生成物时，先运行 `scripts/build_wiki.py`；录屏或验收前运行 `scripts/build_wiki.py --check` 和 `scripts/lint_wiki.py`。

## 边界

- Wiki 源数据是本地结构化摘要，不是 NHS 网页原文引语。
- 页面预览不是检索质量评估，也不产生召回率或拒答准确率指标。
- 当前指南问答由 harness 的 `list_guide_pages` → `read_guide_page` 两步工具处理；控制台不模拟模型路由。
- 控制台与 CLI 使用同一个 `rag.wiki.load_pages()` 页面解析逻辑。

## 验证

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_rag_lab -v
.\.venv\Scripts\python.exe -B -X utf8 scripts/lint_wiki.py
```

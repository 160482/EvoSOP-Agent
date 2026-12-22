# EvoSOP-Agent 透明调试工作台（前端）

Next.js 15 (App Router) + Tailwind CSS 双栏调试工作台，对接后端 `http://localhost:8000`
（可用 `NEXT_PUBLIC_API_BASE` 覆盖）。

## 启动

```bash
cd frontend && npm install && npm run dev   # http://localhost:3000
# 后端：cd backend && ./.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
```

## 视图

- **顶栏**：上传公告 / SOP（multipart → `/api/docs/upload`，触发 Wiki 编译
  CREATE/UPDATE/SUPERSEDE + 检索重建，弹层显示编译动作与折叠废止条款）。
- **左栏（SSE 对话流）**：
  - POST `/api/chat/stream` 逐帧解析 `routing → tool_call → context_audit → token → guard → answer → done`；
  - token 增量实时渲染（可中途"停止"）；
  - "推理轨迹"折叠面板：Router 决策 / 工具调用 / CitationGuard 裁决逐条展示；
  - 引用角标 `[Wiki:x]` / `[Doc:y]` 渲染为可点击徽章 → 弹层核对原文
    （Wiki → `/api/wiki/{topic_id}`；Doc → `/api/chunks/{chunk_id}` 切片原文 + 条款高亮）；
  - 底部"已解决并沉淀经验"（POST `/api/feedback`），沉淀成功后刷新右栏判例。
- **右栏**：
  - Tab1 命中 Wiki：目录（判例/废止留档计数）+ 词条详情（当前生效规则 / 实战判例 /
    修订历史留档 / Markdown 原文）；
  - Tab2 Token 预算仪表盘：总占用 vs 16,384 上限、四层进度条（Hot 10% / Warm 25% /
    Cold 35% / History 30%，含动态腾挪后实际配额）、观测掩码节省与截断明细。

## 类型门禁与验证

```bash
npm run build   # 类型检查 + 产物构建（exit=0）
```

端到端人工走查（浏览器实测通过）：上传新公告触发 Wiki 覆写 →
两轮排障提问（含守卫修正重试）→ 查看右侧 Token 预算条 → 点击引用角标核对原文 →
沉淀经验验证判例追加与目录刷新。

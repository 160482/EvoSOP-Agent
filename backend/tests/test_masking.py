"""观测掩码单元测试。

- 6 轮含冗长检索结果的对话 -> 早期 4 轮工具原文折叠、最近 2 轮原样；
- 整体 Token 压缩率 > 50%；
- 契约占位符格式、来源 ID 保留、阈值边界、幂等性、纯函数不可变性。
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.context_engine.masking import (
    PLACEHOLDER_RE,
    MaskedItem,
    MaskingReport,
    count_messages_tokens,
    mask_history,
)

VERBOSE_TEMPLATE = (
    "search_rag 检索结果：命中 {n} 个切片。"
    + "".join(
        f"\n[slice_{i}] 《物流履约条款集》第 {i} 节：延迟发货赔付与时效的详细判定细节，"
        "包含买家申请路径、平台代扣流程、申诉凭证要求、历史案例对照与注意事项若干。"
        for i in range(40)
    )
)


def _verbose_tool(seed: int, call_id: str, name: str = "search_rag",
                  source_ids: list[str] | None = None) -> ToolMessage:
    kwargs: dict = {"seed": seed}
    if source_ids:
        kwargs["source_ids"] = source_ids
    return ToolMessage(
        content=VERBOSE_TEMPLATE.format(n=12),
        tool_call_id=call_id,
        name=name,
        additional_kwargs=kwargs,
    )


def _six_turn_dialog(verbose_turns: set[int] | None = None) -> list:
    """6 轮对话：每轮 Human + AIMessage(调用工具) + ToolMessage。

    verbose_turns 指定哪些轮使用冗长工具结果；默认全部冗长（DoD 场景）。
    """
    verbose_turns = verbose_turns if verbose_turns is not None else {1, 2, 3, 4, 5, 6}
    messages: list = []
    for t in range(1, 7):
        messages.append(HumanMessage(content=f"第 {t} 轮问题：请帮我排查延迟发货赔付问题 {t}。"))
        messages.append(AIMessage(
            content="",
            tool_calls=[{"name": "search_rag", "args": {"q": f"赔付 {t}"}, "id": f"call_{t}"}],
        ))
        if t in verbose_turns:
            messages.append(_verbose_tool(t, f"call_{t}", source_ids=[f"sop_logistics_delay#3.{t}", f"doc_{t}#c1"]))
        else:
            messages.append(ToolMessage(content="简短结果", tool_call_id=f"call_{t}", name="search_rag"))
    return messages


class TestDoDScenario:
    def test_six_turns_fold_early_four_keep_last_two(self):
        messages = _six_turn_dialog()
        masked, report = mask_history(messages, mask_turn_distance=2, token_threshold=300)

        tools_masked = [m for m in masked if isinstance(m, ToolMessage) and PLACEHOLDER_RE.match(str(m.content).strip())]
        assert len(tools_masked) == 4, f"应折叠早期 4 轮工具原文，实际 {len(tools_masked)}"

        # 折叠占位符符合契约格式并保留工具名与来源 ID
        first_masked = tools_masked[0]
        text = str(first_masked.content)
        assert PLACEHOLDER_RE.match(text)
        assert "search_rag" in text
        assert "sop_logistics_delay#3.1" in text
        assert "原始长度:" in text

        # 最近 2 轮（第 5、6 轮）工具原文保持原样
        tool_messages = [m for m in masked if isinstance(m, ToolMessage)]
        for msg in tool_messages[-2:]:
            assert not PLACEHOLDER_RE.match(str(msg.content).strip())
            assert "slice_39" in str(msg.content)

    def test_compression_ratio_above_50_percent(self):
        messages = _six_turn_dialog()
        masked, report = mask_history(messages, mask_turn_distance=2, token_threshold=300)
        assert report.masked_count == 4
        assert report.original_tokens > report.masked_tokens
        assert report.compression_ratio > 0.5, (
            f"压缩率应 > 50%，实际 {report.compression_ratio:.2%}"
            f"（原始 {report.original_tokens} / 掩码后 {report.masked_tokens}）"
        )
        assert report.saved_tokens == report.original_tokens - report.masked_tokens

    def test_report_items_metadata(self):
        messages = _six_turn_dialog()
        _, report = mask_history(messages, mask_turn_distance=2, token_threshold=300)
        assert [item.turn for item in report.masked_items] == [1, 2, 3, 4]
        item: MaskedItem = report.masked_items[0]
        assert item.distance_from_latest == 5
        assert item.tool_name == "search_rag"
        assert item.source_ids[:1] == ["sop_logistics_delay#3.1"]
        assert item.original_tokens > 300


class TestBoundaryAndPurity:
    def test_short_tool_results_never_masked(self):
        messages = _six_turn_dialog(verbose_turns=set())
        masked, report = mask_history(messages, mask_turn_distance=2, token_threshold=300)
        assert report.masked_count == 0
        assert report.masked_tokens == report.original_tokens

    def test_pure_function_input_not_mutated(self):
        messages = _six_turn_dialog()
        snapshot = [str(m.content) for m in messages]
        mask_history(messages, mask_turn_distance=2, token_threshold=300)
        assert [str(m.content) for m in messages] == snapshot, "输入列表必须不被修改"

    def test_idempotent_masking(self):
        messages = _six_turn_dialog()
        masked_once, report1 = mask_history(messages, mask_turn_distance=2, token_threshold=300)
        masked_twice, report2 = mask_history(masked_once, mask_turn_distance=2, token_threshold=300)
        assert report2.masked_count == 0
        assert count_messages_tokens(masked_twice) == count_messages_tokens(masked_once)
        assert [str(m.content) for m in masked_twice] == [str(m.content) for m in masked_once]

    def test_distance_config_1_keeps_only_last_turn(self):
        messages = _six_turn_dialog()
        masked, report = mask_history(messages, mask_turn_distance=1, token_threshold=300)
        assert report.masked_count == 5, "mask_turn_distance=1 时应仅保留最近 1 轮"

    def test_empty_history(self):
        masked, report = mask_history([], mask_turn_distance=2, token_threshold=300)
        assert masked == [] and report.masked_count == 0 and report.original_tokens == 0

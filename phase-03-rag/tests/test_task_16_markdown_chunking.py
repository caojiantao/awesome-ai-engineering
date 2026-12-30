from ai_engineering_phase_03.task_16_markdown_chunking import chunk_markdown


def test_preserves_heading_hierarchy_and_raw_offsets() -> None:
    text = (
        "导言\r\n# 账号管理\r\n## 密码重置 ###\r\n用邮箱重置。\r\n"
        "## 绑定设备\r\n首次登录绑定。\r\n# 差旅\r\n及时报销。"
    )
    chunks = chunk_markdown("手册.md", text)
    assert [(chunk.headings, chunk.text) for chunk in chunks] == [
        ((), "导言"),
        (("账号管理", "密码重置"), "用邮箱重置。"),
        (("账号管理", "绑定设备"), "首次登录绑定。"),
        (("差旅",), "及时报销。"),
    ]
    for chunk in chunks:
        assert chunk.source == "手册.md"
        assert text[chunk.start_char : chunk.start_char + len(chunk.text)] == chunk.text


def test_does_not_treat_fenced_code_as_headings() -> None:
    text = "# 示例\n````sh\n# shell 注释\n```\n# 仍是代码\n````\n## 下一节\n正文"
    first, second = chunk_markdown("example.md", text)
    assert first.headings == ("示例",)
    assert "# 仍是代码" in first.text
    assert second.headings == ("示例", "下一节")


def test_splits_long_sections_without_overlapping_into_the_next_section() -> None:
    text = "# 账号\n甲乙丙丁。戊己庚辛。\n# 差旅\n报销。"
    chunks = chunk_markdown("手册.md", text, max_chars=7, overlap_chars=2)
    assert len(chunks) == 3
    assert [chunk.headings for chunk in chunks] == [("账号",), ("账号",), ("差旅",)]
    assert chunks[-1].text == "报销。"
    for chunk in chunks:
        assert len(chunk.text) <= 7
        assert text[chunk.start_char : chunk.start_char + len(chunk.text)] == chunk.text

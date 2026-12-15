"""Unified prompt formatting for SFT, candidate generation, DPO, GRPO, and inference."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = (
    "你是一名严谨的中文学术论文语言润色专家。请对给定待改写段落进行自然化、学者化的句式重构，"
    "消除模板化过渡词（如“综上所述”“值得注意的是”“不仅如此”）和机械对称排比，增强句长与节奏变化。"
    "必须严格忠于原文事实与逻辑，不得增删任何研究结论，严格保留所有专业术语、实验数值、公式及文献引用标记。"
    "如提供前文语境，仅作衔接参考，严禁输出或改写前文语境，只输出改写后的目标段落正文。"
)

PLACEHOLDER_SYSTEM_PROMPT = (
    "你是一名严谨的中文学术论文语言润色专家。请对给定待改写段落进行自然化、学者化的句式重构，"
    "消除模板化过渡词（如“综上所述”“值得注意的是”“不仅如此”）和机械对称排比，增强句长与节奏变化。"
    "输入文本中的 ⟦NUM_0⟧、⟦CITE_1⟧、⟦EQ_2⟧、⟦STAT_3⟧、⟦TERM_4⟧ 等符号是不可更改的数据/引文/公式/术语占位符："
    "必须将所有占位符原封不动、一个不漏地保留在符合汉语语法的位置上，严禁删减、改写符号编号或凭空编造新占位符。"
    "如提供前文语境，仅作衔接参考，严禁输出或改写前文语境，只输出改写后的目标段落正文。"
)


def get_system_prompt(use_placeholders: bool = False) -> str:
    return PLACEHOLDER_SYSTEM_PROMPT if use_placeholders else SYSTEM_PROMPT


def build_user_content(source_para: str, context: str = "") -> str:
    """Build deterministic user message matching SFT, DPO, GRPO, and inference."""
    src = source_para.strip()
    ctx = (context or "").strip()
    if ctx:
        return (
            f"【前文语境（仅作参考，勿改写或复述）】{ctx}\n"
            f"【待改写段落】\n{src}"
        )
    return f"【待改写段落】\n{src}"


def build_messages(
    source_para: str,
    target_para: str | None = None,
    context: str = "",
    system_prompt: str | None = None,
    use_placeholders: bool = False,
) -> list[dict[str, str]]:
    """Construct ChatML-compatible message list."""
    sys_msg = system_prompt if system_prompt is not None else get_system_prompt(use_placeholders=use_placeholders)
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": build_user_content(source_para, context=context)},
    ]
    if target_para is not None:
        messages.append({"role": "assistant", "content": target_para.strip()})
    return messages


def format_dpo_prompt(
    tokenizer: Any,
    source_para: str,
    context: str = "",
    system_prompt: str | None = None,
    use_placeholders: bool = False,
) -> str:
    """Format DPO/GRPO prompt identically to SFT prefix ending right at assistant start."""
    messages = build_messages(
        source_para=source_para,
        target_para=None,
        context=context,
        system_prompt=system_prompt,
        use_placeholders=use_placeholders,
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

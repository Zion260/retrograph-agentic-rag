"""Check the optional OpenAI-compatible LLM connection.

The API key is read from .env; it is never printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI  # noqa: E402

from retrograph.config import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    print(f"mode={settings.mode}")
    print(f"model={settings.llm_model}")
    print(f"base_url={settings.llm_base_url}")
    print(f"api_key={'SET' if settings.llm_api_key.strip() else 'EMPTY'}")

    if not settings.llm_enabled:
        print("\nLLM_API_KEY 为空，当前会继续使用 Demo 模式。")
        print("把 Key 填到 .env 的 LLM_API_KEY= 后面，再运行本脚本。")
        return 1

    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
        timeout=settings.llm_timeout,
        max_tokens=64,
    )
    try:
        response = llm.invoke("只回复四个字：连接成功")
    except Exception as exc:  # noqa: BLE001
        print(f"\n连接失败：{exc.__class__.__name__}: {exc}")
        print("检查 Key、base_url、model、网络和账户余额。")
        return 2

    print("\n模型回复：", response.content)
    print("LLM 连接成功。重启服务后 /api/health 的 mode 会变成 llm。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

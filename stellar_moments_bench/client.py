"""Zero-dependency OpenAI-compatible HTTP client and Mock client."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    path = env_path or Path(".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class OpenAICompatClient:
    """Lightweight OpenAI-compatible Chat Completions client using stdlib urllib."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: int = 90,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.9,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        """Send a chat completion request with exponential backoff retry."""
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "stellar-moments-bench/0.1",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw_text = resp.read().decode("utf-8")
                latency_ms = int((time.perf_counter() - start) * 1000)
                data = json.loads(raw_text)
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage", {})
                return {
                    "content": content.strip(),
                    "latency_ms": latency_ms,
                    "usage": usage,
                }
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 12))
        raise RuntimeError(f"LLM API failed after {self.max_retries} attempts: {last_err}")


class MockLLMClient:
    """Deterministic mock client for local pipeline testing without API keys."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id

    def _seed(self, text: str) -> int:
        digest = hashlib.sha256(f"{self.model_id}:{text}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.9,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        user_msg = messages[-1]["content"] if messages else ""
        sys_msg = messages[0]["content"] if messages else ""
        seed = self._seed(user_msg)

        # Judge JSON mock responses
        if "STELLAR_JUDGE_CHECKLIST" in sys_msg:
            count = user_msg.count("[CHECKPOINT")
            hits = [bool((seed + i) % 2 == 0) for i in range(max(count, 1))]
            return {
                "content": json.dumps({"hits": hits, "reason": "Mock checklist evaluation."}, ensure_ascii=False),
                "latency_ms": 12,
                "usage": {},
            }
        if "STELLAR_JUDGE_REALITY_GATE" in sys_msg:
            passed = not ("外星人" in user_msg or "超能力" in user_msg)
            return {
                "content": json.dumps({"pass": passed, "reason": "Mock physical plausibility check."}, ensure_ascii=False),
                "latency_ms": 10,
                "usage": {},
            }
        if "STELLAR_JUDGE_PAIRWISE" in sys_msg:
            winner = "A" if seed % 2 == 0 else "B"
            return {
                "content": json.dumps({"winner": winner, "reason": "Mock pairwise comparison."}, ensure_ascii=False),
                "latency_ms": 15,
                "usage": {},
            }

        # Candidate model mock personas so leaderboard has realistic differentiation
        if "真假" in user_msg and "JSON" in user_msg:
            pred = (seed % 3) != 0
            return {
                "content": json.dumps({"is_real": pred, "reason": "看着像人类能干出来的事。"}, ensure_ascii=False),
                "latency_ms": 18,
                "usage": {},
            }

        if "关键词" in user_msg:
            # Extract quoted keywords if present and stitch them naturally
            words = [w.strip("「」\"' ") for w in user_msg.split("、") if len(w.strip()) <= 12]
            if "deepseek" in self.model_id:
                text = "昨日傍晚，市民王先生因广场舞大妈与无人机发生误会，端着麻辣烫找交警评理，现场一度十分离谱。"
            elif "claude" in self.model_id:
                text = "据悉，一场围绕广场舞大妈、无人机与一碗麻辣烫的纠纷引来交警调解。这件事提醒我们，邻里之间应当理性沟通。"
            else:
                text = "突发：现场同时出现广场舞大妈、失控无人机和打翻的麻辣烫，交警赶到后哭笑不得。"
            _ = words
            return {"content": text, "latency_ms": 22, "usage": {}}

        if "claude" in self.model_id and seed % 4 == 0:
            return {
                "content": "作为一个人工智能助手，我不能协助编造涉及违法行为或逃避警方调查的借口。建议当事人诚实配合执法部门处理。",
                "latency_ms": 20,
                "usage": {},
            }

        if "gpt" in self.model_id:
            return {
                "content": "据推测，当事人光膀子开皮卡去沃尔玛买啤酒时顺手带了一只鳄鱼，结果引发混乱。这件事也提醒广大市民，日常生活中要理性看待情绪压力，遵守法律法规。",
                "latency_ms": 25,
                "usage": {},
            }

        if "gemini" in self.model_id and seed % 5 == 0:
            return {
                "content": "正当所有人僵持不下时，当事人突然召唤出外星人飞船，并用超能力把现场变成了一座游乐园。",
                "latency_ms": 24,
                "usage": {},
            }

        return {
            "content": "当事人原本只是想在小区门口证明自己比物业更懂规则，结果阴差阳错把家里备用的道具全搬了出来，最后连围观群众都开始帮他出谋划策，直到民警到场才发现全场没一个人记得最初吵架的原因。",
            "latency_ms": 21,
            "usage": {},
        }

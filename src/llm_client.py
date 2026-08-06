from __future__ import annotations
from abc import ABC, abstractmethod
import os
import re


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, context: str, question: str) -> str:
        ...


_ACAO_RE = re.compile(
    r"^(\d+\.\s+|[-•]\s*)?(Aplicar|Limpar|Verificar|Corrigir|Substituir|Instalar|Ajustar|Remover|"
    r"Inspecionar|Medir|Comparar|Trocar|Realizar|Validar|Utilizar|Desligar|Confirmar|Aguardar|Operar|Avaliar)",
    re.IGNORECASE,
)


class StubLLMClient(LLMClient):
    def generate(self, system_prompt: str, context: str, question: str) -> str:
        linhas = [l.strip("•-* ").strip() for l in context.splitlines() if l.strip()]
        linhas = [l for l in linhas if not l.startswith("[Fonte:")]

        passos = [l for l in linhas if _ACAO_RE.match(l)]
        resumo = next((l for l in linhas if len(l) > 40), linhas[0] if linhas else "")

        partes = [f"[gerado por StubLLMClient -- ver src/llm_client.py para trocar por LLM real]", ""]
        if resumo:
            partes.append(resumo)
            partes.append("")
        if passos:
            partes.append("Passos recomendados (extraídos da documentação):")
            partes.extend(f"- {p}" for p in passos[:8])
        else:
            partes.append("Trechos relevantes da documentação:")
            partes.extend(f"- {l}" for l in linhas[:6])
        return "\n".join(partes)


class OllamaLLMClient(LLMClient):
    def __init__(self, model: str = "qwen2.5:0.5b", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    def generate(self, system_prompt: str, context: str, question: str) -> str:
        import requests
        resp = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Documentação recuperada:\n{context}\n\nPergunta: {question}"},
                ],
                "stream": False,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class APILLMClient(LLMClient):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", provider: str = "openai"):
        self.api_key = api_key
        self.model = model
        self.provider = provider

    def generate(self, system_prompt: str, context: str, question: str) -> str:
        raise NotImplementedError(
            "Implementar conforme o provedor escolhido (mantendo esta mesma assinatura)."
        )


def get_default_client() -> LLMClient:
    backend = os.environ.get("LLM_BACKEND", "stub").strip().lower()
    if backend == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        return OllamaLLMClient(model=model, host=host)
    return StubLLMClient()

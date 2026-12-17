"""Adaptador CrewAI para capturar el stop_reason real de Anthropic."""

from pydantic import PrivateAttr

from crewai.llms.providers.anthropic.completion import (
    AnthropicCompletion,
)


class AnthropicConStopReason(AnthropicCompletion):
    """AnthropicCompletion con motivo de finalizacion aislado por instancia."""

    _ultimo_stop_reason: str | None = PrivateAttr(
        default=None
    )
    _ultimo_usage: dict | None = PrivateAttr(
        default=None
    )
    _generaciones: list = PrivateAttr(
        default_factory=list
    )

    @property
    def ultimo_stop_reason(self) -> str | None:
        return self._ultimo_stop_reason

    @property
    def generaciones(self) -> list[dict]:
        return list(self._generaciones)

    def _prepare_completion_params(
        self,
        messages,
        system_message=None,
        tools=None,
        available_functions=None,
    ):
        self._ultimo_stop_reason = None
        self._ultimo_usage = None

        return super()._prepare_completion_params(
            messages,
            system_message,
            tools,
            available_functions,
        )

    def _extract_finish_reason_and_id(self, message):
        motivo, identificador = (
            super()._extract_finish_reason_and_id(
                message
            )
        )

        self._ultimo_stop_reason = motivo
        uso = getattr(message, "usage", None)
        usage_dict = None
        if hasattr(uso, "model_dump"):
            usage_dict = uso.model_dump()
        elif isinstance(uso, dict):
            usage_dict = dict(uso)
        self._ultimo_usage = usage_dict
        self._generaciones.append({
            "stop_reason": motivo,
            "usage": usage_dict,
        })

        return motivo, identificador

"""Adaptador sincrono del revisor CrewAI para Anthropic.

Utiliza la salida JSON Schema moderna sin activar herramientas
de salida estructurada.

Compatible con CrewAI 1.15.52 y Anthropic SDK 2.20.0.
Depende de puntos de extension internos del proveedor.
"""

from crewai.llms.providers.anthropic.completion import (
    AnthropicCompletion,
)

from multiagent.anthropic_crewai import (
    AnthropicConStopReason,
)

from multiagent.settings import Settings

from multiagent.revision import (
    Revision,
    esquema_revision,
    revision_invalida,
    validar_revision,
)


class RevisorAnthropic(AnthropicConStopReason):
    """Proveedor especializado sin herramientas ni streaming."""

    def _prepare_completion_params(
        self,
        messages,
        system_message=None,
        tools=None,
        available_functions=None,
    ):
        self._ultimo_stop_reason = None

        if tools or available_functions:
            raise ValueError(
                "El revisor no admite herramientas."
            )

        if self.response_format is not None:
            raise ValueError(
                "Formato alternativo no permitido."
            )

        params = super()._prepare_completion_params(
            messages,
            system_message,
            tools,
            available_functions,
        )

        if params.get("tools") or params.get("tool_choice"):
            raise ValueError(
                "Herramientas inesperadas en el revisor."
            )

        params["thinking"] = {
            "type": "disabled",
        }

        params["output_config"] = {
            "format": {
                "type": "json_schema",
                "schema": esquema_revision(),
            },
        }

        params["stream"] = False

        return params

    def _handle_completion(
        self,
        params,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ):
        if response_model is not None:
            raise ValueError(
                "Modelo de respuesta alternativo no permitido."
            )

        if (
            available_functions
            or params.get("tools")
            or params.get("tool_choice")
            or params.get("stream")
        ):
            raise ValueError(
                "Configuracion de revision no permitida."
            )

        return super()._handle_completion(
            params,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=None,
        )

    def _extract_finish_reason_and_id(self, message):
        motivo, identificador = (
            super()._extract_finish_reason_and_id(
                message
            )
        )

        self._ultimo_stop_reason = motivo

        return motivo, identificador

    def validar_salida(self, salida: object) -> Revision:
        """Rechaza respuestas incompletas o invalidas."""

        if self.ultimo_stop_reason != "end_turn":
            return revision_invalida()

        return validar_revision(salida)


def crear_revisor(config: Settings) -> RevisorAnthropic:
    """Crea una instancia independiente para cada consulta."""

    return RevisorAnthropic(
        model=config.reviewer_model,
        api_key=config.api_key,
        max_tokens=config.max_tokens_reviewer,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
        thinking={"type": "disabled"},
        stream=False,
    )

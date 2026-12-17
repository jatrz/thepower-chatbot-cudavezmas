"""Adaptadores CrewAI para la capa de negocio compartida."""

from crewai.tools import BaseTool, tool

from multiagent.tienda import Tienda


def crear_herramientas(tienda: Tienda) -> list[BaseTool]:
    """Crea herramientas asociadas a una tienda independiente."""

    @tool("consultar_pedido")
    def consultar_pedido(pedido_id: str) -> str:
        """Consulta producto, estado, transportista y fechas de un pedido."""
        return tienda.consultar_pedido(pedido_id)

    @tool("buscar_faq")
    def buscar_faq(tema: str) -> str:
        """Consulta politicas de envio, devoluciones, garantia y descuentos."""
        return tienda.buscar_faq(tema)

    @tool("abrir_incidencia")
    def abrir_incidencia(pedido_id: str, motivo: str) -> str:
        """Abre una incidencia justificada pendiente de revision humana."""
        return tienda.abrir_incidencia(
            pedido_id,
            motivo,
        )

    herramientas = [
        consultar_pedido,
        buscar_faq,
        abrir_incidencia,
    ]

    for herramienta in herramientas:
        herramienta.cache_function = (
            lambda argumentos, resultado: False
        )

    return herramientas

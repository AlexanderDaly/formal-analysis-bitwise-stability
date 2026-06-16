"""Kalshi market-data ingestion (DESIGN.md S6).

Design rule: network TRANSPORT is separated from message PROCESSING. The pure
pieces (order-book maintenance, YES/NO -> contract normalization, the capture
session that writes the event log, request signing) are unit-tested without any
network. The async WS/REST clients (kalshi_ws, kalshi_rest) are thin lazy-import
wrappers so this package imports cleanly even when websockets/httpx are absent.
"""

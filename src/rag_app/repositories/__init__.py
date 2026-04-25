"""Repository layer for reading deterministic prototype fixtures."""

from .support import (
    CustomerNotFoundError,
    CustomerRepository,
    FixtureLoadError,
    InvoiceNotFoundError,
    InvoiceRepository,
    OrderNotFoundError,
    OrderRepository,
    RepositoryError,
)

__all__ = [
    "CustomerNotFoundError",
    "CustomerRepository",
    "FixtureLoadError",
    "InvoiceNotFoundError",
    "InvoiceRepository",
    "OrderNotFoundError",
    "OrderRepository",
    "RepositoryError",
]

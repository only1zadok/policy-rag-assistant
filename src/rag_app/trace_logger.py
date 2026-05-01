from __future__ import annotations

from pathlib import Path

from src.rag_app.models import TraceRecord


class TraceLogger:
    def __init__(self, output_path: Path | None = None) -> None:
        self._output_path = output_path
        self._records: list[TraceRecord] = []

    @property
    def records(self) -> list[TraceRecord]:
        return list(self._records)

    def append_turn(self, record: TraceRecord) -> TraceRecord:
        self._records.append(record)

        if self._output_path is not None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            with self._output_path.open("a", encoding="utf-8") as trace_file:
                trace_file.write(record.model_dump_json() + "\n")

        return record

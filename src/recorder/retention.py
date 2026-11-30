"""Срок хранения неразмеченных проходов.

До 2026-11-30 проходы не удалялись никогда: каталог событий рос примерно на
2 ГБ в сутки, к 26.11 съел том данных до порога `disk_min_free_gb`, и рекордер
начал отказываться от каждой новой записи. Уведомления кончились молча — их
шлёт только записанный проход.

Удаляется только то, что никому не нужно: проход, который за срок так и не
разметили (`label == "pending"`) и не отобрали в обучение
(`training_target == "excluded"`). Размеченные проходы — материал экзаменов и
обучения, их срок не трогает. В облаке копия живёт своим окном.

Порядок важен: сначала строка базы, потом файлы. Обрыв между ними оставляет
лишний каталог (место, но не вред), а обратный порядок оставил бы в админке
карточку с мёртвым плеером. Условия отбора проверяются повторно в самом
DELETE: владелец мог разметить проход, пока шла выборка.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import ColumnElement, delete, select

from src.common.database import Event, EventPrediction, create_session_factory

LOGGER = logging.getLogger("catdoor.recorder.retention")

# Удаляемое определяется возрастом в сутках — час между проходами уборки не
# меняет ничего, а частый проход зря будит базу.
RETENTION_INTERVAL_SECONDS = 3600.0

# Строк за одну транзакцию: первая уборка после включения сносит тысячи
# проходов, и держать блокировку записи всё это время значит заставить ждать
# запись нового прохода и разметку в админке.
BATCH_SIZE = 200

# Строка «идёт запись» принадлежит живому писателю — её не трогаем, сколько бы
# ей ни было; застрявшие после обрыва питания разбирает старт рекордера.
_IN_PROGRESS_STATUS = "recording"


@dataclass(frozen=True)
class RetentionResult:
    events: int
    freed_bytes: int


def _as_utc(value: datetime) -> datetime:
    # SQLite не хранит пояс: всё, что пишет проект, — UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _expired_conditions(cutoff: datetime) -> tuple[ColumnElement[bool], ...]:
    return (
        Event.label == "pending",
        Event.training_target == "excluded",
        Event.status != _IN_PROGRESS_STATUS,
        Event.created_at < cutoff.replace(tzinfo=None),
    )


def _directory_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _remove_event_directory(events_root: Path, event_id: int) -> int:
    directory = events_root / f"{event_id:08d}"
    if not directory.is_dir():
        return 0
    size = _directory_size(directory)
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        LOGGER.warning("Каталог прохода %s не удалён: %s", event_id, exc)
        return 0
    return size


def expire_unlabelled_events(
    database_path: Path,
    data_dir: Path,
    *,
    max_age_days: int,
    now: datetime | None = None,
) -> RetentionResult:
    """Удалить неразмеченные проходы старше `max_age_days`. Вернуть итог."""
    if max_age_days <= 0:
        return RetentionResult(0, 0)
    moment = _as_utc(now) if now is not None else datetime.now(UTC)
    cutoff = moment - timedelta(days=max_age_days)
    conditions = _expired_conditions(cutoff)
    events_root = data_dir / "events"
    factory = create_session_factory(database_path)
    removed = 0
    freed = 0
    while True:
        with factory() as session:
            candidates = list(
                session.scalars(
                    select(Event.id).where(*conditions).order_by(Event.id).limit(BATCH_SIZE)
                )
            )
            if not candidates:
                break
            deleted = list(
                session.scalars(
                    delete(Event)
                    .where(Event.id.in_(candidates), *conditions)
                    .returning(Event.id)
                )
            )
            # Внешние ключи в соединении не включены, каскад не сработает.
            if deleted:
                session.execute(
                    delete(EventPrediction).where(EventPrediction.event_id.in_(deleted))
                )
            session.commit()
        for event_id in deleted:
            freed += _remove_event_directory(events_root, event_id)
        removed += len(deleted)
        if len(candidates) < BATCH_SIZE:
            break
        if not deleted:
            # Всю пачку разметили между выборкой и удалением — следующая
            # выборка вернула бы её снова. Остальное — в следующий час.
            break
    return RetentionResult(removed, freed)


def run_retention_forever(
    database_path: Path,
    data_dir: Path,
    max_age_days: int,
    *,
    interval_seconds: float = RETENTION_INTERVAL_SECONDS,
) -> None:
    """Тело фонового потока: уборка сразу и затем раз в `interval_seconds`."""
    while True:
        try:
            result = expire_unlabelled_events(
                database_path, data_dir, max_age_days=max_age_days
            )
            if result.events:
                LOGGER.warning(
                    "Срок хранения %d сут.: удалено неразмеченных проходов %d, "
                    "освобождено %.1f ГБ",
                    max_age_days,
                    result.events,
                    result.freed_bytes / 1024**3,
                )
        except Exception:
            LOGGER.exception("Уборка старых проходов не удалась")
        time.sleep(interval_seconds)


def start_retention_worker(database_path: Path, data_dir: Path, max_age_days: int) -> None:
    if max_age_days <= 0:
        return
    threading.Thread(
        target=run_retention_forever,
        args=(database_path, data_dir, max_age_days),
        daemon=True,
        name="catdoor-event-retention",
    ).start()

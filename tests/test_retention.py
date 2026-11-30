from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select

from src.common.database import Event, EventPrediction, create_session_factory
from src.recorder.retention import expire_unlabelled_events

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def _event(
    data_dir: Path,
    *,
    age_days: float,
    label: str = "pending",
    training_target: str = "excluded",
    status: str = "ready",
    cat_name: str | None = None,
) -> int:
    factory = create_session_factory(data_dir / "catdoor.db")
    with factory() as session:
        event = Event(
            created_at=NOW - timedelta(days=age_days),
            status=status,
            duration_seconds=5,
            label=label,
            cat_name=cat_name,
            training_target=training_target,
            trigger_source="automatic",
        )
        session.add(event)
        session.flush()
        event.media_path = f"events/{event.id:08d}/face.mp4"
        session.add(
            EventPrediction(
                event_id=event.id,
                model_version_id=1,
                view="face",
                origin="online",
                decision="known",
                created_at=NOW,
            )
        )
        session.commit()
        event_id = event.id
    directory = data_dir / "events" / f"{event_id:08d}"
    directory.mkdir(parents=True)
    (directory / "face.mp4").write_bytes(b"v" * 1000)
    (directory / "side.mp4").write_bytes(b"v" * 500)
    return event_id


def _remaining(data_dir: Path) -> set[int]:
    factory = create_session_factory(data_dir / "catdoor.db")
    with factory() as session:
        return set(session.scalars(select(Event.id)))


def _expire(data_dir: Path, days: int = 15):  # type: ignore[no-untyped-def]
    return expire_unlabelled_events(
        data_dir / "catdoor.db", data_dir, max_age_days=days, now=NOW
    )


def test_old_unlabelled_pass_goes_with_its_clips_and_predictions(runtime_path: Path) -> None:
    old = _event(runtime_path, age_days=16)
    fresh = _event(runtime_path, age_days=14)

    result = _expire(runtime_path)

    assert result.events == 1
    assert result.freed_bytes == 1500
    assert _remaining(runtime_path) == {fresh}
    assert not (runtime_path / "events" / f"{old:08d}").exists()
    assert (runtime_path / "events" / f"{fresh:08d}").exists()
    factory = create_session_factory(runtime_path / "catdoor.db")
    with factory() as session:
        orphans = session.scalar(
            select(func.count(EventPrediction.id)).where(EventPrediction.event_id == old)
        )
    assert orphans == 0


def test_labelled_and_training_passes_are_kept_forever(runtime_path: Path) -> None:
    """Размеченное — материал экзаменов и обучения, срок его не касается."""
    kept = {
        _event(runtime_path, age_days=100, label="known_cat", cat_name="Яся"),
        _event(runtime_path, age_days=100, label="foreign_cat"),
        _event(runtime_path, age_days=100, label="not_visible"),
        _event(runtime_path, age_days=100, training_target="macbook"),
        _event(runtime_path, age_days=100, status="recording"),
    }

    assert _expire(runtime_path).events == 0
    assert _remaining(runtime_path) == kept


def test_retention_switched_off(runtime_path: Path) -> None:
    old = _event(runtime_path, age_days=400)

    assert _expire(runtime_path, days=0).events == 0
    assert _remaining(runtime_path) == {old}


def test_large_backlog_is_cleared_in_batches(runtime_path: Path) -> None:
    """Первая уборка на узле сносит тысячи проходов — не одной транзакцией."""
    from src.recorder import retention

    for _ in range(7):
        _event(runtime_path, age_days=30)
    original = retention.BATCH_SIZE
    retention.BATCH_SIZE = 3
    try:
        assert _expire(runtime_path).events == 7
    finally:
        retention.BATCH_SIZE = original
    assert _remaining(runtime_path) == set()


def test_missing_directory_does_not_block_the_row(runtime_path: Path) -> None:
    old = _event(runtime_path, age_days=20)
    for item in (runtime_path / "events" / f"{old:08d}").iterdir():
        item.unlink()
    (runtime_path / "events" / f"{old:08d}").rmdir()

    result = _expire(runtime_path)

    assert result.events == 1
    assert result.freed_bytes == 0

from __future__ import annotations

from app.recognition.guided_story import GuidedStory


def test_completes_the_reel_story_in_order() -> None:
    story = GuidedStory()
    sequence = (
        ("hola", "Hola"), ("si", "Sí"), ("1", "1"), ("2", "2"),
        ("3", "3"), ("4", "4"), ("5", "5"), ("gracias", "Gracias"),
    )

    for label, display in sequence:
        update = story.accept(label, display)
        assert update.accepted

    assert story.completed
    assert story.transcript == ("Hola", "Sí", "1", "2", "3", "4", "5", "Gracias")
    assert update.accepted_count == update.total_steps == 8


def test_unexpected_label_does_not_advance() -> None:
    story = GuidedStory()

    update = story.accept("5", "5")

    assert not update.accepted
    assert story.current_step and story.current_step.key == "greeting"
    assert story.accepted_count == 0


def test_no_finishes_the_short_branch() -> None:
    story = GuidedStory()
    story.accept("hola", "Hola")

    update = story.accept("no", "No")

    assert update.completed
    assert story.declined
    assert update.accepted_count == update.total_steps == 2


def test_reset_starts_from_the_greeting() -> None:
    story = GuidedStory()
    story.accept("hola", "Hola")
    story.accept("no", "No")

    story.reset()

    assert not story.completed
    assert story.current_step and story.current_step.key == "greeting"
    assert story.transcript == ()

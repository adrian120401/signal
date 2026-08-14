from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StoryStep:
    key: str
    prompt: str
    hint: str
    accepted_labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StoryUpdate:
    accepted: bool
    completed: bool
    message: str
    accepted_count: int
    total_steps: int
    transcript: tuple[str, ...]


STORY_STEPS = (
    StoryStep("greeting", "Saludá a SIGNAL", "Hacé la seña de Hola", ("hola",)),
    StoryStep("continue", "¿Seguimos?", "Respondé Sí o No", ("si", "no")),
    StoryStep("number_1", "Contá conmigo", "Mostrá el número 1", ("1",)),
    StoryStep("number_2", "Contá conmigo", "Ahora el número 2", ("2",)),
    StoryStep("number_3", "Contá conmigo", "Seguimos con el 3", ("3",)),
    StoryStep("number_4", "Contá conmigo", "Ahora el número 4", ("4",)),
    StoryStep("number_5", "Contá conmigo", "Terminá con el 5", ("5",)),
    StoryStep("farewell", "Despedite", "Cerrá con Gracias", ("gracias",)),
)


class GuidedStory:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._step_index = 0
        self._transcript: list[str] = []
        self._completed = False
        self._declined = False

    @property
    def current_step(self) -> StoryStep | None:
        return None if self._completed else STORY_STEPS[self._step_index]

    @property
    def accepted_count(self) -> int:
        return len(self._transcript)

    @property
    def total_steps(self) -> int:
        return self.accepted_count if self._completed and self._declined else len(STORY_STEPS)

    @property
    def transcript(self) -> tuple[str, ...]:
        return tuple(self._transcript)

    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def declined(self) -> bool:
        return self._declined

    def accept(self, label: str, display: str) -> StoryUpdate:
        step = self.current_step
        if step is None:
            return self._update(False, "La experiencia ya terminó")
        if label not in step.accepted_labels:
            return self._update(False, f"Ahora probá con {step.hint.lower()}")

        self._transcript.append(display.strip())
        if step.key == "continue" and label == "no":
            self._completed = True
            self._declined = True
            return self._update(True, "Está bien. Cuando quieras, volvemos a empezar.")

        self._step_index += 1
        if self._step_index >= len(STORY_STEPS):
            self._completed = True
            return self._update(True, "¡Listo para grabar!")
        return self._update(True, "¡Seña confirmada!")

    def _update(self, accepted: bool, message: str) -> StoryUpdate:
        return StoryUpdate(
            accepted=accepted,
            completed=self._completed,
            message=message,
            accepted_count=self.accepted_count,
            total_steps=self.total_steps,
            transcript=self.transcript,
        )

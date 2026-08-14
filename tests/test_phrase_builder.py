from app.recognition.phrase_builder import PhraseBuilder


def test_phrase_operations() -> None:
    phrase = PhraseBuilder()
    phrase.add(" Hola ")
    phrase.add("gracias")
    assert phrase.text == "Hola gracias"
    assert phrase.remove_last() == "gracias"
    assert phrase.text == "Hola"
    phrase.clear()
    assert phrase.text == ""
    assert phrase.remove_last() is None

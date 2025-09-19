import pyttsx3
import os


def tts(texto: str):
    """Reproduce texto en el host donde corre el bot (blocking)."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 175)
        engine.setProperty('volume', 1.0)
        voices = engine.getProperty('voices')
        # elegir una voz apropiada si existe (intentar español primero)
        selected = None
        for v in voices:
            name = (v.name or '').lower()
            vid = (v.id or '').lower()
            if 'span' in name or 'span' in vid or 'es_' in vid:
                selected = v.id
                break
        if not selected and voices:
            selected = voices[0].id
        if selected:
            engine.setProperty('voice', selected)
        engine.say(texto)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"TTSError: {e}")


def tts_to_file(texto: str, filepath: str) -> str:
    """Guarda el texto como archivo de audio WAV y retorna la ruta.

    Usa pyttsx3.save_to_file para crear un WAV. Devuelve la ruta del fichero si fue creado.
    """
    try:
        # Asegurar directorio
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        engine = pyttsx3.init()
        engine.setProperty('rate', 175)
        engine.setProperty('volume', 1.0)
        voices = engine.getProperty('voices')
        selected = None
        for v in voices:
            name = (v.name or '').lower()
            vid = (v.id or '').lower()
            if 'span' in name or 'span' in vid or 'es_' in vid:
                selected = v.id
                break
        if not selected and voices:
            selected = voices[0].id
        if selected:
            engine.setProperty('voice', selected)
        engine.save_to_file(texto, filepath)
        engine.runAndWait()
        engine.stop()
        return filepath
    except Exception as e:
        print(f"TTSError(save): {e}")
        return None
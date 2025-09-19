import random
import requests

# Generate a random password of given length
def gen_pass(pass_length):
    elements = "+-/*!&$#?=@<>"
    password = ""
    for i in range(pass_length):
        password += random.choice(elements)
    return password

# Get a random duck image URL
def get_duck_image_url():
    url = 'https://random-d.uk/api/random'
    res = requests.get(url)
    data = res.json() 
    return data['url']

# Get weather info for a given city
def get_weather(city):
    base_url = f"https://wttr.in/{city}?format=%C+%t"
    response = requests.get(base_url)

    if response.status_code == 200:
        return response.text.strip()
    else:
        return "Error: No se puedo obtener el clima."
    
def get_fact(language='es', category=None):
    """
    Obtiene un hecho aleatorio con opciones de idioma y categoría.
    Args:
        language (str): Idioma del hecho ('es' para español, 'en' para inglés)
        category (str): Categoría del hecho (None para cualquier categoría)
    """
    # API principal para hechos aleatorios
    if language.lower() == 'es':
        # Para español, usamos la API de uselessfacts con traducción
        url = 'https://uselessfacts.jsph.pl/random.json?language=en'
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                fact = data.get("text")
                # Traducir el hecho al español usando la API de MyMemory
                translate_url = f"https://api.mymemory.translated.net/get?q={fact}&langpair=en|es"
                translate_response = requests.get(translate_url)
                if translate_response.status_code == 200:
                    translated_data = translate_response.json()
                    return translated_data['responseData']['translatedText']
            return "Error: No se pudo obtener el hecho en español"
        except Exception as e:
            return f"Error: {str(e)}"
    else:
        # Para inglés y otros idiomas, usamos la API normal
        url = f'https://uselessfacts.jsph.pl/random.json?language=en'
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                fact = data.get("text")
                
                # Si se especifica una categoría, verificar si el hecho contiene palabras clave
                if category:
                    keywords = {
                        'science': ['scientist', 'research', 'study', 'discovery', 'experiment'],
                        'history': ['history', 'ancient', 'war', 'century', 'year'],
                        'animals': ['animal', 'species', 'wildlife', 'creature', 'pet'],
                        'space': ['space', 'planet', 'star', 'galaxy', 'universe']
                    }
                    
                    if category.lower() in keywords:
                        # Intentar obtener un hecho que coincida con la categoría (máximo 5 intentos)
                        for _ in range(5):
                            if any(keyword in fact.lower() for keyword in keywords[category.lower()]):
                                break
                            response = requests.get(url)
                            if response.status_code == 200:
                                data = response.json()
                                fact = data.get("text")
                
                return fact
            return "Error: No se pudo establecer conexión con el API"
        except Exception as e:
            return f"Error: {str(e)}"
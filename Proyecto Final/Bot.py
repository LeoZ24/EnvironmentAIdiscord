import os
import discord
import random
import requests
from discord.ext import commands
from text_to_speech import tts, tts_to_file
import aiohttp
import asyncio
from PIL import Image
import numpy as np
import tensorflow as tf
from pathlib import Path
import traceback
import io
import datetime
import os

# --- Utilidades internas (integradas desde Bot_Logic) ---
def gen_pass(pass_length: int) -> str:
    """Genera una contraseña segura con símbolos variados."""
    import string
    if pass_length <= 0:
        return ""
    charset = string.ascii_letters + string.digits + "+-/*!&$#?=@<>"
    return ''.join(random.choice(charset) for _ in range(pass_length))

def get_duck_image_url() -> str:
    try:
        url = 'https://random-d.uk/api/random'
        res = requests.get(url, timeout=5)
        data = res.json()
        return data.get('url')
    except Exception:
        return None

def get_weather(city: str) -> str:
    try:
        base_url = f"https://wttr.in/{city}?format=%C+%t"
        response = requests.get(base_url, timeout=6)
        if response.status_code == 200:
            return response.text.strip()
        return "Error: No se pudo obtener el clima."
    except Exception as e:
        return f"Error: {e}"

def get_fact(language='es', category=None) -> str:
    # Versión mejorada y con manejo de errores
    url = 'https://uselessfacts.jsph.pl/random.json?language=en'
    try:
        response = requests.get(url, timeout=6)
        response.raise_for_status()
        data = response.json()
        fact = data.get('text', 'No hay hecho disponible.')

        if language.lower() == 'es':
            # Traducir al español con MyMemory (gratuito, limitada precisión)
            try:
                translate_url = f"https://api.mymemory.translated.net/get?q={requests.utils.requote_uri(fact)}&langpair=en|es"
                tr = requests.get(translate_url, timeout=6)
                tr.raise_for_status()
                translated = tr.json().get('responseData', {}).get('translatedText')
                if translated:
                    return translated
            except Exception:
                pass
        # Filtrado por categoría si aplica (intento simple)
        if category:
            keywords = {
                'science': ['scientist', 'research', 'study', 'discovery', 'experiment'],
                'history': ['history', 'ancient', 'war', 'century', 'year'],
                'animals': ['animal', 'species', 'wildlife', 'creature', 'pet'],
                'space': ['space', 'planet', 'star', 'galaxy', 'universe']
            }
            if category.lower() in keywords:
                for _ in range(5):
                    if any(k in fact.lower() for k in keywords[category.lower()]):
                        break
                    response = requests.get(url, timeout=6)
                    response.raise_for_status()
                    fact = response.json().get('text', fact)

        return fact
    except Exception as e:
        return f"Error al obtener hecho: {e}"

# Consejos y datos ambientales para nuevos comandos
ECO_TIPS = [
    "Reduce el uso de plásticos de un solo uso: usa botellas y bolsas reutilizables.",
    "Ahorra energía apagando luces y desenchufando aparatos que no usas.",
    "Prioriza el transporte activo: camina, usa la bici o el transporte público cuando sea posible.",
    "Planta árboles o participa en reforestaciones locales para compensar CO2.",
    "Recicla correctamente y aprende las normas locales de reciclaje.",
    "Consume menos productos ultra procesados y prioriza alimentos locales para reducir la huella de carbono.",
    "Reduce el desperdicio alimentario planificando las comidas y conservando sobras adecuadamente.",
    "Compra productos con empaques reducidos y opta por reparación en lugar de reemplazo cuando sea posible.",
    "Prefiere productos de segunda mano antes que nuevos: disminuye la demanda de recursos y la huella ambiental.",
    "Instala un temporizador o termostato inteligente para optimizar consumo energético en casa.",
    "Usa bombillas LED de bajo consumo y revisa el aislamiento de tu vivienda para ahorrar energía.",
    "Planta especies nativas: requieren menos agua y ayudan a la fauna local.",
    "Participa en iniciativas comunitarias: limpieza de playas, ríos o parques hacen una gran diferencia.",
    "Apoya productores locales en mercados de cercanía para reducir transporte y emisiones.",
    "Aprende y comparte buenas prácticas de reciclaje con tu comunidad o escuela.",
]

RECYCLING_GUIDE = {
    'plastic': 'Revisa el número del reciclaje; muchos plásticos domésticos sí son reciclables. Lávalos antes de depositarlos.',
    'glass': 'El vidrio se recicla casi siempre: sepáralo por colores si tu localidad lo pide.',
    'paper': 'Papel limpio y seco va al reciclaje; el papel sucio o encerado no.',
    'battery': 'Las baterías no van al contenedor doméstico. Llévalas a puntos limpios o tiendas que las recojan.',
    'electronics': 'Los aparatos electrónicos contienen componentes tóxicos. Llévalos a puntos limpios o tiendas con recogida de RAEE.',
    'organic': 'Los residuos orgánicos son ideales para compostaje doméstico o comunitario. Separa restos de comida y jardín.',
    'textiles': 'Ropa y textiles pueden donarse si están en buen estado; si no, busca puntos de reciclaje textil.',
    'metal': 'Los metales (latas, chatarra) suelen reciclarse fácilmente; enjuaga restos y deposita en contenedores adecuados.',
    'cardboard': 'El cartón se recicla: aplana cajas y retira material contaminante (cintas, restos de comida).'
}


# --- Bot Discord ---
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix='$', intents=intents)

# Variables para carga del modelo
MODEL = None
LABELS = None
MODEL_PATH = Path(__file__).resolve().parent / 'IADoctorhoja' / 'keras_model (1).h5'
LABELS_PATH = Path(__file__).resolve().parent / 'IADoctorhoja' / 'labels.txt'

def load_labels(path: Path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            labels = [line.strip() for line in f if line.strip()]
        return labels
    except Exception:
        return None

def load_model():
    global MODEL, LABELS
    if MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Modelo no encontrado en {MODEL_PATH}")
        try:
            MODEL = tf.keras.models.load_model(str(MODEL_PATH))
        except Exception as e:
            msg = str(e).lower()
            if 'depthwiseconv2d' in msg or 'groups' in msg:
                # Intentar reconstruir el modelo desde su JSON eliminando 'groups' en la configuración
                try:
                    import h5py
                    import json
                    import re

                    with h5py.File(str(MODEL_PATH), 'r') as f:
                        # model_config puede estar en attrs o en el dataset 'model_config'
                        if 'model_config' in f.attrs:
                            raw = f.attrs['model_config']
                        elif 'model_config' in f:
                            raw = f['model_config'][()]
                        else:
                            raise RuntimeError('No se encontró model_config en el HDF5')

                        if isinstance(raw, bytes):
                            raw = raw.decode('utf-8')

                        # eliminar todas las ocurrencias de "groups": <num>,
                        cleaned = re.sub(r'"groups"\s*:\s*\d+\s*,?', '', raw)
                        # intentar cargar JSON
                        model_config = json.loads(cleaned)

                    # Reconstruir el modelo desde JSON
                    MODEL = tf.keras.models.model_from_json(json.dumps(model_config))
                    # Cargar pesos desde el archivo h5
                    MODEL.load_weights(str(MODEL_PATH))
                except Exception as e2:
                    # no exponer traza larga al usuario; devolver mensaje corto
                        # Intentar parchear la clase DepthwiseConv2D y usar custom_objects como último intento
                        try:
                            print('Intentando fallback: parche temporal de DepthwiseConv2D y carga con custom_objects')
                            print('TF version:', getattr(tf, '__version__', 'n/a'))
                            try:
                                import h5py as _h5
                                with _h5.File(str(MODEL_PATH), 'r') as _f:
                                    print('HDF5 root keys:', list(_f.keys()))
                            except Exception as _e_h5:
                                print('No se pudo inspeccionar HDF5:', _e_h5)

                            _orig = tf.keras.layers.DepthwiseConv2D

                            class _DepthwiseCompat(_orig):
                                def __init__(self, *args, **kwargs):
                                    kwargs.pop('groups', None)
                                    super().__init__(*args, **kwargs)

                            tf.keras.layers.DepthwiseConv2D = _DepthwiseCompat
                            try:
                                MODEL = tf.keras.models.load_model(str(MODEL_PATH), compile=False, custom_objects={'DepthwiseConv2D': _DepthwiseCompat})
                                print('Carga con custom_objects exitosa')
                            finally:
                                # restaurar
                                try:
                                    tf.keras.layers.DepthwiseConv2D = _orig
                                except Exception:
                                    pass
                        except Exception as e3:
                            raise RuntimeError(f"Fallo al cargar modelo (limpieza+fallback): {e3}") from e3
            else:
                raise
    if LABELS is None:
        LABELS = load_labels(LABELS_PATH)
    return MODEL, LABELS


async def download_image(url: str, dest: Path):
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise ValueError('No se pudo descargar la imagen')
            data = await resp.read()
            dest.write_bytes(data)
            return dest


async def safe_send(channel, content: str = None, file_bytes: bytes = None, filename: str = 'output.txt'):
    """Envía `content` al canal. Si es demasiado largo lo manda como archivo adjunto.
    Si `file_bytes` está provisto, envía ese archivo en vez del contenido.
    """
    MAX = 1900
    try:
        if file_bytes is not None:
            from discord import File
            await channel.send(file=File(io.BytesIO(file_bytes), filename=filename))
            return

        if content is None:
            await channel.send("(sin contenido)")
            return

        if len(content) > MAX:
            from discord import File
            await channel.send(file=File(io.BytesIO(content.encode('utf-8')), filename=filename))
        else:
            await channel.send(content)
    except Exception as e:
        try:
            await channel.send(f"Error al enviar respuesta: {e}")
        except Exception:
            pass


def preprocess_image(path: Path, target_size=(224, 224)):
    img = Image.open(path).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, 0).astype(np.float32)
    return arr


@bot.command(name='plant_status')
async def plant_status_cmd(ctx):
    """Clasifica la imagen adjunta: viva / muerta / en riesgo usando el modelo entrenado."""
    # chequear adjuntos
    if not ctx.message.attachments:
        await ctx.send('Por favor adjunta una imagen de la planta junto al comando.')
        return

    attachment = ctx.message.attachments[0]
    await ctx.send('Procesando imagen...')

    tmp_dir = Path('/tmp')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_path = tmp_dir / f'plant_{ctx.message.id}.jpg'

    try:
        # descargar y guardar
        await download_image(attachment.url, local_path)
        # cargar modelo
        try:
            model, labels = load_model()
        except Exception as e:
            short = f'Error cargando modelo: {e}'
            await safe_send(ctx, content=short)
            return

        # preprocesar
        img_arr = preprocess_image(local_path, target_size=(224,224))

        # predecir
        preds = model.predict(img_arr)
        if preds.ndim == 2 and preds.shape[0] == 1:
            preds = preds[0]

        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])
        raw_label = labels[top_idx] if labels and top_idx < len(labels) else str(top_idx)

        # Normalizar label: eliminar prefijos numéricos y caracteres no deseados, capitalizar
        import re
        # quitar prefijos tipo '0 ' o '0_'
        cleaned = re.sub(r'^[0-9]+\s*[_\-\s]*', '', raw_label)
        cleaned = cleaned.replace('_', ' ').replace('-', ' ').strip()
        # capitalizar cada palabra
        pretty_label = ' '.join(w.capitalize() for w in cleaned.split())

        # convertir confianza a porcentaje 0-100%
        percent = confidence * 100.0
        percent_text = f"{percent:.2f}%"

        # elegir color según etiqueta (intención simple)
        color = discord.Color.green()
        low_conf_warning = ''
        if percent < 50:
            color = discord.Color.orange()
            low_conf_warning = '\n⚠️ Confianza baja — resultado poco seguro.'
        elif 'muert' in cleaned.lower() or 'dead' in cleaned.lower():
            color = discord.Color.red()

        embed = discord.Embed(title='Resultado de clasificación', color=color)
        embed.add_field(name='Estado', value=f'**{pretty_label}**', inline=False)
        embed.add_field(name='Confianza', value=percent_text, inline=False)
        if low_conf_warning:
            embed.set_footer(text='⚠️ Confianza inferior al 50%')

        await ctx.send(embed=embed)

    except Exception as e:
        short = f'Error procesando la imagen: {e}'
        await safe_send(ctx, content=short)
    finally:
        try:
            if local_path.exists():
                local_path.unlink()
        except Exception:
            pass


@bot.event
async def on_ready():
    print(f'Conectado como {bot.user} - listo para servir comandos ambientales 🌱')


@bot.command(name='fact')
async def fact_cmd(ctx, language: str = 'en', category: str = None):
    """Devuelve un hecho interesante (mejor formato y manejo de errores)."""
    loading = await ctx.send('🔎 Buscando un hecho interesante...')
    if language.lower() not in ('es', 'en'):
        await loading.edit(content="❌ Idioma no válido. Usa 'es' o 'en'.")
        return

    fact_text = get_fact(language, category)
    embed = discord.Embed(title='🎯 ¿Sabías que...?', description=fact_text, color=discord.Color.green())
    footer = f'Idioma: {language.upper()}' + (f' | Categoría: {category.capitalize()}' if category else '')
    embed.set_footer(text=footer)
    await loading.edit(content=None, embed=embed)


@bot.command(name='climate')
async def climate_cmd(ctx, *, city: str):
    """Muestra el clima de una ciudad y reproduce una versión TTS si está disponible."""
    msg = await ctx.send(f'🌤️ Consultando clima para **{city}**...')
    clim = get_weather(city)
    embed = discord.Embed(title=f'Clima — {city}', description=clim, color=discord.Color.blue())
    await msg.edit(content=None, embed=embed)
    # reproducir TTS en servidor local si está configurado
    try:
        tts(clim)
    except Exception:
        # no crítico: seguimos sin TTS
        pass


@bot.command(name='duck')
async def duck_cmd(ctx):
    """Envía una imagen aleatoria de pato para animar el canal."""
    url = get_duck_image_url()
    if not url:
        await ctx.send('🦆 No pude obtener una imagen ahora. Intenta de nuevo más tarde.')
        return
    embed = discord.Embed(title='🦆 Pato aleatorio', color=discord.Color.teal())
    embed.set_image(url=url)
    await ctx.send(embed=embed)


@bot.command(name='eco_tips')
async def eco_tips_cmd(ctx, count: int = 3):
    """Envía varios consejos ecológicos breves (por defecto 3)."""
    count = max(1, min(10, count))
    chosen = random.sample(ECO_TIPS, min(count, len(ECO_TIPS)))
    embed = discord.Embed(title='🌱 Consejos ecológicos', color=discord.Color.green())
    for i, tip in enumerate(chosen, 1):
        embed.add_field(name=f'Tip {i}', value=tip, inline=False)
    embed.set_footer(text='Usa $eco_tip para un consejo aleatorio rápido')
    await ctx.send(embed=embed)


@bot.command(name='upcycle')
async def upcycle_cmd(ctx, *, item: str = None):
    """Sugiere ideas para reutilizar o 'upcycle' un objeto doméstico."""
    suggestions = {
        'jar': 'Convierte frascos en macetas, lámparas, contenedores para especias o portavelas.',
        't-shirt': 'Córtala para hacer trapos, bolsas de tela, o transforma en cojines cosiendo varias entre sí.',
        'pallet': 'Usa palets para hacer muebles de exterior, jardineras verticales o estantes.',
        'plastic bottle': 'Córtala y úsala como regadera, maceta, embudo o contenedor para semillas.',
        'wine bottle': 'Lávalas y conviértelas en vasos, jarrones o luces con guirnaldas LED.',
        'old book': 'Haz arte con páginas, usa la tapa para altillos o convierte en estantería creativa.',
        'tin can': 'Píntalas y conviértelas en organizadores de escritorio o macetas pequeñas.',
        'cd': 'Transforma CDs en mosaicos decorativos o posavasos brillantes.'
    }
    if not item:
        await ctx.send('🛠️ Usa `$upcycle <objeto>` — por ejemplo: `$upcycle jar`')
        return
    key = item.lower()
    resp = suggestions.get(key, f'No tengo una sugerencia específica para "{item}". Piensa en reutilizar, limpiar y transformar antes de tirar.')
    embed = discord.Embed(title='♻️ Upcycle ideas', description=resp, color=discord.Color.teal())
    await ctx.send(embed=embed)



@bot.command(name='donate')
async def donate_cmd(ctx):
    """Ofrece enlaces, organizaciones y acciones prácticas para ayudar al medio ambiente."""
    embed = discord.Embed(title='🤝 Cómo ayudar al medio ambiente', description='Acciones, organizaciones y recursos útiles según tu disponibilidad.', color=discord.Color.blue())

    embed.add_field(name='Donar dinero', value='Plataformas como GlobalGiving, WWF local o fundaciones locales permiten microdonaciones. Busca proyectos con impacto local y transparencia.', inline=False)
    embed.add_field(name='Voluntariado', value='Apúntate a limpiezas de playas/parques, reforestaciones o programas educativos en colegios. Busca grupos en redes locales o en el ayuntamiento.', inline=False)
    embed.add_field(name='Donar cosas', value='Ropa, libros y herramientas se pueden donar a centros comunitarios o bancos de objetos. Revisa si aceptan materiales específicos (no todos aceptan electrónicos).', inline=False)
    embed.add_field(name='Herramientas y apps', value='Apps como iNaturalist (inventario de biodiversidad), Too Good To Go (evitar desperdicio alimentario) o plataformas de mapas para proyectos de reforestación.', inline=False)
    embed.add_field(name='Educación', value='Comparte recursos: documentales, cursos MOOC y talleres locales. Educar a otros multiplica el impacto.', inline=False)

    # Añadir recursos concretos (genéricos) en el pie
    embed.set_footer(text='Busca organizaciones locales para maximizar impacto. Usa $donate_links para obtener enlaces útiles.')
    await ctx.send(embed=embed)


@bot.command(name='donate_links')
async def donate_links_cmd(ctx):
    """Envía enlaces útiles y plataformas para donar/voluntariar (genéricos)."""
    embed = discord.Embed(title='🔗 Enlaces y plataformas útiles', color=discord.Color.dark_blue())
    embed.add_field(name='GlobalGiving', value='https://www.globalgiving.org/ — Plataforma para donar a proyectos verificados.', inline=False)
    embed.add_field(name='WWF', value='https://www.wwf.org/ — Organización internacional de conservación (busca la rama local).', inline=False)
    embed.add_field(name='iNaturalist', value='https://www.inaturalist.org/ — Registra biodiversidad y colabora con científicos.', inline=False)
    embed.add_field(name='Too Good To Go', value='https://toogoodtogo.com/ — Evita desperdicio alimentario comprando excedentes locales.', inline=False)
    embed.add_field(name='Puntos limpios / RAEE', value='Busca en tu municipio "punto limpio" + tu ciudad para reciclaje de electrónicos y voluminosos.', inline=False)
    embed.add_field(name='Quepos, Costa Rica', value='SINAC (sistema nacional de áreas protegidas): https://www.sinac.go.cr/ — Para Manuel Antonio y áreas protegidas locales, contacta a la Municipalidad de Quepos o busca programas de conservación en Manuel Antonio (voluntariado y guías locales).', inline=False)
    embed.add_field(name='Colombia (recursos nacionales)', value='Parques Nacionales Naturales de Colombia: https://www.parquesnacionales.gov.co/ — Para proyectos regionales contacta la Corporación Autónoma Regional (CAR) de tu departamento o busca ONG locales (p. ej. organizaciones de conservación y reforestación).', inline=False)
    embed.set_footer(text='Verifica siempre la legitimidad de organizaciones antes de donar. Contacta a ONGs locales para oportunidades de voluntariado.')
    await ctx.send(embed=embed)


@bot.command(name='password')
async def password_cmd(ctx, length: int = 16):
    """Genera una contraseña segura y bonita."""
    if length < 4 or length > 128:
        await ctx.send('⚠️ Longitud inválida. Elige entre 4 y 128.')
        return
    pwd = gen_pass(length)
    embed = discord.Embed(title='🔐 Contraseña generada', description=f'`{pwd}`', color=discord.Color.dark_gold())
    embed.set_footer(text=f'Longitud: {length}')
    await ctx.send(embed=embed)


@bot.command(name='speak')
async def speak_cmd(ctx, *, text: str):
    """Convierte un texto a voz y lo envía como archivo de audio al canal (WAV)."""
    notice = await ctx.send('🔊 Generando audio...')
    # generar archivo temporal
    safe_name = f'tts_output_{ctx.message.id}.wav'
    out_path = os.path.join('/tmp', safe_name)
    created = None
    try:
        created = tts_to_file(text, out_path)
    except Exception as e:
        created = None
    if created and os.path.exists(created):
        try:
            await ctx.send(file=discord.File(created), content='🔊 Audio generado')
            await notice.delete()
        except Exception:
            await ctx.send('⚠️ No pude subir el audio, pero se generó localmente.')
        finally:
            try:
                os.remove(created)
            except Exception:
                pass
    else:
        await notice.edit(content='⚠️ No pude generar el audio en este entorno.')


@bot.command(name='eco_tip')
async def eco_tip_cmd(ctx):
    """Devuelve un consejo práctico para el medio ambiente."""
    tip = random.choice(ECO_TIPS)
    embed = discord.Embed(title='🌿 Consejo ecológico', description=tip, color=discord.Color.green())
    await ctx.send(embed=embed)


@bot.command(name='recycle')
async def recycle_cmd(ctx, *, item: str = None):
    """Da una guía básica de reciclaje para un tipo de residuo."""
    if not item:
        embed = discord.Embed(title='♻️ Guía rápida de reciclaje', description='Usa `$recycle <tipo>` — ejemplo: `$recycle plastic`', color=discord.Color.blue())
        await ctx.send(embed=embed)
        return
    key = item.lower()
    advice = RECYCLING_GUIDE.get(key, f'No tengo una guía específica para "{item}". Intenta buscar puntos limpios locales o normas municipales de reciclaje.')
    embed = discord.Embed(title=f'♻️ Reciclaje — {item.capitalize()}', description=advice, color=discord.Color.blue())
    await ctx.send(embed=embed)


@bot.command(name='plant_tree')
async def plant_tree_cmd(ctx, *, location: str = None):
    """Sugerencia para plantar árboles / recursos locales."""
    text = '¡Genial que quieras plantar un árbol! Busca organizaciones locales de reforestación o empresas que regalen plantas. Puedes empezar por informarte sobre especies nativas.'
    if location:
        text = f'{text} Para {location}, consulta grupos ambientales locales o ayuntamientos para puntos de plantación.'
    embed = discord.Embed(title='🌳 Plantar un árbol', description=text, color=discord.Color.dark_green())
    await ctx.send(embed=embed)


if __name__ == '__main__':
    
    bot.run("Your Token here")
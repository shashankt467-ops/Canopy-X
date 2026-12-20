"""Gemini REST API synthetic training-case generator for the local Field Lab."""
import hashlib
import json
import math
import os
import re
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from adaption_import import FORMAT, PROMPT, RejectRedirect

CATALOG_PATH = Path(__file__).resolve().parent / 'data' / 'wildlife_catalog.json'
_CATALOG_CACHE = None

def load_wildlife_catalog():
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        try:
            _CATALOG_CACHE = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            _CATALOG_CACHE = []
    return _CATALOG_CACHE

KNOWN_SPECIES = [
    'Agelaius phoeniceus',
    'Anas platyrhynchos',
    'Cardinalis cardinalis',
    'Cyanocitta cristata',
    'Parus major',
    'Turdus merula',
    'Zenaida macroura',
]
HABITATS = ['Meadow', 'Woodland', 'Riverbank', 'Marsh edge', 'Upland scrub']

def match_wildlife_media(species, habitat, status, has_audio, has_image, seed_text):
    catalog = load_wildlife_catalog()
    if not catalog:
        return None
    status = str(status).upper()
    sp_norm = str(species or '').strip().lower()
    hab_norm = str(habitat or '').strip().lower()
    if status == 'NOISE':
        pool = [c for c in catalog if c.get('species') == 'Ambient interference' and c.get('audio_url')]
        if has_image and not has_audio:
            pool = [c for c in catalog if c.get('image_url')]
    elif status == 'KNOWN':
        exact = [c for c in catalog if c.get('species', '').lower() == sp_norm and c.get('image_url') and c.get('audio_url')]
        pool = exact or [c for c in catalog if c.get('species') in KNOWN_SPECIES and c.get('image_url') and c.get('audio_url')]
    else:
        pool = [c for c in catalog if c.get('species') == 'Unidentified signal' and c.get('image_url') and c.get('audio_url')]
        if not pool:
            pool = [c for c in catalog if c.get('image_url') and c.get('audio_url')]
    if not pool:
        return None
    hab_match = [c for c in pool if c.get('habitat', '').lower() == hab_norm]
    if hab_match:
        pool = hab_match
    idx = int.from_bytes(hashlib.sha256(seed_text.encode('utf-8')).digest()[:4], 'big') % len(pool)
    return pool[idx]

DEFAULT_MODEL = 'gemini-3.8-flash'
ALLOWED_MODELS = {
    'gemini-3.8-flash',
    'gemini-3.5-flash-lite',
    'gemini-2.5-flash',
}
FEATURE_KEYS = {'snr_db', 'min_cosine_distance', 'eco_plausibility', 'has_audio', 'has_image'}
CODE_RE = re.compile(r'^\s*\**(KNOWN|UNKNOWN_CANDIDATE|AMBIGUOUS|NOISE)\b', re.I)
MODEL_RE = re.compile(r'^[a-zA-Z0-9._-]{1,80}$')

RESPONSE_SCHEMA = {
    'type': 'ARRAY',
    'items': {
        'type': 'OBJECT',
        'properties': {
            'snr_db': {'type': 'NUMBER', 'nullable': True},
            'min_cosine_distance': {'type': 'NUMBER', 'nullable': True},
            'eco_plausibility': {'type': 'NUMBER', 'nullable': True},
            'has_audio': {'type': 'BOOLEAN'},
            'has_image': {'type': 'BOOLEAN'},
            'species': {'type': 'STRING', 'nullable': True},
            'habitat': {'type': 'STRING', 'nullable': True},
            'hour': {'type': 'INTEGER', 'nullable': True},
            'response': {'type': 'STRING'},
        },
        'required': ['snr_db', 'min_cosine_distance', 'eco_plausibility', 'has_audio', 'has_image', 'response'],
    },
}


def _valid_number(value, low, high):
    if value is None:
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and low <= value <= high


def _normalize_row(row):
    if not isinstance(row, dict):
        return None
    has_audio = row.get('has_audio')
    has_image = row.get('has_image')
    if not isinstance(has_audio, bool) or not isinstance(has_image, bool):
        return None
    if not (has_audio or has_image):
        return None
    snr_db = row.get('snr_db')
    min_dist = row.get('min_cosine_distance')
    eco = row.get('eco_plausibility')
    if not has_audio:
        snr_db = None
    if not (_valid_number(snr_db, -10, 60) and _valid_number(min_dist, 0, 2) and _valid_number(eco, 0, 1)):
        return None
    response = row.get('response')
    if not isinstance(response, str) or not CODE_RE.match(response):
        return None
    response = response.replace('**', '').strip()[:2500]
    status = CODE_RE.match(response).group(1).upper()
    features = {
        'snr_db': round(snr_db, 2) if isinstance(snr_db, (int, float)) else None,
        'min_cosine_distance': round(min_dist, 3) if isinstance(min_dist, (int, float)) else None,
        'eco_plausibility': round(eco, 3) if isinstance(eco, (int, float)) else None,
        'has_audio': has_audio,
        'has_image': has_image,
    }
    raw_sp = row.get('species')
    species = raw_sp.strip()[:80] if isinstance(raw_sp, str) and raw_sp.strip() else None
    raw_hab = row.get('habitat')
    habitat = raw_hab.strip()[:40] if isinstance(raw_hab, str) and raw_hab.strip() else None
    raw_hr = row.get('hour')
    hour = raw_hr if isinstance(raw_hr, int) and not isinstance(raw_hr, bool) and 0 <= raw_hr <= 23 else None
    meta = {'status': status, 'species': species, 'habitat': habitat, 'hour': hour}
    return features, response, meta


def generate_cases(rows=40, prompt=PROMPT, model=DEFAULT_MODEL, key=None):
    key = key or os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
    if not key:
        raise ValueError('Connect your Gemini API key in Field Lab first.')
    if type(rows) is not int or not 1 <= rows <= 200:
        raise ValueError('Choose 1 to 200 examples.')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 3000:
        raise ValueError('Enter a description of up to 3,000 characters.')
    if not isinstance(model, str) or not MODEL_RE.fullmatch(model.strip()):
        raise ValueError('Invalid Gemini model name.')
    model = model.strip()

    instruction = (
        f'Generate exactly {rows} distinct synthetic wildlife observation screening examples.\n'
        f'{prompt.strip()}\n'
        f'{FORMAT}\n'
        f'Also set "habitat" to one of: {", ".join(HABITATS)}, "hour" to an integer 0..23, and '
        f'"species" to one of ({", ".join(KNOWN_SPECIES)}) for KNOWN cases, '
        '"Unidentified signal" for UNKNOWN_CANDIDATE/AMBIGUOUS cases, or "Ambient interference" for NOISE.\n'
        'Return a JSON array where each object contains snr_db, min_cosine_distance, '
        'eco_plausibility, has_audio, has_image, species, habitat, hour, and response.'
    )
    payload = json.dumps({
        'contents': [{'parts': [{'text': instruction}]}],
        'generationConfig': {
            'temperature': 0.8,
            'responseMimeType': 'application/json',
            'responseSchema': RESPONSE_SCHEMA,
        },
    }).encode('utf-8')
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    req = Request(url, data=payload, method='POST', headers={
        'Content-Type': 'application/json',
        'x-goog-api-key': key,
    })
    timeout_sec = min(240, max(90, 45 + rows * 2))
    try:
        with build_opener(RejectRedirect()).open(req, timeout=timeout_sec) as response:
            body = json.loads(response.read(4_000_000))
    except HTTPError as error:
        messages = {
            400: 'Invalid request or model name. Try gemini-3.8-flash or gemini-2.5-flash.',
            401: 'API key rejected. Paste a valid Gemini API key from Google AI Studio.',
            403: 'Access denied. Check whether this key can use the selected Gemini model.',
            404: f'Model "{model}" not found. Try gemini-3.8-flash or gemini-2.5-flash.',
            429: 'Rate limit reached. Wait a moment or reduce the example count.',
        }
        raise ValueError(f'HTTP {error.code} · ' + messages.get(error.code, 'Gemini request failed. Try again later.')) from None
    except TimeoutError:
        raise ValueError(f'Gemini timed out after {timeout_sec}s while generating {rows} examples. Try fewer examples (e.g. 20–40) or gemini-3.5-flash-lite.') from None
    except URLError as error:
        if isinstance(error.reason, TimeoutError) or 'timed out' in str(error.reason).lower():
            raise ValueError(f'Gemini timed out after {timeout_sec}s while generating {rows} examples. Try fewer examples (e.g. 20–40) or gemini-3.5-flash-lite.') from None
        reason = type(error.reason).__name__ if error.reason is not None else 'URLError'
        raise ValueError(f'Could not reach Gemini over HTTPS ({reason}). Check your connection and retry.') from None
    except OSError as error:
        if 'timed out' in str(error).lower():
            raise ValueError(f'Gemini timed out after {timeout_sec}s while generating {rows} examples. Try fewer examples (e.g. 20–40) or gemini-3.5-flash-lite.') from None
        raise ValueError(f'Could not reach Gemini over HTTPS ({type(error).__name__}). Check your connection and retry.') from None
    except (ValueError, UnicodeError):
        raise ValueError('Unexpected Gemini API response.') from None

    try:
        text = body['candidates'][0]['content']['parts'][0]['text']
        raw_items = json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError('Gemini did not return valid JSON cases. Retry with fewer examples.') from None
    if not isinstance(raw_items, list):
        raise ValueError('Gemini returned an unexpected format.')

    dataset_id = 'gemini-' + uuid.uuid4().hex[:12]
    items = []
    seen = set()
    for idx, row in enumerate(raw_items):
        normalized = _normalize_row(row)
        if not normalized:
            continue
        features, resp_text, meta = normalized
        sig = json.dumps(features, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        entry = {'instruction': json.dumps(features), 'response': resp_text}
        ref = match_wildlife_media(
            meta['species'], meta['habitat'], meta['status'],
            features['has_audio'], features['has_image'], f'{dataset_id}:{idx}:{sig}',
        )
        if meta['species'] or (ref and ref.get('species')):
            entry['species'] = meta['species'] or ref['species']
        if meta['habitat'] or (ref and ref.get('habitat')):
            entry['habitat'] = meta['habitat'] or ref['habitat']
        if meta['hour'] is not None:
            entry['hour'] = meta['hour']
        elif ref and isinstance(ref.get('hour'), int):
            entry['hour'] = ref['hour']
        if ref:
            entry['ref_obs_id'] = ref['obs_id']
            entry['sensor'] = ref.get('sensor') or 'S-1'
            entry['media_credit'] = f"{ref.get('origin', 'iNaturalist')} {ref.get('license', 'CC0')}"
            if features['has_image'] and ref.get('image_url'):
                entry['image_url'] = ref['image_url']
            if features['has_audio'] and ref.get('audio_url'):
                entry['audio_url'] = ref['audio_url']
        items.append(entry)

    if not items:
        raise ValueError('Gemini returned no valid labelled cases. Try again.')

    return {
        'id': dataset_id,
        'model': model,
        'cases': items,
        'raw_count': len(raw_items),
        'accepted_count': len(items),
    }

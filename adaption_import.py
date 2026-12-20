"""Adaption Invent and read-only dataset access for the local Field Lab."""
import secrets
import hashlib
from itsdangerous import URLSafeTimedSerializer, BadData
import json
import os
import re
from datetime import datetime
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import URLError, HTTPError

class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


PROMPT = """Create varied synthetic forest wildlife screening examples in English.
Balance KNOWN, UNKNOWN_CANDIDATE, AMBIGUOUS and NOISE equally (10 each for 40 examples).
Cover rare calls, overlapping vocalisations, missing modalities, conflicting evidence,
degraded imagery, environmental interference and distribution shifts. Avoid duplicates."""
FORMAT = """Every prompt must be ONLY a JSON object with exactly these keys:
snr_db (number -10 to 60 or null), min_cosine_distance (number 0 to 2 or null),
eco_plausibility (number 0 to 1 or null), has_audio and has_image (booleans).
At least one modality must be present. If audio is absent, snr_db must be null.
Every completion must start with exactly one code KNOWN, UNKNOWN_CANDIDATE,
AMBIGUOUS or NOISE followed by a short explanation grounded in the prompt and
one verification step. Avoid claiming new species or inventing facts about sites.
Use no markdown fences or headings."""
quotes = URLSafeTimedSerializer(secrets.token_bytes(32))


def _dataset_details(dataset_id, record):
    out = dict(id=dataset_id, status=record.status)
    progress = getattr(record, 'progress', None)
    if progress is not None:
        p = {}
        percent = getattr(progress, 'percent', None)
        processed = getattr(progress, 'processed_rows', None)
        total = getattr(progress, 'total_rows', None)
        if isinstance(percent, (int, float)) and not isinstance(percent, bool):
            p['percent'] = percent
        if isinstance(processed, int) and not isinstance(processed, bool):
            p['processed_rows'] = processed
        if isinstance(total, int) and not isinstance(total, bool):
            p['total_rows'] = total
        if p:
            out['progress'] = p
    error = getattr(record, 'error_data', None)
    if error is not None:
        msg = getattr(error, 'message', None)
        code = getattr(error, 'code', None)
        if isinstance(msg, str) and msg:
            out['error'] = f'{code}: {msg}' if isinstance(code, str) and code else msg
    for field in ('updated_at', 'created_at'):
        value = getattr(record, field, None)
        if isinstance(value, datetime):
            out[field] = value.isoformat()
        elif isinstance(value, str) and value:
            out[field] = value
    return out


def invent(action, data, key=None):
    key = key or os.getenv('ADAPTION_API_KEY')
    if not key:
        raise ValueError('Connect your Adaption account in Field Lab first.')
    account=hashlib.sha256(key.encode()).hexdigest()
    try:
        from adaption import Adaption, APIError
    except ImportError:
        raise ValueError('Install the project requirements to enable Adaption generation.') from None
    try:
        with Adaption(api_key=key, timeout=40, max_retries=0) as client:
            if action == 'status':
                dataset = data.get('id','')
                if not isinstance(dataset,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}',dataset):
                    raise ValueError('Invalid dataset identifier.')
                record = client.datasets.get(dataset)
                return _dataset_details(dataset, record)
            if action == 'estimate':
                prompt=data.get('prompt',PROMPT)
                if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>3000:
                    raise ValueError('Enter a description of up to 3,000 characters.')
                rows = data.get('rows')
                if type(rows) is not int or not 1 <= rows <= 500:
                    raise ValueError('Choose 1 to 500 examples.')
                nonce = secrets.token_hex(16)
            elif action == 'generate':
                try:
                    rows, nonce, prompt, owner = quotes.loads(str(data.get('quote','')),max_age=600)
                    if owner!=account:
                        raise ValueError('Account changed. Request a new estimate.')
                except BadData:
                    raise ValueError('Request a fresh credit estimate.') from None
            else:
                raise ValueError('Unsupported generation action.')
            result = client.datasets.invent(name='Canopy-X wildlife triage',rows=rows,
                dataset_prompt=prompt.strip()+'\n'+FORMAT,training_type='instruction_dataset',estimate=action=='estimate',
                idempotency_key=action+'-'+nonce)
            if action=='estimate':
                return dict(rows=rows,credits=result.estimated_credits,quote=quotes.dumps([rows,nonce,prompt,account]))
            if not result.id:
                raise ValueError('No job ID returned. Check Adaption before starting another job.')
            return dict(id=result.id,status=result.status)
    except APIError as err:
        code=getattr(err,'status_code',None)
        raise ValueError(f'Adaption request failed ({code or "network"}). Check your key, plan and dashboard. Retry with the same estimate if needed.') from None

def list_datasets(key=None):
    key=key or os.getenv('ADAPTION_API_KEY')
    if not key:
        raise ValueError('Run Connect Adaption.cmd and enter the key privately, then use the Field Lab window it opens.')
    req=Request('https://api.prod.adaptionlabs.ai/api/v1/datasets?status=succeeded&limit=50',
                headers={'Authorization':'Bearer '+key})
    try:
        with build_opener(RejectRedirect()).open(req,timeout=20) as response:
            items=json.load(response)['datasets']
        return [dict(id=item['dataset_id'],name=item.get('name') or item['dataset_id'])
                for item in items if item.get('status')=='succeeded']
    except HTTPError as error:
        messages={401:'Key rejected. Paste the complete active API key from Adaption Settings.',
                  403:'Access denied. Check whether this key can list datasets in your workspace.',
                  429:'Rate limit reached. Wait a minute before retrying.'}
        raise ValueError(f'HTTP {error.code} · '+messages.get(error.code,'Adaption could not list datasets. Try again later.')) from None
    except (URLError,TimeoutError,OSError):
        raise ValueError('Could not reach Adaption over HTTPS. Check your connection and retry.') from None
    except (KeyError,TypeError,ValueError,AttributeError):
        raise ValueError('Unexpected Adaption dataset response. Check the API version.') from None


def get_cases(dataset=None,key=None):
    key=key or os.getenv("ADAPTION_API_KEY")
    dataset=dataset or os.getenv("ADAPTION_DATASET_ID","")
    if not key or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}",dataset):
        raise ValueError("To sync, configure ADAPTION_API_KEY and ADAPTION_DATASET_ID on the server. You can also load an exported JSONL file.")
    url=f"https://api.prod.adaptionlabs.ai/api/v1/datasets/{dataset}/download?fileFormat=jsonl"
    req=Request(url,headers={"Authorization":"Bearer "+key,"Accept":"application/octet-stream"})
    try:
        with build_opener(RejectRedirect()).open(req,timeout=20) as response:
            data=response.read(4_000_001)
    except (URLError,TimeoutError):
        raise ValueError("Could not fetch the configured dataset. Check that it is ready and accessible.") from None
    if len(data)>4_000_000:
        raise ValueError("Use a smaller field-review dataset (4 MB maximum).")
    items=[]
    for line in data.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        parsed=json.loads(line)
        if not isinstance(parsed,dict):
            continue
        # Only return the two fields used by the practice screen.
        msgs=parsed.get('messages') or []
        def pick(role,keys):
            text=next((parsed[k] for k in keys if isinstance(parsed.get(k),str) and parsed[k]),None)
            return text or next((m.get('content') for m in msgs if isinstance(m,dict) and m.get('role')==role),None)
        q=pick('user',['enhanced_prompt','instruction','question','prompt','input'])
        a=pick('assistant',['enhanced_completion','response','output','completion','answer'])
        if isinstance(q,str) and isinstance(a,str) and re.match(r'^\s*\**(KNOWN|UNKNOWN_CANDIDATE|AMBIGUOUS|NOISE)\b',a,re.I):
            items.append({"instruction":q[:2500],"response":a[:2500]})
    if not items:
        raise ValueError("No labelled review cases found. Export instruction and response columns.")
    return items

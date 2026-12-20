"""Local SQLite archive for saved imports and append-only expert reviews."""
import hashlib
import io
import json
import re
import sqlite3
import time
import numpy as np
import soundfile as sf
from analysis import distance, reliability, taxon_key
from flask import render_template_string
from datetime import datetime, timezone
from contextlib import contextmanager, closing
from pathlib import Path

from flask import Blueprint, abort, current_app, request, Response

archive = Blueprint("archive", __name__)

@contextmanager
def database():
    path = current_app.config.get("ARCHIVE_PATH", Path(__file__).with_name("canopy.sqlite3"))
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, title TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS media(run INTEGER, idx INTEGER, mime TEXT, bytes BLOB, PRIMARY KEY(run,idx));
            CREATE TABLE IF NOT EXISTS patterns(id INTEGER PRIMARY KEY, scope TEXT, anchor TEXT);
            CREATE TABLE IF NOT EXISTS sightings(pattern INTEGER, identity TEXT, run INTEGER,
                obs TEXT, timestamp TEXT, sensor TEXT, UNIQUE(pattern,identity));
            CREATE INDEX IF NOT EXISTS sightings_identity ON sightings(identity);
            CREATE TABLE IF NOT EXISTS evidence(run INTEGER, obs TEXT, vector TEXT, PRIMARY KEY(run,obs));
            CREATE TABLE IF NOT EXISTS promotions(review_id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS reviews(run INTEGER, obs TEXT, decision TEXT, label TEXT, note TEXT,
                reviewer TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS adaption_datasets(
                id TEXT PRIMARY KEY,
                name TEXT,
                source TEXT,
                status TEXT,
                cases_json TEXT,
                updated INTEGER,
                active INTEGER DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS case_audio(
                dataset_id TEXT,
                case_index INTEGER,
                mime TEXT,
                bytes BLOB,
                peak_freq_hz REAL,
                PRIMARY KEY(dataset_id, case_index)
            );
        """)
        yield db

def save_run(result, files, sample):
    with database() as db:
        title = sample or result['observations'][0]['obs_id']
        key = db.execute("INSERT INTO runs(title) VALUES (?)", (title,)).lastrowid
        result.update(saved_id=key, sample=sample)
        track_patterns(db, key, result['observations'], sample)
        saved = set()
        for row in result['observations']:
            for kind in ('image','audio'):
                idx = row[kind+'_index']
                if idx is None:
                    continue
                row[kind+'_url'] = f'/api/runs/{key}/media/{idx}'
                if idx in saved:
                    continue
                file = files[idx]
                file.stream.seek(0)
                mime = {'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png','.webp':'image/webp',
                        '.wav':'audio/wav','.mp3':'audio/mpeg','.ogg':'audio/ogg','.flac':'audio/flac'}[Path(file.filename).suffix.lower()]
                db.execute("INSERT INTO media VALUES(?,?,?,?)",(key,idx,mime,file.stream.read()))
                saved.add(idx)
        db.execute("UPDATE runs SET payload=? WHERE id=?", (json.dumps(result),key))
        annotate(db, result)
    return result

def descriptor(values):
    return {k:np.asarray(v) if k in ('_a','_v','_tab') else v for k,v in values.items()}


def track_patterns(db, run_id, rows, sample):
    scope = 'v1:sample:' + sample if sample else 'v1:field'
    anchors = [(key,descriptor(json.loads(raw))) for key,raw in
               db.execute("SELECT id,anchor FROM patterns WHERE scope=? ORDER BY id", (scope,))]
    for row in rows:
        inputs = row.pop('tracking_input', None)
        if not inputs:
            continue
        identity, values = inputs
        values.update({k:row[k] for k in ('snr_db','blur_score','is_noisy_audio','is_blurry_image') if k in row})
        previous = db.execute("""SELECT pattern,run,obs FROM sightings JOIN patterns ON patterns.id=sightings.pattern
                                 WHERE identity=? AND scope=?""", (identity,scope)).fetchone()
        if previous:
            row['pattern_id'] = f'CX-{previous[0]:06d}'
            db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?)",
                       (previous[1],previous[2],json.dumps(values)))
            continue
        probe = descriptor(values)
        matches = []
        for key, anchor in anchors:
            gap = distance(probe,anchor)
            if gap is not None and gap <= .14:
                matches.append((gap,key))
        if matches:
            _, key = min(matches)
        else:
            key = db.execute("INSERT INTO patterns(scope,anchor) VALUES(?,?)",
                             (scope,json.dumps(values))).lastrowid
            anchors.append((key,probe))
        row['pattern_id'] = f'CX-{key:06d}'
        db.execute("INSERT INTO sightings VALUES(?,?,?,?,?,?)",
                   (key,identity,run_id,row['obs_id'],row['timestamp'],row['sensor']))
        db.execute("INSERT INTO evidence VALUES(?,?,?)",(run_id,row['obs_id'],json.dumps(values)))


def registry(db):
    groups = {}
    runs = {}
    query = """SELECT s.pattern,s.run,s.obs,p.scope,e.vector,r.decision,r.label,r.reviewer,
                      r.note,r.created,m.review_id
               FROM sightings s JOIN patterns p ON p.id=s.pattern
               LEFT JOIN evidence e ON e.run=s.run AND e.obs=s.obs
               LEFT JOIN reviews r ON r.rowid=(SELECT MAX(rowid) FROM reviews
                   WHERE run=s.run AND obs=s.obs)
               LEFT JOIN promotions m ON m.review_id=r.rowid
               ORDER BY s.pattern,s.timestamp IS NULL,julianday(s.timestamp),s.run,s.obs"""
    for pid,key,obs,scope,raw,decision,label,reviewer,note,created,promoted in db.execute(query):
        if key not in runs:
            payload = json.loads(db.execute("SELECT payload FROM runs WHERE id=?",(key,)).fetchone()[0])
            runs[key] = {row['obs_id']:row for row in payload['observations']}
        row = runs[key][obs]
        group = groups.setdefault(pid,dict(id=f'CX-{pid:06d}',scope=scope,events=[]))
        quality = []
        if row['has_audio'] or row.get('peak_freq_hz'):
            quality.append(reliability(row,'audio'))
        if row['has_image']:
            quality.append(reliability(row,'image'))
        group['events'].append(dict(run=key,obs=obs,decision=decision,label=label,reviewer=reviewer,
            note=note,created=created,reference=bool(promoted),vector=descriptor(json.loads(raw)) if raw else None,
            quality=sum(quality)/max(1,len(quality)),before=row['status'],score=row.get('confidence'),
            novelty=row.get('novelty_margin'),timestamp=row.get('timestamp'),sensor=row.get('sensor'),
            site=row.get('site'),reason=row.get('field_brief'),peak=row.get('peak_freq_hz')))
    for group in groups.values():
        assess(group)
    return sorted(groups.values(),key=lambda g:-g['priority'])


def assess(group):
    events = group['events']
    refs = [e for e in events if e['reference']]
    labels = {taxon_key(e['label']) for e in refs}
    group['references'] = len(refs)
    group['sensors'] = len({e['sensor'] for e in events if e['sensor']})
    group['imports'] = len({e['run'] for e in events})
    group['quality'] = round(sum(e['quality'] for e in events)/len(events),3)
    group['novelty'] = round(sum(min(1,e['novelty'] or 0) for e in events)/len(events),3)
    group['priority'] = round(35*group['novelty'] + 25*group['quality'] +
                              25*min(len(events)/5,1) + 15*min(group['sensors']/3,1))
    for event in events:
        event.update(after=event['before'],suggestion=None,gap=None,source=None)
        if event['reference']:
            event.update(after='EXPERT_REFERENCE',suggestion=event['label'])
        elif event['decision']:
            event['after']=event['decision']
            event['suggestion']=event['label'] or None
        elif len(labels)>1:
            event['after']='CONFLICT'
        elif refs and event['vector']:
            matches=[]
            for ref in refs:
                gap=distance(event['vector'],ref['vector'])
                if gap is not None:
                    matches.append((gap,ref))
            if matches:
                gap,ref=min(matches,key=lambda pair:pair[0])
                event.update(gap=round(gap,5),source=f"#{ref['run']} / {ref['obs']}")
                if gap < .09:
                    event.update(after='PROVISIONAL_MATCH',suggestion=ref['label'])
        elif len(events)>1 and event['before']=='AMBIGUOUS' and not refs:
            event['after']='RECURRING_CANDIDATE'
    for event in events:
        event['can_learn']=bool(event.pop('vector'))
    group['matches']=sum(e['after']=='PROVISIONAL_MATCH' for e in events)
    group['action']=('Resolve conflicting expert labels before assigning further matches.' if len(labels)>1 else
                     'Verify suggested identities against independent evidence.' if refs else
                     'Check for device interference at another sensor.' if group['sensors']<2 else
                     'Compare independent recordings and images with local references.')


def annotate(db,result):
    rows={row['obs_id']:row for row in result['observations'] if row.get('pattern_id')}
    if not rows:
        return
    for group in registry(db):
        for event in group['events']:
            if event['run']==result['saved_id'] and event['obs'] in rows:
                rows[event['obs']]['assessment']=event


def registry_comparison(groups):
    """Summarize before-vs-after state across all tracked registry observations."""
    events = [e for g in groups for e in g['events']]
    before_counts = {}
    after_counts = {}
    retained_known = 0
    prior_known = 0
    prior_unknown = 0
    resolved_unknown = 0
    conflicts = 0
    promoted_refs = 0
    provisional = 0
    retained_states = {'KNOWN', 'EXPERT_REFERENCE', 'Confirmed', 'PROVISIONAL_MATCH'}
    resolved_states = {'EXPERT_REFERENCE', 'PROVISIONAL_MATCH', 'RECURRING_CANDIDATE', 'Confirmed', 'Corrected'}
    for e in events:
        b = e['before']
        a = e['after']
        before_counts[b] = before_counts.get(b, 0) + 1
        after_counts[a] = after_counts.get(a, 0) + 1
        if a == 'CONFLICT':
            conflicts += 1
        if e['reference']:
            promoted_refs += 1
        if a == 'PROVISIONAL_MATCH':
            provisional += 1
        if b == 'KNOWN':
            prior_known += 1
            if a in retained_states:
                retained_known += 1
        elif b in ('UNKNOWN_CANDIDATE', 'AMBIGUOUS'):
            prior_unknown += 1
            if a in resolved_states:
                resolved_unknown += 1
    return {
        'total_observations': len(events),
        'prior_known_total': prior_known,
        'prior_known_retained': retained_known,
        'prior_known_retention': round(retained_known / prior_known, 4) if prior_known else None,
        'prior_unknown_total': prior_unknown,
        'prior_unknown_resolved': resolved_unknown,
        'conflicts': conflicts,
        'promoted_references': promoted_refs,
        'provisional_matches': provisional,
        'before_counts': before_counts,
        'after_counts': after_counts,
    }


@archive.get('/api/registry')
def signature_registry():
    with database() as db:
        db.execute('BEGIN')
        groups=registry(db)
        return {'groups':groups,'comparison':registry_comparison(groups)}


@archive.get('/api/registry/report')
def investigation_report():
    with database() as db:
        db.execute('BEGIN')
        groups=registry(db)
        comparison=registry_comparison(groups)
    html=render_template_string(REPORT,groups=groups,comparison=comparison,now=datetime.now(timezone.utc).isoformat())
    headers={}
    if request.args.get('view') != '1':
        headers['Content-Disposition']='attachment; filename="Canopy-investigation.html"'
    return Response(html,mimetype='text/html',headers=headers)


REPORT = """<!doctype html><meta charset="utf-8"><title>Canopy-X investigation</title>
<style>body{max-width:960px;margin:2.5em auto;padding:0 1em;font:16px/1.5 system-ui;color:#153b32}
article{border-top:1px solid #bcd8c9;padding:1em;break-inside:avoid;overflow-wrap:anywhere}
h2{background:#def4e8;padding:.5em;border-radius:6px}
.toolbar{display:flex;gap:.6em;margin:1em 0;flex-wrap:wrap}
.toolbar a,.toolbar button{border:1px solid #153b32;background:#f4fbf7;color:#153b32;padding:.45em .9em;border-radius:6px;text-decoration:none;font:inherit;cursor:pointer}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:.75em;margin:1em 0}
.stat{border:1px solid #bcd8c9;border-radius:8px;padding:.7em .9em;background:#f6fbf8}
.stat b{display:block;font-size:1.3em}
table{width:100%;border-collapse:collapse;margin:.8em 0}th,td{border:1px solid #bcd8c9;padding:.45em .6em;text-align:left}
@media print{.toolbar{display:none}body{margin:0;max-width:none}}</style>
<h1>Canopy-X scientific investigation</h1><p>{{now}} · {{groups|length}} potential signatures</p>
<div class="toolbar"><button onclick="window.print()">Print / Save PDF</button><a href="/api/registry/report" download>Download HTML</a></div>
<p>Priority out of 100 weights novelty 35%, signal quality 25%, recurrence 25% (five observations)
and sensor spread 15% (three sensors). Scores are heuristic. Repeated interference can mimic biological recurrence.
Expert labels apply to their reviewed observations. Other matches require cosine distance below 0.09 within
the signature and agreement among active reference labels. Changes measure reassignment, not accuracy.</p>
{% if comparison.total_observations %}
<h2>Before vs after incremental learning</h2>
<div class="stats">
<div class="stat">Prior known retention<b>{% if comparison.prior_known_retention is not none %}{{(comparison.prior_known_retention*100)|round|int}}% ({{comparison.prior_known_retained}}/{{comparison.prior_known_total}}){% else %}—{% endif %}</b></div>
<div class="stat">Unknown/ambiguous progressed<b>{{comparison.prior_unknown_resolved}}/{{comparison.prior_unknown_total}}</b></div>
<div class="stat">Promoted references<b>{{comparison.promoted_references}}</b></div>
<div class="stat">Provisional matches<b>{{comparison.provisional_matches}}</b></div>
<div class="stat">Active conflicts<b>{{comparison.conflicts}}</b></div>
</div>
<table><thead><tr><th>Stage</th><th>Counts</th></tr></thead><tbody>
<tr><th>Before reassessment</th><td>{% for k,v in comparison.before_counts.items() %}{{k}}: {{v}}{% if not loop.last %} · {% endif %}{% endfor %}</td></tr>
<tr><th>After reassessment</th><td>{% for k,v in comparison.after_counts.items() %}{{k}}: {{v}}{% if not loop.last %} · {% endif %}{% endfor %}</td></tr>
</tbody></table>
{% endif %}
{% for g in groups %}<h2>{{g.id}} · {{g.scope}} · Priority {{g.priority}}</h2>
<p>{{g.events|length}} distinct observations · {{g.imports}} imports · {{g.sensors}} sensors ·
Quality {{g.quality}} · Novelty {{g.novelty}} · {{g.references}} references · {{g.matches}} provisional matches</p>
<strong>{{g.action}}</strong>
{% for e in g.events %}<article><b>Import {{e.run}} / {{e.obs}}</b> · {{e.timestamp or 'Undated'}} ·
{{e.site or 'Site unavailable'}} · {{e.sensor or 'Sensor unavailable'}}
<p>{{e.before}} → {{e.after}} {{e.suggestion or ''}} · Original decision score {{e.score}} ·
Peak {{e.peak or 'unavailable'}} Hz · Quality {{e.quality|round(2)}}</p>{{e.reason}}
{% if e.source %}<p>Reference {{e.source}} · distance {{e.gap}}</p>{% endif %}
{% if e.decision %}<p>{{e.reviewer}} · {{e.created}} UTC · {{e.decision}} · {{e.note}}</p>{% endif %}
{% if not e.can_learn %}<p>Legacy record without a stored descriptor.</p>{% endif %}</article>{% endfor %}
{% else %}<p>No saved signatures yet.</p>{% endfor %}"""


@archive.get('/api/discoveries')
def discoveries():
    with database() as db:
        db.row_factory = sqlite3.Row
        records = db.execute("""
            SELECT pattern, run, obs, timestamp, sensor, runs.title, patterns.scope
            FROM sightings JOIN runs ON runs.id=run JOIN patterns ON patterns.id=pattern
            WHERE pattern IN (SELECT pattern FROM sightings GROUP BY pattern HAVING COUNT(DISTINCT run)>1)
            ORDER BY pattern, timestamp IS NULL, julianday(timestamp), run, obs""")
        groups = {}
        for record in records:
            item = dict(record)
            key = f"CX-{item.pop('pattern'):06d}"
            groups.setdefault(key, []).append(item)
        return {'patterns':groups}


@archive.get('/api/runs')
def list_runs():
    with database() as db:
        return {'runs':[dict(id=k,title=t) for k,t in db.execute("SELECT id,title FROM runs ORDER BY id DESC")]}

@archive.get('/api/runs/<int:key>')
def load_run(key):
    with database() as db:
        row = db.execute("SELECT payload FROM runs WHERE id=?", (key,)).fetchone()
        if not row:
            abort(404)
        result = json.loads(row[0])
        annotate(db,result)
        records = {r['obs_id']:r for r in result['observations']}
        db.row_factory = sqlite3.Row
        for review in db.execute("SELECT * FROM reviews WHERE run=? ORDER BY rowid", (key,)):
            records[review['obs']].setdefault('reviews',[]).append(dict(review))
        return result

@archive.get('/api/runs/<int:key>/media/<int:idx>')
def media(key,idx):
    with database() as db:
        row = db.execute("SELECT mime,bytes FROM media WHERE run=? AND idx=?", (key,idx)).fetchone()
        if not row:
            abort(404)
        return Response(row[1], mimetype=row[0], headers={'X-Content-Type-Options':'nosniff'})

@archive.post('/api/runs/<int:key>/reviews')
def review(key):
    data = request.get_json()
    fields = ['obs','decision','label','note','reviewer']
    if not isinstance(data,dict) or any(not isinstance(data.get(k),str) or len(data[k])>2000 for k in fields):
        abort(400)
    obs,decision,label,note,reviewer = [data[k].strip() for k in fields]
    if decision not in ('Confirmed','Corrected','Dismissed','Unresolved') or not reviewer or (decision=='Corrected' and not label):
        abort(400)
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        payload = db.execute("SELECT payload FROM runs WHERE id=?", (key,)).fetchone()
        if not payload or not any(r['obs_id']==obs for r in json.loads(payload[0])['observations']):
            abort(404)
        learn = data.get('learn') is True
        if learn and (decision not in ('Confirmed','Corrected') or not taxon_key(label) or
                      not db.execute('SELECT 1 FROM evidence WHERE run=? AND obs=?',(key,obs)).fetchone()):
            abort(400)
        db.row_factory = sqlite3.Row
        cursor = db.execute("INSERT INTO reviews(run,obs,decision,label,note,reviewer) VALUES(?,?,?,?,?,?)",
                            (key,obs,decision,label,note,reviewer))
        if learn:
            db.execute('INSERT INTO promotions VALUES(?)',(cursor.lastrowid,))
        return dict(db.execute("SELECT * FROM reviews WHERE rowid=?", (cursor.lastrowid,)).fetchone())


DATASET_ID_RE = re.compile(r'^[a-zA-Z0-9_-]{1,128}$')
VALID_CODES = {'KNOWN', 'UNKNOWN_CANDIDATE', 'AMBIGUOUS', 'NOISE'}
VALID_CASE_SOURCES = {'Adaption Labs', 'Imported JSONL', 'Gemini'}


def _now_ms():
    return int(time.time() * 1000)


def _safe_media_url(value):
    if isinstance(value, str) and value.startswith('media/') and '..' not in value and '\\' not in value:
        return value[:240]
    return None


def _copy_case_meta(src, dst):
    if not isinstance(src, dict):
        return dst
    for k, limit in (('species', 80), ('habitat', 40), ('ref_obs_id', 64), ('sensor', 40), ('media_credit', 80)):
        v = src.get(k)
        if isinstance(v, str) and v.strip():
            dst[k] = v.strip()[:limit]
    hr = src.get('hour')
    if isinstance(hr, int) and not isinstance(hr, bool) and 0 <= hr <= 23:
        dst['hour'] = hr
    for k in ('image_url', 'audio_url'):
        u = _safe_media_url(src.get(k))
        if u:
            dst[k] = u
    return dst


def decode_case_items(items):
    parsed = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q, r = item.get('instruction'), item.get('response')
        if not isinstance(q, str) or not isinstance(r, str):
            continue
        match = re.match(r'^\s*(KNOWN|UNKNOWN_CANDIDATE|AMBIGUOUS|NOISE)\b[ .:\-\u2013\u2014]*([\s\S]*)', r.replace('**', ''), re.I)
        if q and match:
            entry = {'question': q[:2500], 'status': match.group(1).upper(), 'explanation': match.group(2)[:2500]}
            parsed.append(_copy_case_meta(item, entry))
    return parsed


def _clean_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Provide at least one labelled case.')
    cleaned = []
    for item in cases:
        if not isinstance(item, dict):
            continue
        q, s, e = item.get('question'), item.get('status'), item.get('explanation', '')
        if isinstance(q, str) and q and isinstance(s, str) and s.upper() in VALID_CODES and isinstance(e, str):
            entry = {'question': q[:2500], 'status': s.upper(), 'explanation': e[:2500]}
            cleaned.append(_copy_case_meta(item, entry))
    if not cleaned:
        raise ValueError('No valid labelled cases found.')
    raw = json.dumps(cleaned)
    if len(raw.encode('utf-8')) > 4_000_000:
        raise ValueError('Training dataset exceeds the 4 MB limit.')
    return cleaned, raw


def save_adaption_job(dataset_id, status=None, name=None, source='Adaption Labs'):
    if not isinstance(dataset_id, str) or not DATASET_ID_RE.fullmatch(dataset_id):
        raise ValueError('Invalid dataset identifier.')
    now = _now_ms()
    with database() as db:
        db.execute("""
            INSERT INTO adaption_datasets(id, name, source, status, cases_json, updated, active)
            VALUES(?, ?, ?, ?, NULL, ?, 0)
            ON CONFLICT(id) DO UPDATE SET
                name = COALESCE(excluded.name, adaption_datasets.name),
                source = excluded.source,
                status = COALESCE(excluded.status, adaption_datasets.status),
                updated = excluded.updated
        """, (dataset_id, name, source, status, now))
    return {'id': dataset_id, 'status': status, 'name': name, 'source': source, 'updated': now}


def synthesize_case_audio(dataset_id, case_index, case):
    """Deterministically synthesize a unique 3s WAV matching a case's numeric parameters."""
    sr = 22050
    dur = 3.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    seed = int.from_bytes(hashlib.sha256(f"{dataset_id}:{case_index}".encode()).digest()[:4], 'big')
    rng = np.random.default_rng(seed)

    feats = {}
    try:
        parsed = json.loads(case.get('question', ''))
        if isinstance(parsed, dict):
            feats = parsed
    except (TypeError, ValueError):
        pass

    status = str(case.get('status', 'UNKNOWN_CANDIDATE')).upper()
    snr_db = feats.get('snr_db')
    if not isinstance(snr_db, (int, float)) or not np.isfinite(snr_db):
        snr_db = {'KNOWN': 20.0, 'UNKNOWN_CANDIDATE': 15.0, 'AMBIGUOUS': 12.0, 'NOISE': 2.0}.get(status, 12.0)
    snr_db = float(np.clip(snr_db, -10.0, 45.0))
    dist = feats.get('min_cosine_distance')
    if not isinstance(dist, (int, float)) or not np.isfinite(dist):
        dist = 0.25 if status == 'UNKNOWN_CANDIDATE' else 0.05
    dist = float(np.clip(dist, 0.0, 1.5))

    # Build softly shaped forest ambience noise (low-pass filtered white noise).
    raw_noise = rng.normal(0.0, 1.0, n)
    kernel = np.hanning(15)
    kernel /= kernel.sum()
    noise = np.convolve(raw_noise, kernel, mode='same')
    noise /= max(1e-6, np.sqrt(np.mean(noise ** 2)))

    # Build distinct bioacoustic signal profile per status and case seed.
    signal = np.zeros(n, dtype=np.float64)
    if status == 'KNOWN':
        base_f = float(rng.uniform(1100.0, 2600.0))
        peak_freq_hz = base_f
        for pulse in range(rng.integers(2, 4)):
            start = 0.25 + pulse * rng.uniform(0.65, 0.9)
            if start + 0.35 >= dur:
                break
            local = t - start
            mask = (local >= 0) & (local <= 0.42)
            env = np.zeros(n)
            env[mask] = np.sin(np.pi * local[mask] / 0.42) ** 1.4
            sweep = base_f + 160.0 * np.sin(2 * np.pi * 3.5 * np.maximum(local, 0))
            phase = 2 * np.pi * np.cumsum(sweep) / sr
            signal += env * (np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase))
    elif status == 'UNKNOWN_CANDIDATE':
        # Unfamiliar FM contour shifted higher with novelty distance.
        base_f = float(np.clip(2200.0 + dist * 2400.0 + rng.uniform(-300.0, 600.0), 1800.0, 6800.0))
        peak_freq_hz = base_f
        n_notes = int(rng.integers(3, 6))
        for pulse in range(n_notes):
            start = 0.2 + pulse * (2.4 / n_notes)
            width = float(rng.uniform(0.18, 0.32))
            local = t - start
            mask = (local >= 0) & (local <= width)
            env = np.zeros(n)
            env[mask] = np.sin(np.pi * local[mask] / width)
            rate = float(rng.uniform(900.0, 2400.0)) * (1 if pulse % 2 == 0 else -0.7)
            inst_f = np.clip(base_f + rate * np.maximum(local, 0) + 220.0 * np.sin(2 * np.pi * 14.0 * np.maximum(local, 0)), 400.0, 9000.0)
            phase = 2 * np.pi * np.cumsum(inst_f) / sr
            signal += env * (np.sin(phase) + 0.45 * np.sin(1.5 * phase))
    elif status == 'AMBIGUOUS':
        # Two competing overlapping bands.
        f1 = float(rng.uniform(900.0, 1800.0))
        f2 = float(rng.uniform(2400.0, 3900.0))
        peak_freq_hz = f1 if rng.random() < 0.5 else f2
        env1 = 0.5 * (1 + np.sin(2 * np.pi * 1.4 * t + rng.uniform(0, 6.28)))
        env2 = 0.5 * (1 + np.sin(2 * np.pi * 2.1 * t + rng.uniform(0, 6.28)))
        signal = env1 * np.sin(2 * np.pi * f1 * t) + 0.85 * env2 * np.sin(2 * np.pi * f2 * t)
    else:
        # NOISE: faint hum / wind rumble with short crackle bursts.
        hum_f = float(rng.uniform(120.0, 420.0))
        peak_freq_hz = hum_f
        signal = 0.35 * np.sin(2 * np.pi * hum_f * t)
        for _ in range(int(rng.integers(2, 6))):
            idx = int(rng.integers(0, n - 400))
            signal[idx:idx + 400] += rng.normal(0, 0.8, 400) * np.hanning(400)

    sig_rms = np.sqrt(np.mean(signal ** 2))
    if sig_rms < 1e-6:
        sig_rms = 1.0
    signal /= sig_rms

    # Mix signal and noise to match the target SNR (in dB).
    snr_linear = 10.0 ** (snr_db / 20.0)
    mix = signal * snr_linear + noise
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak * 0.82).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, mix, sr, format='WAV', subtype='PCM_16')
    return buf.getvalue(), round(float(peak_freq_hz), 1)


def _clear_case_audio(db, dataset_id):
    db.execute('DELETE FROM case_audio WHERE dataset_id=?', (dataset_id,))


@archive.get('/api/adaption/saved/<dataset_id>/audio/<int:case_index>')
def get_case_audio(dataset_id, case_index):
    if not DATASET_ID_RE.fullmatch(dataset_id) or case_index < 0:
        abort(404)
    with database() as db:
        cached = db.execute(
            'SELECT mime, bytes, peak_freq_hz FROM case_audio WHERE dataset_id=? AND case_index=?',
            (dataset_id, case_index),
        ).fetchone()
        if cached:
            return Response(cached[1], mimetype=cached[0], headers={
                'X-Content-Type-Options': 'nosniff',
                'X-Peak-Freq-Hz': str(cached[2]),
                'Cache-Control': 'private, max-age=3600',
            })
        row = db.execute(
            'SELECT cases_json FROM adaption_datasets WHERE id=? AND cases_json IS NOT NULL',
            (dataset_id,),
        ).fetchone()
        if not row:
            abort(404)
        cases = json.loads(row[0])
        if case_index >= len(cases):
            abort(404)
        case = cases[case_index]
        try:
            feats = json.loads(case.get('question', ''))
        except (TypeError, ValueError):
            feats = {}
        if not isinstance(feats, dict) or not feats.get('has_audio'):
            abort(404)
        wav_bytes, peak_freq = synthesize_case_audio(dataset_id, case_index, case)
        db.execute(
            'INSERT OR REPLACE INTO case_audio(dataset_id, case_index, mime, bytes, peak_freq_hz) VALUES(?,?,?,?,?)',
            (dataset_id, case_index, 'audio/wav', wav_bytes, peak_freq),
        )
    return Response(wav_bytes, mimetype='audio/wav', headers={
        'X-Content-Type-Options': 'nosniff',
        'X-Peak-Freq-Hz': str(peak_freq),
        'Cache-Control': 'private, max-age=3600',
    })


def save_adaption_cases(dataset_id, name, source, cases):
    if source not in VALID_CASE_SOURCES:
        raise ValueError('Unsupported case source.')
    if not isinstance(dataset_id, str) or not DATASET_ID_RE.fullmatch(dataset_id):
        raise ValueError('Invalid dataset identifier.')
    if not isinstance(name, str) or not name.strip():
        name = dataset_id
    name = name.strip()[:200]
    cleaned, raw = _clean_cases(cases)
    now = _now_ms()
    with database() as db:
        db.execute('UPDATE adaption_datasets SET active=0 WHERE active=1')
        _clear_case_audio(db, dataset_id)
        db.execute("""
            INSERT INTO adaption_datasets(id, name, source, status, cases_json, updated, active)
            VALUES(?, ?, ?, 'succeeded', ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                source = excluded.source,
                status = 'succeeded',
                cases_json = excluded.cases_json,
                updated = excluded.updated,
                active = 1
        """, (dataset_id, name, source, raw, now))
    return {'id': dataset_id, 'name': name, 'source': source, 'time': now, 'cases': cleaned}


def load_adaption_state():
    with database() as db:
        db.row_factory = sqlite3.Row
        job_row = db.execute("""
            SELECT id, name, source, status, updated
            FROM adaption_datasets
            WHERE source='Adaption Labs'
            ORDER BY updated DESC, rowid DESC
            LIMIT 1
        """).fetchone()
        active_row = db.execute("""
            SELECT id, name, source, cases_json, updated
            FROM adaption_datasets
            WHERE active=1 AND cases_json IS NOT NULL
            ORDER BY updated DESC, rowid DESC
            LIMIT 1
        """).fetchone()
    latest_job = dict(job_row) if job_row else None
    active = None
    if active_row:
        active = {
            'id': active_row['id'],
            'name': active_row['name'] or active_row['id'],
            'source': active_row['source'],
            'time': active_row['updated'],
            'cases': json.loads(active_row['cases_json']),
        }
    return {'latest_job': latest_job, 'active': active}


@archive.get('/api/adaption/saved')
def get_saved_adaption():
    return load_adaption_state()


@archive.get('/api/adaption/saved/list')
def list_saved_adaption():
    include_cases = request.args.get('include_cases') == '1'
    with database() as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT id, name, source, status, cases_json, updated, active
            FROM adaption_datasets
            WHERE cases_json IS NOT NULL
            ORDER BY updated DESC, rowid DESC
        """).fetchall()
    datasets = []
    for row in rows:
        try:
            parsed_cases = json.loads(row['cases_json'])
        except (TypeError, ValueError):
            parsed_cases = []
        if not isinstance(parsed_cases, list) or not parsed_cases:
            continue
        item = {
            'id': row['id'],
            'name': row['name'] or row['id'],
            'source': row['source'] or 'Adaption Labs',
            'status': row['status'] or 'succeeded',
            'count': len(parsed_cases),
            'active': bool(row['active']),
            'updated': row['updated'],
        }
        if include_cases:
            item['cases'] = parsed_cases
        datasets.append(item)
    return {'datasets': datasets}


@archive.post('/api/adaption/saved/activate')
def activate_saved_adaption():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400)
    dataset_id = data.get('id', '')
    if not isinstance(dataset_id, str) or not DATASET_ID_RE.fullmatch(dataset_id):
        return {'error': 'Invalid dataset identifier.'}, 400
    with database() as db:
        db.row_factory = sqlite3.Row
        row = db.execute("""
            SELECT id, name, source, cases_json, updated
            FROM adaption_datasets
            WHERE id=? AND cases_json IS NOT NULL
        """, (dataset_id,)).fetchone()
        if not row:
            return {'error': 'Completed dataset not found in canopy.sqlite3.'}, 404
        db.execute('UPDATE adaption_datasets SET active=0 WHERE active=1')
        db.execute('UPDATE adaption_datasets SET active=1 WHERE id=?', (dataset_id,))
    return {
        'ok': True,
        'active': {
            'id': row['id'],
            'name': row['name'] or row['id'],
            'source': row['source'] or 'Adaption Labs',
            'time': row['updated'],
            'cases': json.loads(row['cases_json']),
        },
    }


@archive.post('/api/adaption/saved')
def put_saved_adaption():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400)
    source = data.get('source')
    name = data.get('name', '')
    dataset_id = data.get('id')
    if not dataset_id:
        dataset_id = 'local-jsonl' if source == 'Imported JSONL' else 'configured-dataset'
    try:
        saved = save_adaption_cases(dataset_id, name, source, data.get('cases'))
    except ValueError as err:
        return {'error': str(err)}, 400
    return {'ok': True, 'active': saved}


@archive.post('/api/adaption/saved/job')
def put_saved_adaption_job():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400)
    status = data.get('status')
    if status is not None and (not isinstance(status, str) or len(status) > 64):
        return {'error': 'Invalid job status.'}, 400
    try:
        saved = save_adaption_job(data.get('id', ''), status=status)
    except ValueError as err:
        return {'error': str(err)}, 400
    return {'ok': True, 'latest_job': saved}


@archive.post('/api/adaption/saved/clear')
def clear_saved_adaption():
    with database() as db:
        db.execute('UPDATE adaption_datasets SET active=0 WHERE active=1')
    return {'ok': True}

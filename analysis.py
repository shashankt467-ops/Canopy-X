"""Field screening with BirdNET, SSD, MobileNet, local references and masked feature prediction."""
from datetime import datetime
import csv
import hashlib
import io
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
from PIL import Image, ImageOps
import soundfile as sf

MODELS = Path(__file__).resolve().parent / 'models'
AUDIO={'.mp3','.flac','.ogg','.wav'}
IMAGE={'.jpg','.png','.webp','.jpeg'}
BACKGROUND={'Engine','Noise','Siren','Human non-vocal','Human vocal','Human whistle','Environmental','Gun'}
COCO=dict(enumerate('bird cat dog horse sheep cow elephant bear zebra giraffe'.split(),16))
BIRDS=(MODELS/'bird-labels.txt').read_text(encoding='utf8').splitlines()
IMAGES=(MODELS/'imagenet.txt').read_text(encoding='utf8').splitlines()
assert len(BIRDS)==6522 and len(IMAGES)==1000

@lru_cache(None)
def network(name):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    return ort.InferenceSession(str(MODELS/(name+'.onnx')),opts,providers=['CPUExecutionProvider'])

def predict(name,x):
    net=network(name)
    return net.run(None,{net.get_inputs()[0].name:x})

def unit(v):
    return v/max(1e-9,np.linalg.norm(v))

def num(x,lo=-1e6,hi=1e6):
    try:
        v=float(x)
        return v if lo<=v<=hi else None
    except (ValueError,TypeError):
        return None

def decode_audio(stream,r):
    with sf.SoundFile(stream) as f:
        if not 3000<=f.samplerate<=192000 or f.channels>8:
            raise ValueError("Unsupported channel count or sample rate")
        rate=f.samplerate
        x=f.read(frames=30*rate,dtype='float32',always_2d=True).mean(axis=1)
        if f.frames>30*rate:
            r['hints'].append('Audio trimmed to the first 30 seconds.')
    if len(x)<.08*rate or not np.isfinite(x).all():
        raise ValueError("Audio is too short or invalid")
    x=np.clip(x-x.mean(),-1,1)
    r['duration_sec']=round(len(x)/rate,3)
    g=np.gcd(rate,48000)
    x=signal.resample_poly(x,48000//g,rate//g)
    return x


def separate_calls(stream):
    """Follow two simultaneous spectral peaks and reconstruct complementary WAVs."""
    x=decode_audio(stream,{'hints':[]})
    freq,t,spectrum=signal.stft(x,48000,nperseg=2048,noverlap=1536)
    magnitude=np.abs(spectrum)
    tracks=[]
    floor=max(.0001,float(magnitude.max())*.025)
    for index,frame in enumerate(magnitude.T):
        peaks=signal.find_peaks(frame[:513],distance=13,height=max(floor,frame.max()*.25),
                                prominence=max(floor,frame.max()*.12))[0]
        peaks=peaks[peaks>=3]
        if len(peaks)>=2 and np.median(frame[:513]) < frame[peaks].max()*.08:
            lo,hi=sorted(peaks[np.argsort(frame[peaks])[-2:]])
            tracks.append((index,lo,hi))
    if len(tracks)<max(4,.05*len(t)):
        raise ValueError('No sustained pair of distinct frequency peaks found.')
    indices,low,high=np.asarray(tracks).T
    boundary=np.interp(np.arange(len(t)),indices,(low+high)/2)
    boundary=ndimage.median_filter(boundary,size=5)
    mask=np.clip(.5+(boundary[None,:]-np.arange(len(freq))[:,None])/6,0,1).astype('float32')
    _,lower=signal.istft(spectrum*mask,48000,nperseg=2048,noverlap=1536)
    lower=lower[:len(x)]
    buffer=io.BytesIO()
    sf.write(buffer,np.column_stack([lower,x-lower]),48000,format='WAV',subtype='PCM_16')
    return buffer.getvalue(),round(float(np.median(freq[low]))),round(float(np.median(freq[high]))),len(indices)/len(t)


def aud_features(stream,r):
    x=decode_audio(stream,r)
    freq,t,power=signal.spectrogram(x,48000,nperseg=2048,noverlap=1024)
    power=power[:513].astype(float)
    power[:3]=0
    avg=power.mean(axis=1)
    peak=float(freq[avg.argmax()])
    # Spectral contrast is an SNR proxy for unknown field noise.
    contrast=10*np.log10((np.percentile(power.max(axis=0),85)+1e-15)/(np.median(power)+1e-15))
    flatness=np.exp(np.mean(np.log(avg[3:]+1e-14)))/(avg[3:].mean()+1e-14)
    r.update(peak_freq_hz=round(peak,1),snr_db=round(float(contrast),2),has_audio=True)
    r['hints'].append(f"Spectral SNR proxy {contrast:.1f} dB. Flatness {flatness:.2f}.")
    # Track separated, simultaneous peaks, including possible harmonics.
    peaks=0
    for frame in power.T[::3]:
        inds=signal.find_peaks(frame,distance=13,height=max(frame.max()*.10,1e-11))[0]
        peaks+=int(len(inds)>=2)
    if peaks>=max(2,len(t)*.05):
        r['hints'].append('Simultaneous frequency bands. Check for overlapping calls or harmonics.')
    silent=np.max(abs(x))<.0003
    frames=np.pad(x,(0,(-len(x))%144000)).reshape(-1,144000)
    logits=predict('bird',frames.astype('float32'))[0]
    scores=1/(1+np.exp(-np.clip(logits,-45,45)))
    top=scores.max(axis=0)
    labels=[]
    background=0
    for i in top.argsort()[::-1][:5]:
        if top[i]<.12:
            break
        species,common=BIRDS[i].split('_',1)
        secs=3*int(scores[:,i].argmax())
        r.setdefault('detections',[]).append(dict(label=common,start=secs,end=min(secs+3,r['duration_sec'])))
        r['hints'].append(f'BirdNET · {common} ({species}) · {top[i]:.0%} · {secs} s')
        if species in BACKGROUND:
            background=max(background,float(top[i]))
        else:
            labels.append((common,float(top[i])))
    if np.any((scores>=.4).sum(axis=1)>1):
        r['hints'].append('Multiple high-scoring sounds in one 3-second window.')
    r['_audio']=labels
    r['is_noisy_audio']=bool(silent or (flatness>.68 and not labels) or background>.55 or (contrast<12 and not labels))
    bands=np.array_split(avg[1:],64)
    r['_a']=unit(np.array([np.sum(b) for b in bands])**.37)
    return r

def vision_features(stream,r):
    with Image.open(stream) as im:
        if im.width*im.height>30_000_000 or min(im.size)<12:
            raise ValueError("Image outside size limits")
        im=ImageOps.exif_transpose(im).convert('RGB')
    grey=np.asarray(im.convert('L').resize((200,200)),dtype=float)
    blur=float(ndimage.laplace(grey).var())
    r.update(has_image=True,blur_score=round(blur,1),is_blurry_image=bool(blur<35 or grey.std()<8))
    boxes,classes,scores,_=predict('detector',np.asarray(im.resize((400,400)),dtype=np.uint8)[None])
    crops=[im]
    for b,cls,p in zip(boxes[0],classes[0],scores[0]):
        if p<.38 or int(cls) not in COCO or len(crops)>5:
            continue
        y,x,v,u=np.clip(b,0,1).tolist()
        if min((v-y)*im.height,(u-x)*im.width)<10:
            continue
        r['boxes'].append(dict(name=COCO[int(cls)],coords=[y,x,v,u],score=float(p)))
        crops.append(im.crop((x*im.width,y*im.height,u*im.width,v*im.height)))
    if r['boxes']:
        r['hints'].append("SSD animal regions · "+", ".join(f"{b['name']} {b['score']:.0%}" for b in r['boxes']))
    arr=np.stack([np.asarray(ImageOps.pad(c,(224,224),color=(117,116,110))) for c in crops])
    x=(arr/255-[.485,.456,.406])/[.229,.224,.225]
    logits=predict('vision',x.transpose(0,3,1,2).astype('float32'))[0]
    weights=np.exp(logits-logits.max(axis=1,keepdims=True))
    probs=weights/weights.sum(axis=1,keepdims=True)
    r['_v']=unit(logits[0]-logits[0].mean())
    seen=set()
    for j,p in enumerate(probs):
        i=int(p.argmax())
        if i<398 and p[i]>.10 and i not in seen:
            seen.add(i)
            r['_vision'].append((IMAGES[i],float(p[i])))
            view='frame' if not j else f'region {j}'
            r['hints'].append(f'MobileNetV2 · {view} · {IMAGES[i]} · {p[i]:.0%}')
    r['_vision'].sort(key=lambda v:-v[1])
    r['hints'].append(f'Image edge variance {blur:.0f}.'+(' Low detail or blur.' if r['is_blurry_image'] else ''))

def clean_key(x):
    return re.sub(r'[\W_]+',' ',str(x or '').lower()).strip()

def taxon_key(label):
    key = clean_key(label)
    return SPECIES_IDS.get(key, key)


# Use the scientific names shipped with BirdNET as stable local identifiers.
SPECIES_IDS = {}
COMMON_NAMES = {}
for entry in BIRDS:
    scientific, common = entry.split('_', 1)
    scientific = clean_key(scientific)
    SPECIES_IDS[scientific] = scientific
    SPECIES_IDS[clean_key(common)] = scientific
    COMMON_NAMES[scientific] = clean_key(common)

# Broad visual labels only establish compatibility with a more specific call.
BROAD_LABELS = set("hornbill bulbul jay magpie chickadee vulture owl eagle duck "
                   "penguin pelican gull parrot finch robin kite heron crane".split())


def broad_match(broad, specific):
    key = taxon_key(specific)
    common = COMMON_NAMES.get(key, clean_key(specific))
    group = clean_key(broad)
    if group == 'bird':
        # Use only explicitly identified bird groups here: the model also labels other taxa.
        return bool(common) and common.split()[-1] in BROAD_LABELS
    return group in BROAD_LABELS and common.endswith(' ' + group)


def compatible(a, b):
    return taxon_key(a) == taxon_key(b) or broad_match(a, b) or broad_match(b, a)


def records(files,notes, field_eval=False):
    media={}
    groups={}
    manifest=[]
    digests={}
    for i,f in enumerate(files):
        filename=Path(f.filename.replace('\\','/')).name.lower()
        ext=Path(filename).suffix
        if ext=='.csv':
            raw=f.stream.read(2_000_001)
            if len(raw)>2_000_000:
                raise ValueError("Use a smaller CSV (2 MB maximum).")
            text=raw.decode('utf-8-sig')
            try:
                dialect=csv.Sniffer().sniff(text[:3000],delimiters=',;\t')
            except csv.Error:
                dialect='excel'
            for row in csv.DictReader(io.StringIO(text),dialect=dialect):
                mapped={clean_key(k).replace(' ','_'):str(v or '').strip()[:250] for k,v in row.items() if k}
                aliases = {'record_id':'obs_id','site_name':'site','station_id':'sensor',
                           'recorded_at':'timestamp','audio_filename':'audio','image_filename':'image',
                           'peak_frequency_hz':'peak_freq_hz','ground_truth':'truth'}
                for source,target in aliases.items():
                    if mapped.get(source) and not mapped.get(target):
                        mapped[target]=mapped[source]
                manifest.append(mapped)
            continue
        if ext not in AUDIO|IMAGE:
            notes.append(f'Unsupported file skipped · {filename}')
            continue
        if filename in media:
            raise ValueError(f'Duplicate filename {filename}. Rename one before importing.')
        media[filename]=i
        digests[i]=hashlib.sha256(f.stream.read()).digest()
        f.stream.seek(0)
        key='audio' if ext in AUDIO else 'image'
        stem=Path(filename).stem
        if key in groups.get(stem,{}):
            stem=filename
        groups.setdefault(stem,{})[key]=filename
    used=set()
    pairs=[]
    for row in manifest:
        obs=row.get('obs_id') or row.get('id') or row.get('observation_id')
        related=groups.get((obs or '').lower(),{})
        ids=[]
        for key in ['audio','image']:
            filename=row.get(key) or row.get(key+'_file') or row.get(key+'_path') or related.get(key) or ''
            name=Path(filename.replace('\\','/')).name.lower()
            idx=media.get(name)
            if filename and (idx is None or Path(name).suffix not in (AUDIO if key=='audio' else IMAGE)):
                notes.append(f'{obs or "Row"} · {key} not matched · {name}')
                idx=None
            ids.append(idx)
            if idx is not None:
                used.add(idx)
        pairs.append((obs,row,*ids))
    for stem,group in groups.items():
        ids=[media.get(group.get(k)) for k in ['audio','image']]
        ids=[i if i not in used else None for i in ids]
        if any(i is not None for i in ids):
            pairs.append((stem,{},*ids))
    if not 1<=len(pairs)<=100:
        raise ValueError('Select 1–100 records. Use a CSV with headers or supported media files.')
    unique={}
    seen={}
    media_sites = {}
    for n,(obs,m,a,v) in enumerate(pairs):
        obs=obs or f'REC_{n+1:03}'
        site = (m.get('site') or m.get('site_id') or '').strip().casefold()
        if field_eval:
            if not site:
                raise ValueError(f'{obs}: field evaluation requires site on every row.')
            for index in (a,v):
                if index is not None and media_sites.setdefault(digests[index], site) != site:
                    raise ValueError('Identical media assigned to different sites. Check the site manifest.')
        label=clean_key(m.get('reference_label') or m.get('species') or m.get('label'))
        if label in {'na','unknown','unlabelled','unlabeled','none','null','n a','nan'}:
            label=''
        signature=(digests.get(a),digests.get(v)) if a is not None or v is not None else tuple(sorted(m.items()))
        prior=unique.get(signature)
        if prior is not None:
            if taxon_key(prior['_ref']) != taxon_key(label):
                prior['_ref']=''
                prior['_conflict']=True
                notes.append(f'{obs} · conflicting annotations, reference excluded.')
            notes.append(f'{obs} · duplicate record omitted.')
            continue
        if obs.lower() in seen:
            notes.append(f'{obs} · repeated ID given a unique suffix.')
            while obs.lower() in seen:
                obs+='-2'
        seen[obs.lower()]=True
        timestamp = None
        raw_time = m.get('timestamp') or m.get('time') or ''
        if re.match(r'^\d{4}-\d{2}-\d{2}[T ]', raw_time):
            try:
                timestamp = datetime.fromisoformat(raw_time.replace('Z', '+00:00')).isoformat()
            except ValueError:
                notes.append(f'{obs} · invalid observation timestamp: {raw_time}')
        elif raw_time and not re.fullmatch(r'\d{1,2}:\d{2}(:\d{2})?', raw_time):
            notes.append(f'{obs} · use an ISO date and time for discovery tracking.')
        hour=num(m.get('hour'),0,23)
        if hour is None:
            match=re.search(r'(?:^|[T ])([01]?\d|2[0-3]):[0-5]\d',m.get('timestamp','') or m.get('time',''))
            hour=int(match[1]) if match else None
        r=dict(obs_id=obs,site=site,timestamp=timestamp,hour=int(hour) if hour is not None else None,sensor=m.get('sensor') or m.get('sensor_id'),
               habitat=clean_key(m.get('habitat')) or None,truth=m.get('truth',''),audio_index=a,image_index=v,
               has_audio=False,has_image=False,peak_freq_hz=num(m.get('peak_freq_hz'),1,24000),
               snr_db=num(m.get('snr_db'),-100,150),boxes=[],hints=[],is_noisy_audio=False,is_blurry_image=False,
               cluster_id=None,eco_plausibility=None,nearest_known_label=None,_ref=label,_audio=[],_vision=[],
               _a=None,_v=None,_tab=None,_conflict=False,_indices=(a,v))
        identity = signature if a is not None or v is not None else (
            obs, timestamp, r['hour'], r['sensor'], r['habitat'], r['peak_freq_hz'], r['snr_db'])
        r['_identity'] = hashlib.sha256(repr(identity).encode()).hexdigest()
        unique[signature]=r
    return list(unique.values())

def masked_features(rows,key,apply_to=()):
    """Learn a regularized linear denoising autoencoder from the batch, without labels."""
    src=[r for r in rows if r[key] is not None]
    if len(src)<4:
        return False
    x=np.stack([r[key] for r in src])
    rng=np.random.default_rng(16)
    target=np.tile(x,(3,1))
    damaged=target*(rng.random(target.shape)>.22)
    # Solve in the smaller space to bound memory on big descriptor vectors.
    d,n=damaged.shape
    targets = src + [r for r in apply_to if r[key] is not None]
    inputs = np.stack([r[key] for r in targets])
    if d<n:
        decoded=inputs@damaged.T@np.linalg.solve(damaged@damaged.T+.16*np.eye(d),target)
    else:
        decoded=inputs@np.linalg.solve(damaged.T@damaged+.16*np.eye(n),damaged.T@target)
    for row,orig,latent in zip(targets,inputs,decoded):
        row[key]=unit(np.r_[orig,.65*unit(latent)])
    return True

def distance(a,b):
    parts = distance_parts(a, b)
    total = sum(weight for _, weight in parts.values())
    return sum(value * weight for value, weight in parts.values()) / total if total else None


def reliability(row, modality):
    if modality == 'audio':
        if row['is_noisy_audio']:
            return 0.
        measure, scale = row.get('snr_db'), 24.
    else:
        if row['is_blurry_image']:
            return 0.
        measure, scale = row.get('blur_score'), 100.
    return float(np.clip(measure / scale, .5, 1.)) if measure is not None else .75


def distance_parts(a, b):
    parts = {}
    for modality, keys in [('audio', ('_a', '_tab')), ('image', ('_v',))]:
        weight = min(reliability(a, modality), reliability(b, modality))
        shared = [max(0., 1. - float(a[key] @ b[key])) for key in keys
                  if a.get(key) is not None and b.get(key) is not None]
        if shared and weight:
            parts[modality] = (float(np.mean(shared)), weight)
    return parts


def ecology(row,refs):
    terms=[]
    if row['habitat']:
        sites={s['habitat'] for s in refs if s['habitat']}
        if sites:
            terms.append(float(row['habitat'] in sites))
    if row['hour'] is not None:
        hours=[s['hour'] for s in refs if s['hour'] is not None]
        if hours:
            gap=min(abs((row['hour']-h+12)%24-12) for h in hours)
            terms.append(1-gap/12)
    return round(float(np.mean(terms)),3) if terms else None

def classify(r,rows):
    has_features=r.get('_tab') is not None or r['has_audio'] or r['has_image'] or r['is_noisy_audio']
    clean_audio=(r.get('_tab') is not None or r['has_audio']) and not r['is_noisy_audio']
    clean_image=r['has_image'] and not r['is_blurry_image']
    usable=int(clean_audio)+int(clean_image)
    r['_quality']=usable/max(1,int(r.get('_tab') is not None or r['has_audio'])+int(r['has_image']))
    references=[o for o in rows if o is not r and o['_ref'] and not o['_conflict'] and not any(
        u is not None and u==v for u,v in zip(o['_indices'],r['_indices']))]
    candidates=[]
    if clean_audio and r['_audio']:
        label, score = r['_audio'][0]
        candidates.append((label, score * reliability(r, 'audio'), 'BirdNET'))
    if clean_image and r['_vision']:
        label, score = r['_vision'][0]
        candidates.append((label, score * reliability(r, 'image'), 'MobileNetV2'))
    distances={}
    nearest_rows={}
    for ref in references:
        d=distance(r,ref)
        if d is not None:
            key = taxon_key(ref['_ref'])
            if d < distances.get(key,2):
                distances[key]=d
                nearest_rows[key]=ref
    closest=sorted(distances.items(),key=lambda item:item[1])
    near=closest[0][1] if closest else None
    r['min_cosine_distance']=None if near is None else round(near,4)
    if closest:
        key = closest[0][0]
        ref = nearest_rows[key]
        name = ref['_ref']
        r["reference_id"] = ref['obs_id']
        parts = distance_parts(r, ref)
        total = sum(weight for _, weight in parts.values())
        weights = ', '.join(f'{m} {w/total:.0%}' for m, (_, w) in parts.items())
        r['hints'].append('Local reference weighting · ' + weights)
        similar=[o for o in references if taxon_key(o['_ref'])==key]
        r['eco_plausibility']=ecology(r,similar)
        r['hints'].append(f'Nearest local reference · {name} · cosine distance {near:.3f}')
        if near<.09 and len(closest)>1 and closest[1][1]-near<.035 and not compatible(name, closest[1][0]):
            r['_conflict']=True
        if near<.09 and usable:
            candidates.append((name,.94-near*2,'local reference'))
        if r['eco_plausibility'] is not None:
            r['hints'].append('Ecology compares available habitat and time with the nearest labelled group.')
    candidates.sort(key=lambda c:-c[1])
    strong_specific = [name for name, score, _ in candidates if score >= .70]
    candidates.sort(key=lambda c:any(broad_match(c[0], name) for name in strong_specific))
    best,confidence,source=candidates[0] if candidates else ('',0,'')
    high=[clean_key(name) for name,p,_ in candidates if p>=.50]
    conflict=r['_conflict'] or any(not compatible(a,b) for a in high for b in high)
    for modality, items in [('audio', r['_audio']), ('image', r['_vision'])]:
        conflict |= any(score * reliability(r, modality) > .48 and not compatible(items[0][0], name)
                        for name, score in items[1:])
    if clean_image and len(r['boxes'])>1:
        conflict=True
    r['conflict']=bool(conflict)
    r['support']=[dict(label=name,score=round(float(p),3),source=origin)
                  for name,p,origin in candidates]
    r['nearest_known_label']=best or (nearest_rows[closest[0][0]]['_ref'] if closest else None)
    r['novelty_margin']=round(float(near if near is not None else 1-confidence),4)
    if not has_features:
        status,why,score='SKIPPED','No usable media or peak frequency was provided.',None
    elif not usable and r['is_noisy_audio'] and not r['has_image']:
        status,why,score='NOISE','Low signal strength, broadband noise or a background sound dominated.',.82
    elif not usable:
        status,why,score='AMBIGUOUS','Too little reliable detail. Collect another sample.',.30
    elif r['_ref']:
        status,why,score='KNOWN','User-supplied reference label. Excluded from evaluation.',None
        r.update(nearest_known_label=r['_ref'],min_cosine_distance=None,eco_plausibility=None)
        r['hints']=[h for h in r['hints'] if not h.startswith(('Nearest local','Ecology compares'))]
    elif conflict or (r['eco_plausibility'] is not None and r['eco_plausibility']<.23 and near<.09):
        status,why,score='AMBIGUOUS','Conflicting labels, multiple subjects or unusual habitat and time. Review the evidence separately.',.42
    elif confidence>=.70:
        status,why,score='KNOWN',f'{source} supports a provisional match to {best}. Verify with a local expert.',confidence
    elif confidence>.30 or (near is not None and near<.20):
        status,why,score='AMBIGUOUS','A partial match falls short of the decision threshold.',max(confidence,.35)
    elif near is not None and near>=.20:
        status,why,score='UNKNOWN_CANDIDATE','Signal lies outside the supplied reference examples. Rule out interference first.',min(.90,.45+near/2)
    else:
        status,why,score='AMBIGUOUS','No strong model or local reference match. Independent repeats can support a candidate.',.25
    r.update(status=status,field_brief=why,confidence=None if score is None else round(float(score),3))
    r['_eligible']=bool(usable and not conflict and (status=='UNKNOWN_CANDIDATE' or (status=='AMBIGUOUS' and near is None and confidence<=.30 and not r['_ref'])))
    if r['_ref']:
        r['hints'].append('Reference annotation · '+r['_ref']+'. This row was excluded from its own lookup.')
    if r['is_noisy_audio'] and clean_image:
        r['hints'].append('Noisy audio excluded from matching. Image retained.')
    if r['is_blurry_image'] and clean_audio:
        r['hints'].append('Unreliable image excluded from matching. Audio retained.')

WEIGHTS=dict(cluster_size=.25,sensor_spread=.20,temporal_spread=.15,novelty_margin=.25,quality_score=.15)

def cluster(rows):
    # Complete linkage prevents unrelated observations from chaining across a shared neighbour.
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    pool=[r for r in rows if r['_eligible']]
    if len(pool)<2:
        return []
    matrix=np.zeros((len(pool),len(pool)))
    comparable=True
    for i,r in enumerate(pool):
        for j in range(i):
            dist=distance(r,pool[j])
            if dist is None:
                comparable=False
            matrix[i,j]=matrix[j,i]=1 if dist is None else dist
    # Classical multidimensional scaling of the same distances used for clustering.
    # A pair without a shared modality has no measured distance to plot.
    if comparable:
        squared = matrix**2
        means = squared.mean(axis=0)
        gram = -.5*(squared-means-means[:,None]+squared.mean())
        values, vectors = np.linalg.eigh(gram)
        coords = vectors[:, -2:][:, ::-1]*np.sqrt(np.maximum(values[-2:][::-1],0))
        for row, point in zip(pool, coords):
            row['cluster_xy'] = point.round(7).tolist()
    ids=fcluster(linkage(squareform(matrix),method='complete'),.14,criterion='distance')
    result=[]
    for k in sorted(set(ids)):
        group=[pool[i] for i in np.flatnonzero(ids==k)]
        if len(group)<2:
            continue
        name=f'CANDIDATE_{len(result)}'
        sensors={r['sensor'] for r in group if r['sensor']}
        hours={r['hour'] for r in group if r['hour'] is not None}
        terms=dict(cluster_size=min(1,len(group)/8),sensor_spread=min(1,len(sensors)/3),temporal_spread=min(1,len(hours)/5),
                   novelty_margin=float(np.mean([min(1,r['novelty_margin']) for r in group])),
                   quality_score=float(np.mean([r['_quality'] for r in group])))
        score=round(sum(terms[key]*w for key,w in WEIGHTS.items()),3)
        result.append(dict(cluster_id=name,size=len(group),priority_score_100=round(100*score),priority_components=terms))
        for r in group:
            if r['status']=='AMBIGUOUS':
                r.update(status='UNKNOWN_CANDIDATE',confidence=.52,field_brief='A similar unmatched signal recurs in this batch. Check for repeated background artefacts.')
            r.update(cluster_id=name,priority_score=score)
    return result

def analyse(files, track=False, field_eval=False):
    notes=[]
    rows=records(files,notes,field_eval)
    for r in rows:
        for key,extract in [('audio',aud_features),('image',vision_features)]:
            idx=r[key+'_index']
            if idx is None:
                continue
            try:
                files[idx].stream.seek(0)
                extract(files[idx].stream,r)
            except (OSError,ValueError,RuntimeError,Image.DecompressionBombError,sf.LibsndfileError):
                notes.append(f"{r['obs_id']} · unreadable {key} skipped")
                r[key+'_index']=None
                r['has_'+key]=False
        if r['is_noisy_audio']:
            r['_a']=None
        if r['is_blurry_image']:
            r['_v']=None
        if r['peak_freq_hz'] and not r['has_audio']:
            if r['snr_db'] is not None and r['snr_db']<6:
                r['is_noisy_audio']=True
            else:
                r['_tab']=unit(np.exp(-((np.linspace(0,1,100)-np.log1p(r['peak_freq_hz'])/10.1)/.025)**2))
        if not r['has_audio'] and not r['has_image'] and not r['peak_freq_hz']:
            notes.append(r['obs_id']+' · no signal')
        if not r['is_noisy_audio'] and r['peak_freq_hz'] and r.get('_tab') is None:
            r['_tab']=unit(np.exp(-((np.linspace(0,1,100)-np.log1p(r['peak_freq_hz'])/10.1)/.025)**2))
        if track:
            # Capture descriptors before batch-specific reconstruction changes their coordinates.
            r['_base'] = {k:r[k].tolist() for k in ('_a','_tab','_v') if r[k] is not None}
    report = {}
    if field_eval:
        from field_eval import evaluate
        report['field_evaluation'] = evaluate(rows)
    count=sum(masked_features(rows,key) for key in ['_a','_v','_tab'])
    for r in rows:
        classify(r,rows)
    clusters=cluster(rows)
    for r in rows:
        if r['confidence'] is None:
            continue
        factors={'decision weakness':1-r['confidence'],'unusable evidence':1-r['_quality']}
        if r['conflict']:
            factors['conflicting evidence']=1.
        if r['status']=='AMBIGUOUS':
            factors['unresolved identification']=.75
        if r['status']=='NOISE':
            factors.pop('unusable evidence')
        if r['eco_plausibility'] is not None and r['status']=='KNOWN':
            factors['ecological mismatch']=1-r['eco_plausibility']
        r['uncertainty']=round(max(factors.values()),3)
        r['uncertainty_reason']=max(factors,key=factors.get)
    if track:
        for r in rows:
            if r['_eligible']:
                r['tracking_input'] = (r['_identity'], r['_base'])
    summary=f"{len(rows)} records. {sum(bool(r['_ref']) for r in rows)} local reference annotations. "
    summary+=f"Masked reconstruction fitted on {count} feature set{'s' if count!=1 else ''}." if count else "Fewer than four valid samples per feature type. Used base features."
    tests=[r for r in rows if r['truth'] and not r['_ref']]
    if tests:
        hits=sum(clean_key(r['truth'])==clean_key(r['status']) or (r['status']=='KNOWN' and taxon_key(r['truth'])==taxon_key(r['nearest_known_label'])) for r in tests)
        summary+=f' Supplied evaluation labels matched for {hits} of {len(tests)} held-out rows.'
    return dict(observations=[{k:v for k,v in r.items() if not k.startswith('_')} for r in rows],
                naturalist=dict(clusters=clusters),warnings=notes,summary=summary,source='uploaded',**report)

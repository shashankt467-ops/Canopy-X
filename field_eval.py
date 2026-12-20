"""Leave-one-site-out evaluation of the local import pipeline."""
from copy import deepcopy
from collections import Counter
from analysis import classify, cluster, masked_features, taxon_key

MODES = ('audio', 'image', 'combined')
CODES = {'KNOWN','UNKNOWN_CANDIDATE','NOISE','AMBIGUOUS','SKIPPED'}


def restrict(row, mode):
    if mode == 'image':
        row.update(_a=None, _tab=None, _audio=[], has_audio=False, is_noisy_audio=False)
    elif mode == 'audio':
        row.update(_v=None, _vision=[], boxes=[], has_image=False, is_blurry_image=False)


def measures(records, mode):
    counts = Counter()
    names = {}
    for r in records:
        status, label = r['predictions'][mode]
        truth = r['truth']
        code = truth.upper()
        if code not in CODES:
            target = taxon_key(truth)
            counts['named'] += 1
            names.setdefault(target,Counter())['actual'] += 1
            if status == 'KNOWN':
                predicted = taxon_key(label)
                names.setdefault(predicted,Counter())['predicted'] += 1
                if predicted == target:
                    counts['correct'] += 1
                    names[target]['correct'] += 1
        unknown = code == 'UNKNOWN_CANDIDATE'
        alert = status == 'UNKNOWN_CANDIDATE'
        counts['unknown'] += unknown
        counts['alerts'] += alert
        counts['detected'] += unknown and alert
        counts['false'] += not unknown and alert
        counts['scored'] += 1
        counts['skipped'] += status == 'SKIPPED'
    f1 = [2*v['correct']/(v['actual']+v['predicted']) for v in names.values() if v['actual']]
    return dict(species=[counts['correct'],counts['named']], macro_f1=sum(f1)/len(f1) if f1 else None,
                unknown_recall=[counts['detected'],counts['unknown']],
                unknown_precision=[counts['detected'],counts['alerts']],
                false_alerts=[counts['false'],counts['scored']-counts['unknown']], skipped=counts['skipped'])


def evaluate(rows):
    sites = sorted({r['site'] for r in rows})
    if len(sites)<2 or not any(r['truth'] for r in rows):
        raise ValueError('Field evaluation needs at least two sites and expert truth on test observations.')
    records = []
    for site in sites:
        train = [r for r in rows if r['site']!=site]
        test = [r for r in rows if r['site']==site]
        scored = {r['obs_id']:dict(obs_id=r['obs_id'],site=site,truth=r['truth'],predictions={})
                  for r in test if r['truth']}
        if not scored:
            continue
        for mode in MODES:
            refs, probes = deepcopy(train), deepcopy(test)
            for r in refs+probes:
                restrict(r,mode)
            for key in ('_a','_tab','_v'):
                masked_features(refs,key,probes)
            for r in probes:
                r.update(_ref='',truth='',_conflict=False)
                classify(r,refs)
            cluster(probes)
            for r in probes:
                if r['obs_id'] in scored:
                    scored[r['obs_id']]['predictions'][mode] = [r['status'],r['nearest_known_label']]
        records.extend(scored.values())
    def summary(group):
        return {mode:measures(group,mode) for mode in MODES}
    return dict(overall=summary(records), sites={site:summary([r for r in records if r['site']==site])
                for site in sites if any(r['site']==site for r in records)}, observations=records)

"""Offline integration tests. Use python -B tests.py in the project folder."""
import io
import json
import unittest
import os
from unittest.mock import patch
import numpy as np
from server import app, ROOT
import soundfile as sf
from PIL import Image

def batch(*pairs):
    reply=app.test_client().post('/api/analyse',data={'files':[(io.BytesIO(raw),name) for name,raw in pairs]}, headers={'X-Canopy':'local'})
    if reply.status_code!=200:
        raise AssertionError(reply.get_data(as_text=True))
    return reply.get_json()

def wave(x):
    f=io.BytesIO()
    sf.write(f,x,22050,format='WAV')
    return f.getvalue()

class Screening(unittest.TestCase):
    def test_field_lab_connection(self):
        with patch.dict(os.environ,{'ADAPTION_API_KEY':''}),patch('server.list_datasets',return_value=[]):
            client=app.test_client()
            def account(action,**data):
                return client.post('/api/adaption/account/'+action,json=data,headers={'X-Canopy':'local'})
            self.assertFalse(account('status').json['connected'])
            result=account('connect',key='private-test-key')
            self.assertEqual(result.status_code,200)
            self.assertNotIn('private-test-key',str(result.headers)+result.get_data(as_text=True))
            self.assertTrue(account('status').json['personal'])
            self.assertFalse(app.test_client().post('/api/adaption/account/status',headers={'X-Canopy':'local'}).json['connected'])
            account('disconnect')
            self.assertFalse(account('status').json['connected'])
    def test_invent(self):
        from unittest.mock import MagicMock
        from tempfile import TemporaryDirectory
        from pathlib import Path
        client=app.test_client()
        def post(action,**body):
            return client.post('/api/adaption/invent/'+action,json=body,headers={'X-Canopy':'local'})
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'), patch.dict(os.environ,{'ADAPTION_API_KEY':'test'}),patch('adaption.Adaption') as sdk:
            api=sdk.return_value.__enter__.return_value.datasets
            api.invent.return_value=MagicMock(estimated_credits=8,id='trial',status='running')
            self.assertEqual(post('generate',quote='forged').status_code,400)
            api.invent.assert_not_called()
            estimate=post('estimate',rows=40).json
            self.assertTrue(api.invent.call_args.kwargs['estimate'])
            self.assertEqual(estimate['credits'],8)
            for _ in range(2):
                self.assertEqual(post('generate',quote=estimate['quote']).json['id'],'trial')
            self.assertEqual(api.invent.call_args_list[-1],api.invent.call_args_list[-2])
            self.assertFalse(api.invent.call_args.kwargs['estimate'])
            self.assertEqual(client.get('/api/adaption/saved').json['latest_job']['id'],'trial')
            self.assertEqual(client.get('/api/adaption/saved').json['latest_job']['status'],'running')
            api.get.return_value=MagicMock(status='running',progress=MagicMock(percent=50,processed_rows=20,total_rows=40),
                error_data=MagicMock(message='Rate limited',code='E0100'),updated_at='2026-12-20T01:00:00Z',created_at=None)
            details=post('status',id='trial').json
            self.assertEqual(details['progress'],{'percent':50,'processed_rows':20,'total_rows':40})
            self.assertEqual(details['error'],'E0100: Rate limited')
            self.assertEqual(details['updated_at'],'2026-12-20T01:00:00Z')
            api.get.return_value=MagicMock(status='succeeded',progress=None,error_data=None,updated_at=None,created_at=None)
            self.assertEqual(post('status',id='trial').json['status'],'succeeded')
            self.assertEqual(client.get('/api/adaption/saved').json['latest_job']['status'],'succeeded')
            with patch('adaption_import.build_opener') as stub:
                stub.return_value.open.return_value.__enter__.return_value.read.return_value=json.dumps({
                    'enhanced_prompt':'test','enhanced_completion':'NOISE - Repeat with a windscreen.'}).encode()
                result=client.post('/api/adaption',headers={'X-Canopy':'local'},data={'dataset':'trial'})
                self.assertEqual(result.json['cases'][0]['instruction'],'test')
            saved=client.get('/api/adaption/saved').json
            self.assertEqual(saved['active']['id'],'trial')
            self.assertEqual(saved['active']['cases'][0]['status'],'NOISE')
    def test_separated_tracks(self):
        def split(samples):
            return app.test_client().post('/api/separate',headers={'X-Canopy':'local'},
                data={'audio':(io.BytesIO(wave(samples)),'calls.wav')})
        t=np.arange(22050)/22050
        low=.2*np.sin(2*np.pi*800*t)
        high=.2*np.sin(2*np.pi*2350*t)
        self.assertEqual(split(low).status_code,400)
        result=split(low+high)
        self.assertEqual(result.status_code,200)
        tracks,rate=sf.read(io.BytesIO(result.data))
        self.assertEqual(rate,48000)
        power=abs(np.fft.rfft(tracks,axis=0))
        self.assertGreater(power[800,0],100*power[2350,0])
        self.assertGreater(power[2350,1],100*power[800,1])

    def test_uncertainty(self):
        rows=batch(('survey.csv',(ROOT/'assets/template.csv').read_bytes()))['observations']
        by_id={r['obs_id']:r for r in rows}
        self.assertNotIn('uncertainty',by_id['REF_A'])
        self.assertGreater(by_id['CHECK']['uncertainty'],by_id['MATCH']['uncertainty'])

    def test_dataset_picker(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'), patch.dict(os.environ,{'ADAPTION_API_KEY':'dummy'}),patch('adaption_import.build_opener') as stub:
            stream=stub.return_value.open.return_value.__enter__.return_value
            stream.read.return_value=b'{"datasets":[{"status":"succeeded","dataset_id":"demo","name":"Review"}]}'
            headers={'X-Canopy':'local'}
            client=app.test_client()
            result=client.post('/api/adaption/datasets',headers=headers)
            self.assertEqual(result.json['datasets'],[{'id':'demo','name':'Review'}])
            stream.read.return_value=(ROOT/'assets/review.jsonl').read_bytes()
            self.assertEqual(client.post('/api/adaption',headers=headers,data={'dataset':'demo'}).status_code,200)
            self.assertIn('/demo/download',stub.return_value.open.call_args.args[0].full_url)
            self.assertEqual(client.get('/api/adaption/saved').json['active']['id'],'demo')

    def test_incremental_registry(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=ROOT / folder / 'registry.db'):
            client = app.test_client()
            headers = {'X-Canopy':'local'}
            def save(obs, freq, sample=''):
                raw=f'obs_id,peak_freq_hz,snr_db\n{obs},{freq},22'.encode()
                return client.post('/api/analyse', headers=headers,data={
                    'save':'yes','sample':sample,'files':(io.BytesIO(raw),'input.csv')}).get_json()
            def update(key, obs, label):
                return client.post(f'/api/runs/{key}/reviews',headers=headers,json=dict(
                    obs=obs,label=label,reviewer='Test',note='<script>alert(1)</script>',
                    decision='Confirmed' if label else 'Unresolved',learn=bool(label)))
            def old():
                return client.get('/api/runs/1').get_json()['observations'][0]
            save('early',1300)
            save('verified',1301)
            self.assertEqual(old()['assessment']['after'],'RECURRING_CANDIDATE')
            self.assertEqual(update(2,'verified','Pattern A').status_code,200)
            self.assertEqual(old()['assessment']['suggestion'],'Pattern A')
            self.assertEqual(old()['status'],'AMBIGUOUS')
            self.assertEqual(save('later',1303)['observations'][0]['assessment']['after'],'PROVISIONAL_MATCH')
            self.assertIsNone(save('sample',1303,'Sample CSV')['observations'][0]['assessment']['suggestion'])
            self.assertEqual(client.get('/api/registry').json['groups'][0]['matches'],2)
            cmp=client.get('/api/registry').json['comparison']
            self.assertEqual(cmp['promoted_references'],1)
            self.assertEqual(cmp['provisional_matches'],2)
            self.assertGreaterEqual(cmp['total_observations'],3)
            report=client.get('/api/registry/report')
            self.assertIn('attachment',report.headers.get('Content-Disposition',''))
            self.assertIn(b'Pattern A',report.data)
            self.assertIn(b'Before vs after incremental learning',report.data)
            self.assertNotIn(b'<script>',report.data)
            inline_report=client.get('/api/registry/report?view=1')
            self.assertNotIn('attachment',inline_report.headers.get('Content-Disposition',''))
            self.assertIn(b'Print / Save PDF',inline_report.data)
            update(3,'later','Pattern B')
            self.assertEqual(old()['assessment']['after'],'CONFLICT')
            update(3,'later','')
            update(2,'verified','')
            self.assertEqual(old()['assessment']['after'],'RECURRING_CANDIDATE')

    def test_reopen_saved_review_and_evidence(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'):
            client = app.test_client()
            headers = {'X-Canopy':'local'}
            image = (ROOT/'assets/canopy.webp').read_bytes()
            result = client.post('/api/analyse', headers=headers, data={'save':'yes','files':[
                (io.BytesIO((ROOT/'assets/template.csv').read_bytes()),'sample.csv'),
                (io.BytesIO(image),'bird.webp')]}).get_json()
            url = '/api/runs/'+str(result['saved_id'])
            row = next(r for r in result['observations'] if r['obs_id']=='MATCH')
            self.assertEqual(row['reference_id'],'REF_A')
            review = dict(obs='MATCH', reviewer='Observer', decision='Corrected', label='B', note='Checked reference')
            self.assertEqual(client.post(url+'/reviews',headers=headers,json=review).status_code,200)
            fresh = app.test_client()
            restored = fresh.get(url).get_json()['observations']
            record = next(r for r in restored if r['obs_id']=='MATCH')
            self.assertEqual(record['status'],row['status'])
            self.assertEqual(record['reviews'][0]['label'],'B')
            self.assertEqual(fresh.get(restored[-1]['image_url']).data,image)

    def test_adaption_import(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'), patch.dict(os.environ,{'ADAPTION_API_KEY':'unit-test','ADAPTION_DATASET_ID':'trial'}),patch('adaption_import.build_opener') as stub:
            stub.return_value.open.return_value.__enter__.return_value.read.return_value=(ROOT/'assets/review.jsonl').read_bytes()
            client=app.test_client()
            reply=client.post('/api/adaption',headers={'X-Canopy':'local'})
            self.assertEqual(reply.status_code,200)
            self.assertEqual(len(reply.json['cases']),6)
            self.assertTrue(stub.return_value.open.call_args[0][0].full_url.endswith('/trial/download?fileFormat=jsonl'))
            self.assertNotIn('unit-test',reply.get_data(as_text=True))
            self.assertEqual(len(client.get('/api/adaption/saved').json['active']['cases']),6)

    def test_adaption_sqlite_persistence(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'):
            client=app.test_client()
            headers={'X-Canopy':'local'}
            self.assertEqual(client.post('/api/adaption/saved/job',json={'id':'ds-1'}).status_code,403)
            self.assertEqual(client.post('/api/adaption/saved/job',headers=headers,json={'id':'ds-1','status':'running'}).status_code,200)
            sample_cases=[{'question':'{"snr_db":20,"min_cosine_distance":0.3,"eco_plausibility":0.5,"has_audio":true,"has_image":false}',
                           'status':'UNKNOWN_CANDIDATE','explanation':'Inspect call.'}]
            res=client.post('/api/adaption/saved',headers=headers,json={'id':'ds-1','name':'Field set','source':'Adaption Labs','cases':sample_cases})
            self.assertEqual(res.status_code,200)
            # Local JSONL import becomes active without overwriting latest Adaption job.
            self.assertEqual(client.post('/api/adaption/saved',headers=headers,json={'name':'review.jsonl','source':'Imported JSONL','cases':sample_cases}).status_code,200)
            state=client.get('/api/adaption/saved').json
            self.assertEqual(state['latest_job']['id'],'ds-1')
            self.assertEqual(state['active']['source'],'Imported JSONL')
            self.assertEqual(state['active']['name'],'review.jsonl')
            self.assertEqual(client.post('/api/adaption/saved/clear',headers=headers).status_code,200)
            cleared=client.get('/api/adaption/saved').json
            self.assertIsNone(cleared['active'])
            self.assertEqual(cleared['latest_job']['id'],'ds-1')
            listed=client.get('/api/adaption/saved/list').json['datasets']
            self.assertEqual({d['id'] for d in listed},{'ds-1','local-jsonl'})
            with_cases=client.get('/api/adaption/saved/list?include_cases=1').json['datasets']
            self.assertTrue(all(len(d['cases'])==1 for d in with_cases))
            self.assertEqual(client.post('/api/adaption/saved/activate',json={'id':'ds-1'}).status_code,403)
            act=client.post('/api/adaption/saved/activate',headers=headers,json={'id':'ds-1'})
            self.assertEqual(act.status_code,200)
            self.assertEqual(act.json['active']['id'],'ds-1')
            self.assertEqual(client.get('/api/adaption/saved').json['active']['id'],'ds-1')
            self.assertEqual(client.post('/api/adaption/saved/activate',headers=headers,json={'id':'missing'}).status_code,404)

    def test_case_audio_synthesis(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'):
            client=app.test_client()
            headers={'X-Canopy':'local'}
            cases=[
                {'question':'{"snr_db":24,"min_cosine_distance":0.05,"eco_plausibility":0.9,"has_audio":true,"has_image":true}','status':'KNOWN','explanation':'Clean call.'},
                {'question':'{"snr_db":14,"min_cosine_distance":0.45,"eco_plausibility":0.6,"has_audio":true,"has_image":false}','status':'UNKNOWN_CANDIDATE','explanation':'Novel trill.'},
                {'question':'{"snr_db":null,"min_cosine_distance":0.2,"eco_plausibility":0.8,"has_audio":false,"has_image":true}','status':'AMBIGUOUS','explanation':'Image only.'},
            ]
            self.assertEqual(client.post('/api/adaption/saved',headers=headers,json={'id':'synth-1','name':'Synth set','source':'Gemini','cases':cases}).status_code,200)
            r0=client.get('/api/adaption/saved/synth-1/audio/0')
            r1=client.get('/api/adaption/saved/synth-1/audio/1')
            self.assertEqual(r0.status_code,200)
            self.assertEqual(r0.mimetype,'audio/wav')
            self.assertEqual(r1.status_code,200)
            self.assertEqual(client.get('/api/adaption/saved/synth-1/audio/2').status_code,404)
            self.assertEqual(client.get('/api/adaption/saved/synth-1/audio/99').status_code,404)
            self.assertEqual(client.get('/api/adaption/saved/missing/audio/0').status_code,404)
            # Cached bytes match on repeat read
            self.assertEqual(r0.data,client.get('/api/adaption/saved/synth-1/audio/0').data)
            s0,sr0=sf.read(io.BytesIO(r0.data))
            s1,sr1=sf.read(io.BytesIO(r1.data))
            self.assertEqual((sr0,len(s0)),(22050,66150))
            self.assertEqual((sr1,len(s1)),(22050,66150))
            self.assertGreater(float(np.std(s0)),0.01)
            self.assertFalse(np.array_equal(s0,s1))
            # Updating the same dataset id invalidates cached audio
            updated=[dict(cases[1],explanation='Replaced.')]
            self.assertEqual(client.post('/api/adaption/saved',headers=headers,json={'id':'synth-1','name':'Synth set','source':'Gemini','cases':updated}).status_code,200)
            s0_new,_=sf.read(io.BytesIO(client.get('/api/adaption/saved/synth-1/audio/0').data))
            self.assertFalse(np.array_equal(s0,s0_new))
    def test_adaption_no_key(self):
        with patch.dict(os.environ,{'ADAPTION_API_KEY':''}):
            r=app.test_client().post('/api/adaption',headers={'X-Canopy':'local'})
            self.assertEqual(r.status_code,400)

    def test_gemini_connection_and_generate(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'test.sqlite3'), patch.dict(os.environ,{'GEMINI_API_KEY':'','GOOGLE_API_KEY':''}):
            client=app.test_client()
            headers={'X-Canopy':'local'}
            self.assertEqual(client.post('/api/gemini/generate',json={'rows':2}).status_code,403)
            self.assertFalse(client.post('/api/gemini/account/status',headers=headers).json['connected'])
            conn=client.post('/api/gemini/account/connect',headers=headers,json={'key':'gem-secret-key'})
            self.assertEqual(conn.status_code,200)
            self.assertNotIn('gem-secret-key',str(conn.headers)+conn.get_data(as_text=True))
            self.assertTrue(client.post('/api/gemini/account/status',headers=headers).json['personal'])
            self.assertFalse(app.test_client().post('/api/gemini/account/status',headers=headers).json['connected'])
            fake_rows=[
                {'snr_db':18.5,'min_cosine_distance':0.04,'eco_plausibility':0.9,'has_audio':True,'has_image':True,'species':'Cardinalis cardinalis','habitat':'Meadow','hour':4,'response':'KNOWN - Matches local reference.'},
                {'snr_db':18.5,'min_cosine_distance':0.04,'eco_plausibility':0.9,'has_audio':True,'has_image':True,'species':'Cardinalis cardinalis','habitat':'Meadow','hour':4,'response':'KNOWN - Duplicate feature signature.'},
                {'snr_db':20.0,'min_cosine_distance':0.35,'eco_plausibility':0.5,'has_audio':False,'has_image':True,'species':'Unidentified signal','habitat':'Woodland','hour':21,'response':'UNKNOWN_CANDIDATE - Review camera trap.'},
                {'snr_db':10.0,'min_cosine_distance':0.2,'eco_plausibility':0.5,'has_audio':False,'has_image':False,'response':'NOISE - Invalid row.'},
            ]
            fake_api={'candidates':[{'content':{'parts':[{'text':json.dumps(fake_rows)}]}}]}
            with patch('gemini_import.build_opener') as stub:
                stub.return_value.open.return_value.__enter__.return_value.read.return_value=json.dumps(fake_api).encode()
                res=client.post('/api/gemini/generate',headers=headers,json={'rows':4,'model':'gemini-3.8-flash'})
                self.assertEqual(res.status_code,200)
                req=stub.return_value.open.call_args.args[0]
                self.assertNotIn('gem-secret-key',req.full_url)
                self.assertEqual(req.get_header('X-goog-api-key'),'gem-secret-key')
                self.assertEqual(res.json['raw_count'],4)
                self.assertEqual(res.json['accepted_count'],2)
                self.assertNotIn('gem-secret-key',res.get_data(as_text=True))
                first=res.json['cases'][0]
                self.assertEqual(first['species'],'Cardinalis cardinalis')
                self.assertEqual(first['habitat'],'Meadow')
                self.assertEqual(first['hour'],4)
                self.assertTrue(first['image_url'].startswith('media/'))
                self.assertTrue(first['audio_url'].startswith('media/'))
                # Verify snr_db normalized to null when has_audio is False
                second=json.loads(res.json['cases'][1]['instruction'])
                self.assertIsNone(second['snr_db'])
            saved=client.get('/api/adaption/saved').json['active']
            self.assertEqual(saved['source'],'Gemini')
            self.assertEqual(len(saved['cases']),2)
            self.assertEqual(saved['cases'][0]['species'],'Cardinalis cardinalis')
            self.assertTrue(saved['cases'][0]['image_url'].startswith('media/'))
            client.post('/api/gemini/account/disconnect',headers=headers)
            self.assertFalse(client.post('/api/gemini/account/status',headers=headers).json['connected'])
    def test_discovery_history(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder, patch.dict(app.config, ARCHIVE_PATH=Path(folder)/'db'):
            client = app.test_client()
            def save(obs, date, freq=1300):
                csv = f'obs_id,timestamp,peak_freq_hz,snr_db\n{obs},{date},{freq},24'
                return client.post('/api/analyse',headers={'X-Canopy':'local'}, data={
                    'save':'yes','files':(io.BytesIO(csv.encode()),'field.csv')}).get_json()
            first = save('a','2026-03-01T05:03:04+05:30')
            again = save('a','2026-03-01T05:03:04+05:30')
            history = lambda: client.get('/api/discoveries').get_json()['patterns']
            self.assertFalse(history())
            key = first['observations'][0]['pattern_id']
            self.assertEqual(key,again['observations'][0]['pattern_id'])
            save('b','2026-03-02T05:03:04+05:30')
            different = save('b','',9000)['observations'][0]
            self.assertNotEqual(key,different['pattern_id'])
            self.assertIsNone(different['timestamp'])
            self.assertEqual([e['obs'] for e in history()[key]],['a','b'])
            self.assertEqual(history()[key][0]['timestamp'],'2026-03-01T05:03:04+05:30')

    def test_site_holdout(self):
        csv = b'obs_id,site,peak_freq_hz,reference_label,truth\na,forest,1300,Oak,Oak\nb,ridge,1300,Wrong,Oak\nc,ridge,9500,,UNKNOWN_CANDIDATE'
        def evaluate(raw):
            return app.test_client().post('/api/analyse',headers={'X-Canopy':'local'},
                data={'field_eval':'yes','files':(io.BytesIO(raw),'survey.csv')})
        report = evaluate(csv).get_json()['field_evaluation']
        ridge = report['sites']['ridge']
        self.assertEqual(ridge['audio']['species'],[1,1])
        self.assertEqual(ridge['audio']['unknown_recall'],[1,1])
        self.assertEqual(ridge['combined']['false_alerts'],[0,1])
        self.assertEqual(ridge['image']['skipped'],2)
        self.assertEqual(report['sites']['forest']['combined']['species'],[0,1])
        self.assertEqual(evaluate(csv.replace(b'ridge',b'forest')).status_code,400)

    def test_modality_weights(self):
        from analysis import distance
        axis, other = np.eye(2)
        a = dict(_a=axis, _tab=axis, _v=axis, snr_db=24, blur_score=100,
                 is_noisy_audio=False, is_blurry_image=False)
        b = dict(a, _v=other)
        self.assertAlmostEqual(distance(a,b), .5)
        self.assertAlmostEqual(distance(a,dict(b,_tab=None)), .5)
        self.assertAlmostEqual(distance(a,dict(b,blur_score=50)), 1/3)
        self.assertEqual(distance(a,dict(b,is_blurry_image=True)), 0)
        self.assertIsNone(distance(a,dict(b,is_blurry_image=True,is_noisy_audio=True)))

    def test_taxon_matching(self):
        from analysis import compatible, taxon_key
        self.assertEqual(taxon_key('Bald Eagle'), taxon_key('Haliaeetus leucocephalus'))
        self.assertTrue(compatible('hornbill','Great Hornbill'))
        self.assertFalse(compatible('Great Hornbill','Malabar Grey Hornbill'))
        self.assertFalse(compatible('cat','polecat'))

    def test_mixed_import(self):
        sample=ROOT/'media/data/v0'
        data=batch(('meta.csv',(ROOT/'assets/template.csv').read_bytes()),('demo.wav',(sample/'audio/OBS_0002.wav').read_bytes()),('demo.png',(sample/'images/OBS_0002.png').read_bytes()))
        self.assertEqual(len(data['observations']),9)
        self.assertEqual(data['observations'][-1]['obs_id'],'demo')
    def test_samples(self):
        data=json.loads((ROOT/'data/runs_bundle.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data['runs']),7)
        for run in data['runs'].values():
            for row in run['observations']:
                for k in ['audio_url','image_url','xai_image_url']:
                    if row.get(k):
                        self.assertTrue((ROOT/row[k]).is_file(),row[k])
    def test_import(self):
        data=batch(('meta.csv',(ROOT/'assets/template.csv').read_bytes()))
        actual={r['obs_id']:r['status'] for r in data['observations']}
        print('Template decisions',actual,data['summary'])
        self.assertEqual(actual['MATCH'],'KNOWN')
        self.assertEqual(actual['NO_MEDIA'],'SKIPPED')
        self.assertEqual(actual['WIND'],'NOISE')
        self.assertEqual(actual['NOVEL_1'],'UNKNOWN_CANDIDATE')
        self.assertEqual(len(data['naturalist']['clusters']),1)
    def test_audio_and_image(self):
        sample=ROOT/'media/data/v0'
        data=batch(('demo.wav',(sample/'audio/OBS_0002.wav').read_bytes()),('demo.png',(sample/'images/OBS_0002.png').read_bytes()))
        r=data['observations'][0]
        self.assertTrue(r['has_image'] and r['has_audio'])
        self.assertAlmostEqual(r['peak_freq_hz'],1447,delta=28)
        self.assertGreater(r['blur_score'],0)
    def test_noise(self):
        x=np.random.default_rng(2).normal(0,.02,22050)
        for sound in [x,np.zeros(22050)]:
            self.assertEqual(batch(('sample.wav',wave(sound)))['observations'][0]['status'],'NOISE')
    def test_conflicting_duplicates(self):
        metadata=b'obs_id,audio,species\nx,a.wav,A\ny,b.wav,B'
        same=wave(np.zeros(22050))
        data=batch(('meta.csv',metadata),('a.wav',same),('b.wav',same))
        self.assertEqual(len(data['observations']),1)
        self.assertIn('conflicting',str(data['warnings']))
    def test_blur_and_invalid(self):
        f=io.BytesIO()
        Image.new('RGB',(200,200),'#666').save(f,format='PNG')
        data=batch(('blur.png',f.getvalue()),('missing.wav',b'corrupt'))
        self.assertEqual([r['status'] for r in data['observations']],['AMBIGUOUS','SKIPPED'])
    def test_multi_band(self):
        t=np.arange(44100)/22050
        data=batch(('two.wav',wave(.25*np.sin(8000*t)+.25*np.sin(15500*t))))
        self.assertIn('Simultaneous',str(data['observations'][0]['hints']))
    def test_truth_is_held_out(self):
        original=(ROOT/'assets/template.csv').read_bytes()
        changed=original.replace(b'18,,Pattern A',b'18,,NOISE')
        a,b=[batch(('test.csv',csv)) for csv in (original,changed)]
        for run in (a,b):
            for row in run['observations']:
                row.pop('truth')
        self.assertEqual(a['observations'],b['observations'])
        self.assertEqual(a['naturalist'],b['naturalist'])
        self.assertIn('6 of 6',a['summary'])
        self.assertIn('5 of 6',b['summary'])

    def test_generated_image(self):
        row=batch(('bird.webp',(ROOT/'assets/canopy.webp').read_bytes()))['observations'][0]
        self.assertTrue(any(box['name']=='bird' for box in row['boxes']))
        self.assertIn('hornbill',str(row['hints']).lower())

    def test_limits(self):
        client=app.test_client()
        for raw in [b'obs_id,peak_freq_hz\n'+b'test,400\n'*101,b'x'*2000001]:
            r=client.post('/api/analyse',data={'files':(io.BytesIO(raw),'test.csv')},headers={'X-Canopy':'local'})
            try:
                self.assertEqual(r.status_code,400)
            finally:
                r.request.input_stream.close()
                r.close()

    def test_routes(self):
        client=app.test_client()
        for url in ['/','/observatory.html','/styles.css','/app.js','/assets/canopy.webp','/data/runs_bundle.json']:
            with client.get(url) as res:
                self.assertEqual(res.status_code,200)
        self.assertEqual(client.post('/api/analyse').status_code,403)
        self.assertEqual(client.get('/server.py').status_code,404)
        self.assertEqual(client.get('/assets/../server.py').status_code,404)
if __name__=='__main__':
    unittest.main(verbosity=2)

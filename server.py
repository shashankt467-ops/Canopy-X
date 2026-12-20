"""Loopback-only Canopy X server. No external inference or storage of uploads."""
import mimetypes
import os
import sys
from pathlib import Path
import webbrowser
from threading import Timer, Lock

mimetypes.add_type('audio/flac', '.flac')

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".runtime"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from flask import Flask, request, send_from_directory, abort, Response
from werkzeug.serving import make_server
from archive import archive, save_run, save_adaption_job, save_adaption_cases, decode_case_items
from analysis import analyse, separate_calls
from adaption_import import get_cases, list_datasets, invent, PROMPT, FORMAT
from gemini_import import generate_cases, DEFAULT_MODEL, ALLOWED_MODELS
import secrets
from time import monotonic
from flask import jsonify, g

app = Flask(__name__, static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=130*1024**2, MAX_FORM_PARTS=230,
                  TRUSTED_HOSTS=['localhost', '127.0.0.1', '192.168.1.7'])
app.register_blueprint(archive)
lock = Lock()
connections = {}
gemini_connections = {}
connection_lock = Lock()
cookie_name = 'canopy_' + secrets.token_hex(8)
gemini_cookie_name = 'canopy_gemini_' + secrets.token_hex(8)

@app.get("/")
@app.get("/<path:name>")
def files(name="index.html"):
    if '..' in name.split('/') or '\\' in name:
        abort(404)
    if name not in {"index.html","app.js","styles.css","observatory.html","observatory.css","observatory.js"} and not name.startswith(("media/","vendor/","data/","assets/")):
        abort(404)
    return send_from_directory(ROOT, name)

@app.before_request
def local_only():
    if request.method != 'POST':
        return
    if request.headers.get("X-Canopy") != "local" or request.headers.get("Origin",request.host_url[:-1])!=request.host_url[:-1]:
        abort(403)
    if request.path.startswith(('/api/adaption', '/api/gemini')):
        if request.remote_addr not in ('127.0.0.1','::1') or request.host.split(':')[0] not in ('localhost','127.0.0.1'):
            abort(403)
        token=request.cookies.get(cookie_name)
        gemini_token=request.cookies.get(gemini_cookie_name)
        with connection_lock:
            now=monotonic()
            for expired in [t for t,(_,expiry) in connections.items() if expiry<=now]:
                connections.pop(expired)
            for expired in [t for t,(_,expiry) in gemini_connections.items() if expiry<=now]:
                gemini_connections.pop(expired)
            g.adaption_key=connections.get(token,(None,))[0]
            g.gemini_key=gemini_connections.get(gemini_token,(None,))[0]


@app.post('/api/adaption/account/<action>')
def account(action):
    if action=='status':
        return dict(connected=bool(g.adaption_key or os.getenv('ADAPTION_API_KEY')),
                    personal=bool(g.adaption_key),prompt=PROMPT,format=FORMAT)
    if action not in ('connect','disconnect'):
        abort(404)
    if action=='connect':
        data=request.get_json()
        key=data.get('key') if isinstance(data,dict) else None
        if not isinstance(key,str) or not 1<=len(key)<=512 or not key.isascii() or not key.isprintable() or ' ' in key:
            return {'error':'Enter only the API key.'},400
        try:
            list_datasets(key)
        except ValueError as error:
            return {'error':str(error)},400
    response=jsonify(ok=True)
    with connection_lock:
        connections.pop(request.cookies.get(cookie_name),None)
        if action=='connect':
            token=secrets.token_urlsafe(32)
            connections[token]=(key,monotonic()+4*3600)
            response.set_cookie(cookie_name,token,httponly=True,samesite='Strict',path='/api/adaption')
        else:
            response.delete_cookie(cookie_name,path='/api/adaption')
    return response

@app.post('/api/gemini/account/<action>')
def gemini_account(action):
    if action=='status':
        return dict(connected=bool(g.gemini_key or os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')),
                    personal=bool(g.gemini_key), prompt=PROMPT, default_model=DEFAULT_MODEL,
                    models=sorted(ALLOWED_MODELS))
    if action not in ('connect','disconnect'):
        abort(404)
    if action=='connect':
        data=request.get_json()
        key=data.get('key') if isinstance(data,dict) else None
        if not isinstance(key,str) or not 1<=len(key)<=512 or not key.isascii() or not key.isprintable() or ' ' in key:
            return {'error':'Enter only the Gemini API key.'},400
    response=jsonify(ok=True)
    with connection_lock:
        gemini_connections.pop(request.cookies.get(gemini_cookie_name),None)
        if action=='connect':
            token=secrets.token_urlsafe(32)
            gemini_connections[token]=(key,monotonic()+4*3600)
            response.set_cookie(gemini_cookie_name,token,httponly=True,samesite='Strict',path='/api/gemini')
        else:
            response.delete_cookie(gemini_cookie_name,path='/api/gemini')
    return response


@app.post('/api/gemini/generate')
def gemini_generate():
    if request.remote_addr not in ('127.0.0.1','::1') or request.host.split(':')[0] not in ('localhost','127.0.0.1'):
        abort(403)
    data=request.get_json()
    if not isinstance(data,dict):
        abort(400)
    try:
        result=generate_cases(
            rows=data.get('rows',40),
            prompt=data.get('prompt',PROMPT),
            model=data.get('model',DEFAULT_MODEL),
            key=g.gemini_key,
        )
        decoded=decode_case_items(result['cases'])
        if decoded:
            save_adaption_cases(result['id'], f"Gemini · {result['model']}", 'Gemini', decoded)
        return result
    except ValueError as error:
        return {'error':str(error)},400


@app.post('/api/separate')
def separate():
    with lock:
        try:
            wav,low,high,overlap=separate_calls(request.files['audio'].stream)
            return Response(wav,mimetype='audio/wav',headers={'X-Low':str(low),'X-High':str(high),
                            'X-Overlap':str(round(overlap,4))})
        except ValueError as error:
            return {'error':str(error)},400
        except (RuntimeError,OSError):
            return {'error':'Unable to decode this recording.'},400


@app.post('/api/adaption/invent/<action>')
def generation(action):
    if request.remote_addr not in ('127.0.0.1','::1') or request.host.split(':')[0] not in ('localhost','127.0.0.1'):
        abort(403)
    data=request.get_json()
    if not isinstance(data,dict):
        abort(400)
    try:
        result = invent(action,data,g.adaption_key)
        if action in ('generate','status') and result.get('id'):
            save_adaption_job(result['id'], status=result.get('status'))
        return result
    except ValueError as error:
        return {'error':str(error)},400


@app.post('/api/adaption/datasets')
def datasets():
    if request.remote_addr not in ('127.0.0.1','::1'):
        abort(403)
    try:
        return {'datasets':list_datasets(g.adaption_key)}
    except ValueError as err:
        return {'error':str(err)},400


@app.post('/api/adaption')
def sync():
    if request.remote_addr not in ('127.0.0.1','::1'):
        abort(403)
    try:
        dataset_id = request.form.get('dataset') or os.getenv('ADAPTION_DATASET_ID') or ''
        items = get_cases(dataset_id or None, g.adaption_key)
        decoded = decode_case_items(items)
        if decoded and dataset_id:
            save_adaption_cases(dataset_id, dataset_id, 'Adaption Labs', decoded)
        return {"cases":items,"dataset":dataset_id or None}
    except ValueError as err:
        return {"error":str(err)},400

@app.post("/api/analyse")
def submit():
    with lock:
        try:
            files = request.files.getlist("files")
            result = analyse(files, track=request.form.get("save") == "yes",
                             field_eval=request.form.get("field_eval") == "yes")
            if request.form.get("save") == "yes":
                return save_run(result, files, request.form.get("sample","")[:80])
            return result
        except (ValueError, UnicodeError) as err:
            return {"error":str(err)},400
        except Exception:
            app.logger.exception("Could not complete analysis")
            return {"error":"Local analysis failed. Check the terminal and installed model files."},500

@app.errorhandler(413)
def too_large(error):
    return {"error":"Select up to 100 records and 128 MB of files."},413

if __name__=="__main__":
    port=int(os.environ.get("CANOPY_PORT","8765"))
    try:
        http=make_server("127.0.0.1",port,app,threaded=True)
    except (OSError,SystemExit):
        http=make_server("127.0.0.1",0,app,threaded=True)
    url=f"http://127.0.0.1:{http.server_port}/"
    print("Canopy X running at",url,flush=True)
    if "--no-open" not in sys.argv:
        Timer(.45,webbrowser.open,args=[url]).start()
    http.serve_forever()

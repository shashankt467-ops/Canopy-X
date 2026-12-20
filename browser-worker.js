// One Python interpreter per tab. The browser database is restored before each request.
const cdn='https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';
const models=new Map();
async function predictWeb(name,bytes,shape) {
  if (!self.ort) {
    const base='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
    importScripts(base+'ort.wasm.min.js');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=base;
  }
  if (!models.has(name)) {
    models.set(name,await ort.InferenceSession.create('models/'+name+'.onnx',{executionProviders:['wasm']}));
  }
  const model=models.get(name);
  const type=name==='detector'?'uint8':'float32';
  const data=type==='uint8'?bytes:new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4);
  const outputs=await model.run({[model.inputNames[0]]:new ort.Tensor(type,data,shape)});
  return model.outputNames.map(k=>[outputs[k].data,outputs[k].dims]);
}
async function download(file) {
  const r=await fetch(file);
  if(!r.ok)throw Error('Could not load '+file);
  return new Uint8Array(await r.arrayBuffer());
}
async function start(){
  importScripts(cdn+'pyodide.js');
  const py=await loadPyodide({indexURL:cdn});
  py.FS.mkdirTree('models');
  const files=['analysis.py','archive.py','server.py','field_eval.py','adaption_import.py','gemini_import.py',
               'models/bird-labels.txt','models/imagenet.txt','browser_api.py'];
  const wheels=['flask-3.1.2','werkzeug-3.1.5','itsdangerous-2.2.0','blinker-1.9.0'];
  await Promise.all([
    py.loadPackage(['sqlite3','scipy','pillow','soundfile','jinja2','click','ssl']),
    ...files.map(async file=>py.FS.writeFile(file,await download(file))),
    ...wheels.map(async name=>py.unpackArchive(await download('vendor/wheels/'+name+'-py3-none-any.whl'),'zip'))
  ]);
  py.runPython('from browser_api import dispatch');
  return py;
}
let runtime;
self.onmessage=async ({data})=>{
  try {
    const py=await (runtime??=start());
    const path='canopy.sqlite3';
    if(data.db)py.FS.writeFile(path,data.db);
    else if(data.db===null && py.FS.analyzePath(path).exists)py.FS.unlink(path);
    py.globals.set('params',data.request);
    const reply=await py.runPythonAsync('await dispatch(params.to_py())');
    const result=reply.toJs({dict_converter:Object.fromEntries});
    reply.destroy();
    py.globals.delete('params');
    if(data.request.method==='POST' && result.status<400 && py.FS.analyzePath(path).exists){
      result.db=py.FS.readFile(path);
    }
    postMessage(result);
  } catch(err) {
    console.error(err);
    postMessage({error:String(err)});
  }
};

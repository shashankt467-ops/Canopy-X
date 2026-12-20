// GitHub Pages has no application server. Use the same API locally in a worker.
const browserMode = location.hostname.endsWith('.github.io') ||
  (['localhost','127.0.0.1'].includes(location.hostname) && new URLSearchParams(location.search).has('browser'));
const canopyFetch = browserMode ? (() => {
  const empty = {
    '/api/runs':{runs:[]},
    '/api/registry':{groups:[]},
    '/api/adaption/saved':{active:null,latest_job:null},
    '/api/adaption/saved/list':{datasets:[]},
    '/api/adaption/saved/list?include_cases=1':{datasets:[]}
  };
  let worker;
  const media = new Map();
  function call(request,db) {
    worker ??= new Worker('browser-worker.js');
    return new Promise((resolve,reject)=>{
      worker.onmessage=({data})=>{
        if(data.error)reject(new Error(data.error));
        else resolve(data);
      };
      worker.onerror=e=>{
        worker.terminate();
        worker=null;
        reject(new Error(e.message));
      };
      worker.postMessage({request,db});
    });
  }
  const database = new Promise((resolve,reject)=>{
    const req=indexedDB.open('Canopy-X',1);
    req.onupgradeneeded=()=>req.result.createObjectStore('archive');
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error);
  });
  async function store(key,value,cache){
    const db=await database;
    return new Promise((resolve,reject)=>{
      const write=value!==undefined;
      const tx=db.transaction('archive',write?'readwrite':'readonly');
      const table=tx.objectStore('archive');
      const op=write?table.put(value,key):table.get(key);
      if(write)table.put(cache,'menu');
      tx.oncomplete=()=>resolve(op.result);
      tx.onabort=()=>reject(tx.error);
    });
  }
  async function request(url,{method='GET',body=null,headers={}}={}){
    if(url.startsWith('/api/adaption')&&!url.startsWith('/api/adaption/saved'))
      return Response.json({error:'Use the desktop app to connect an account.'},{status:403});
    if(method==='GET' && empty[url]){
      const menu=await store('menu');
      if(menu?.[url])return Response.json(menu[url]);
    }
    const db=await store('sqlite');
    if(!db && empty[url])return Response.json(empty[url]);
    if(body instanceof FormData){
      body=await Promise.all([...body].map(async ([k,v])=>[k,typeof v==='string'?v:
        {name:v.name,bytes:new Uint8Array(await v.arrayBuffer())}]));
    }
    const result=await call({url,method,body,contentType:headers['Content-Type']||''},db??null);
    if(result.db){
      // Save a small read cache atomically with the archive so the demo starts
      // without loading the scientific Python runtime on every visit.
      const menu={};
      for(const path of ['/api/runs','/api/adaption/saved','/api/adaption/saved/list']){
        const item=await call({url:path,method:'GET',body:null,contentType:''});
        if(item.status===200)menu[path]=await new Response(item.body).json();
      }
      await store('sqlite',result.db,menu);
    }
    const response=new Response(result.body,result);
    if(!response.ok || !response.headers.get('content-type')?.includes('application/json'))return response;
    const data=await response.json();
    for(const row of data.observations||[]){
      for(const key of ['audio_url','image_url']){
        const path=row[key];
        if(!path?.startsWith('/api/runs/'))continue;
        if(!media.has(path)){
          const file=await call({url:path,method:'GET',body:null,contentType:''},undefined);
          media.set(path,URL.createObjectURL(await new Response(file.body,file).blob()));
        }
        row[key]=media.get(path);
      }
    }
    return Response.json(data,{status:result.status});
  }
  // Serialize SQLite snapshots, including across the dashboard and 3D tabs.
  return (url,options)=>navigator.locks.request('canopy-sqlite',()=>request(url,options));
})() : window.fetch.bind(window);

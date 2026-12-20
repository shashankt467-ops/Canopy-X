// Dataset identifiers and imported cases are saved in local SQLite. Credentials stay on the server.
let inventQuote=null, inventBusy=false, inventMessage='', draftPrompt=null, latestDatasetId=null;
function renderInvent(panel){
 const card=document.createElement('section');
 card.className='glass card section';
 panel.prepend(card);
 card.innerHTML=`<div class="row"><h2>Adaption AI · Generate training cases</h2>
 <a href="https://adaptionlabs.ai/app/dashboard" target="_blank" rel="noopener">Adaption dashboard ↗</a></div>
 <div class="labfoot" id="adaption-account">
 <input type="password" placeholder="Adaption API key" aria-label="Adaption API key" autocomplete="off" maxlength="512" hidden>
 <button class="btn primary" hidden>Connect</button>
 <a href="https://adaptionlabs.ai/app/settings?tab=api_keys" target="_blank" rel="noopener">API keys ↗</a></div>
 <p id="account-status" role="status">Checking connection…</p>
 <label>Describe the wildlife training cases<textarea id="case-description" maxlength="3000" rows="5" disabled></textarea></label>
 <p>Adaption receives this description and the output format for the estimate and generation. Survey files stay local.</p>
 <details><summary>Required output format</summary><p id="adaption-format"></p></details>
 <div class="labfoot"><label>Examples <input type="number" min="1" max="500" value="${inventQuote?.rows||40}" style="width:5em;border:1px solid var(--stroke);padding:7px"></label>
 <button class="btn glass" data-task="estimate">Estimate credits</button>
 <button class="btn primary" data-task="generate" hidden>Generate</button></div>
 <p role="status"></p><div class="labfoot" id="invent-job" hidden><span></span>
 <button class="btn glass" data-task="status">Check status and import</button></div>`;
 const input=card.querySelector('input[type=number]'),message=card.querySelector('#invent-job').previousElementSibling;
 const key=card.querySelector('input[type=password]'),accountButton=card.querySelector('#adaption-account button');
 const accountStatus=card.querySelector('#account-status'),description=card.querySelector('textarea');
 let connected=false;
 async function account(action){
  accountButton.disabled=true;
  const body=JSON.stringify(action==='connect'?{key:key.value.trim()}:{});
  key.value='';
  accountStatus.textContent='Checking connection…';
  try{
   const res=await fetch('/api/adaption/account/'+action,{method:'POST',headers:{'X-Canopy':'local','Content-Type':'application/json'},body});
   if(res.status===403)throw Error('Open Canopy-X on 127.0.0.1 to connect securely.');
   const data=await res.json();
   if(!res.ok)throw Error(data.error);
   if(action!=='status'){
    inventQuote=null;inventMessage='';latestDatasetId=null;sessionStorage.removeItem('canopy-invent');
    return await account('status');
   }
   connected=data.connected;
   key.hidden=connected;
   accountButton.hidden=connected&&!data.personal;
   accountButton.textContent=connected?'Disconnect':'Connect';
   accountStatus.textContent=connected?(data.personal?'Connected · session lasts up to four hours':'Server API key configured'):
    'Paste your replacement key here. Canopy-X holds it in server memory for up to four hours.';
   description.value=draftPrompt??data.prompt;
   card.querySelector('#adaption-format').textContent=data.format;
  }catch(error){accountStatus.textContent=error.message}
  finally{accountButton.disabled=false;refresh()}
 }
 accountButton.onclick=()=>account(connected?'disconnect':'connect');
 key.onkeydown=e=>{if(e.key==='Enter')accountButton.click()};
 const generate=card.querySelector('[data-task=generate]'),job=card.querySelector('#invent-job');
 function refresh(){
  const current=latestDatasetId;
  job.hidden=!current;
  job.querySelector('span').textContent=current?'Latest dataset · '+current:'';
  message.textContent=inventMessage;
  generate.hidden=!inventQuote;
  if(inventQuote)generate.textContent=`Generate ${inventQuote.rows} cases · ~${inventQuote.credits} credits`;
  for(const control of card.querySelectorAll('[data-task],input[type=number],textarea'))control.disabled=inventBusy||!connected;
  accountButton.disabled=inventBusy;
 }
 async function loadSavedJob(){
  try{
   const res=await fetch('/api/adaption/saved');
   if(res.ok){
    const data=await res.json();
    if(data.latest_job?.id){
     latestDatasetId=data.latest_job.id;
     sessionStorage.removeItem('canopy-invent');
     if(card.isConnected)refresh();
     return;
    }
   }
  }catch{}
  // One-time migration from legacy browser sessionStorage.
  const legacy=sessionStorage.getItem('canopy-invent');
  if(legacy && /^[a-zA-Z0-9_-]{1,128}$/.test(legacy)){
   latestDatasetId=legacy;
   if(card.isConnected)refresh();
   try{
    const res=await fetch('/api/adaption/saved/job',{method:'POST',headers:{'X-Canopy':'local','Content-Type':'application/json'},body:JSON.stringify({id:legacy})});
    if(res.ok)sessionStorage.removeItem('canopy-invent');
   }catch{}
  }
 }
 input.oninput=()=>{inventQuote=null;inventMessage='';refresh()};
 description.oninput=()=>{draftPrompt=description.value;input.oninput()};
 refresh();
 loadSavedJob();
 account('status');
 card.onclick=async event=>{
  const task=event.target.dataset.task;
  if(!task||inventBusy)return;
  if(task==='estimate'&&(!input.reportValidity()||!input.value))return;
  const payload=task==='estimate'?{rows:Number(input.value),prompt:description.value}:
    task==='generate'?{quote:inventQuote.quote}:{id:latestDatasetId};
  inventBusy=true;inventMessage='Contacting Adaption…';refresh();
  try{
   const headers={'X-Canopy':'local','Content-Type':'application/json'};
   const response=await fetch('/api/adaption/invent/'+task,{method:'POST',headers,body:JSON.stringify(payload)});
   if(response.status===403)throw Error('Live generation requires the local Connect Adaption.cmd session.');
   const data=await response.json();
   if(!response.ok)throw Error(data.error);
   if(task==='estimate'){
    inventQuote=data;
    inventMessage='Estimate valid for 10 minutes. Generate starts a job and uses account credits.';
   }else{
    latestDatasetId=data.id;
    sessionStorage.removeItem('canopy-invent');
    inventQuote=null;
    const parts=['Adaption job · '+data.status];
    if(data.progress){
     const bits=[];
     if(data.progress.percent!=null)bits.push(data.progress.percent+'%');
     if(data.progress.processed_rows!=null&&data.progress.total_rows!=null)bits.push(`${data.progress.processed_rows}/${data.progress.total_rows} rows`);
     else if(data.progress.processed_rows!=null)bits.push(`${data.progress.processed_rows} rows`);
     if(bits.length)parts.push(bits.join(' · '));
    }
    if(data.updated_at){
     const updated=new Date(data.updated_at);
     if(!Number.isNaN(updated.getTime()))parts.push('updated '+updated.toLocaleTimeString());
    }
    if(data.error)parts.push(data.error);
    inventMessage=parts.join(' · ');
    if(data.status==='succeeded'){
     const body=new FormData();body.append('dataset',data.id);
     const download=await fetch('/api/adaption',{method:'POST',headers:{'X-Canopy':'local'},body});
     const result=await download.json();
     if(!download.ok)throw Error(result.error);
     const parsed=decodeCases(JSON.stringify(result.cases));
     inventMessage=`Imported ${parsed.length} labelled cases. Check the training source and accepted count below.`;
     applyCases(parsed,'Adaption Labs',data.id,data.id);
    }
   }
  }catch(err){inventMessage=err.message}
  finally{
   inventBusy=false;
   if(card.isConnected)refresh();
   else if(mode==='lab')lab();
  }
 };
}

let geminiBusy=false, geminiMessage='', geminiDraftPrompt=null, geminiModel=null;
function renderGemini(panel){
 const card=document.createElement('section');
 card.className='glass card section';
 panel.prepend(card);
 card.innerHTML=`<div class="row"><h2>Gemini · Generate training cases</h2>
 <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Get API key ↗</a></div>
 <div class="labfoot" id="gemini-account">
 <input type="password" placeholder="Gemini API key" aria-label="Gemini API key" autocomplete="off" maxlength="512" hidden>
 <button class="btn primary" hidden>Connect</button></div>
 <p id="gemini-account-status" role="status">Checking connection…</p>
 <label>Describe the wildlife training cases<textarea id="gemini-prompt" maxlength="3000" rows="4" disabled></textarea></label>
 <p>Calls Gemini directly for structured JSONL cases (usually finishes in seconds) and saves them straight into canopy.sqlite3. Survey files stay local.</p>
 <div class="labfoot">
 <label>Model <input id="gemini-model" list="gemini-models" style="width:13em;border:1px solid var(--stroke);padding:7px"></label>
 <datalist id="gemini-models"></datalist>
 <label>Examples <input id="gemini-rows" type="number" min="1" max="200" value="40" style="width:5em;border:1px solid var(--stroke);padding:7px"></label>
 <button class="btn primary" id="gemini-generate">Generate with Gemini</button></div>
 <p id="gemini-status" role="status"></p>`;
 const keyInput=card.querySelector('#gemini-account input');
 const accountBtn=card.querySelector('#gemini-account button');
 const accountStatus=card.querySelector('#gemini-account-status');
 const promptEl=card.querySelector('#gemini-prompt');
 const modelEl=card.querySelector('#gemini-model');
 const modelList=card.querySelector('#gemini-models');
 const rowsEl=card.querySelector('#gemini-rows');
 const genBtn=card.querySelector('#gemini-generate');
 const statusEl=card.querySelector('#gemini-status');
 let connected=false;
 function refresh(){
  statusEl.textContent=geminiMessage;
  for(const control of [promptEl,modelEl,rowsEl,genBtn])control.disabled=geminiBusy||!connected;
  accountBtn.disabled=geminiBusy;
 }
 async function account(action){
  accountBtn.disabled=true;
  const body=JSON.stringify(action==='connect'?{key:keyInput.value.trim()}:{});
  keyInput.value='';
  accountStatus.textContent='Checking connection…';
  try{
   const res=await fetch('/api/gemini/account/'+action,{method:'POST',headers:{'X-Canopy':'local','Content-Type':'application/json'},body});
   if(res.status===403)throw Error('Open Canopy-X on 127.0.0.1 to connect securely.');
   const data=await res.json();
   if(!res.ok)throw Error(data.error);
   if(action!=='status'){
    geminiMessage='';
    return await account('status');
   }
   connected=data.connected;
   keyInput.hidden=connected;
   accountBtn.hidden=connected&&!data.personal;
   accountBtn.textContent=connected?'Disconnect':'Connect';
   accountStatus.textContent=connected?(data.personal?'Connected · session lasts up to four hours':'Server GEMINI_API_KEY configured'):
    'Paste your Gemini API key here. Canopy-X holds it in server memory for up to four hours.';
   promptEl.value=geminiDraftPrompt??data.prompt;
   modelEl.value=geminiModel??data.default_model;
   modelList.replaceChildren(...(data.models||[]).map(m=>new Option(m,m)));
  }catch(err){accountStatus.textContent=err.message}
  finally{accountBtn.disabled=false;refresh()}
 }
 accountBtn.onclick=()=>account(connected?'disconnect':'connect');
 keyInput.onkeydown=e=>{if(e.key==='Enter')accountBtn.click()};
 promptEl.oninput=()=>{geminiDraftPrompt=promptEl.value};
 modelEl.oninput=()=>{geminiModel=modelEl.value};
 genBtn.onclick=async()=>{
  if(geminiBusy||!rowsEl.reportValidity())return;
  geminiBusy=true;
  geminiMessage='Generating cases with Gemini…';
  refresh();
  try{
   const res=await fetch('/api/gemini/generate',{
    method:'POST',
    headers:{'X-Canopy':'local','Content-Type':'application/json'},
    body:JSON.stringify({rows:Number(rowsEl.value),prompt:promptEl.value,model:modelEl.value.trim()})
   });
   if(res.status===403)throw Error('Open Canopy-X on 127.0.0.1 to generate cases.');
   const data=await res.json();
   if(!res.ok)throw Error(data.error);
   const parsed=decodeCases(JSON.stringify(data.cases));
   geminiMessage=`Saved ${parsed.length} valid cases (of ${data.raw_count}) with ${data.model} to canopy.sqlite3.`;
   applyCases(parsed,'Gemini',`Gemini · ${data.model}`,data.id);
  }catch(err){geminiMessage=err.message}
  finally{
   geminiBusy=false;
   if(card.isConnected)refresh();
   else if(mode==='lab')lab();
  }
 };
 refresh();
 account('status');
}

// A separate, local triage experiment. Only the bundled baseline supplies labels.
const adaptionLab = (() => {
 const codes = ['KNOWN','UNKNOWN_CANDIDATE','AMBIGUOUS','NOISE'];
 const fields = ['snr_db','min_cosine_distance','eco_plausibility','has_audio','has_image'];
 const scales = [25, .4, 1, 2, 2];
 let training, held, additions, origin, mock, rejected;

 function features(row){
  return Object.fromEntries(fields.map(key=>[key,row[key]??null]));
 }
 function signature(row){return JSON.stringify(features(row))}
 function distance(a,b){
  return fields.reduce((sum,key,i)=>{
   const x=a[key], y=b[key];
   if(x==null || y==null)return sum+(x===y?0:.25);
   return sum+Math.min(1,Math.abs(x-y)/scales[i])**2;
  },0);
 }
 function predict(row,examples){
  const top=examples.map(item=>({item,d:distance(row,item)}))
   .sort((a,b)=>a.d-b.d).slice(0,5);
  const votes=new Map();
  for(const {item,d} of top)votes.set(item.status,(votes.get(item.status)||0)+1/(.01+d));
  const status=[...votes].sort((a,b)=>b[1]-a[1])[0][0];
  return top.find(entry=>entry.item.status===status);
 }
 function measure(examples,tests=held){
  let correct=0, found=0, alerts=0, unknown=0;
  for(const row of tests){
   const guess=predict(row,examples).item.status;
   if(guess===row.status)correct++;
   if(row.status==='UNKNOWN_CANDIDATE'){
    unknown++;
    if(guess===row.status)found++;
   }else if(guess==='UNKNOWN_CANDIDATE')alerts++;
  }
  return [correct+'/'+tests.length,found+'/'+unknown,alerts+'/'+(tests.length-unknown)];
 }
 function reset(){
  origin='Local simulation';
  additions=mock;
  rejected=0;
 }
 function init(rows){
  training=[]; held=[]; mock=[];
  for(const status of codes){
   const group=rows.filter(r=>r.status===status);
   group.forEach((row,i)=>(i%4===0?held:training).push(row));
  }
  const seen=new Set(rows.map(signature));
  for(const row of training){
   if(row.status==='KNOWN')continue;
   for(const change of [{eco_plausibility:null},{has_image:false},{snr_db:row.snr_db-1}]){
    const item={...features(row),...change,status:row.status};
    if(!seen.has(signature(item)))mock.push(item);
    seen.add(signature(item));
   }
  }
  reset();
 }
 function load(parsed,source){
  const seen=new Set([...training,...held].map(signature));
  const accepted=[];
  for(const entry of parsed){
   let value;
   try{value=JSON.parse(entry.question)}catch{continue}
   if(!value || !codes.includes(entry.status) || !entry.explanation)continue;
   if(!['has_audio','has_image'].every(k=>typeof value[k]==='boolean'))continue;
   if(!value.has_audio && !value.has_image)continue;
   const valid=(key,min,max)=>value[key]===null ||
    (Number.isFinite(value[key]) && value[key]>=min && value[key]<=max);
   if(!valid('snr_db',-100,150)||!valid('min_cosine_distance',0,2)||!valid('eco_plausibility',0,1))continue;
   if(seen.has(signature(value)))continue;
   seen.add(signature(value));
   accepted.push({...features(value),status:entry.status,reason:entry.explanation});
  }
  if(!accepted.length){origin=source;additions=[];rejected=parsed.length;return false}
  additions=accepted;origin=source;rejected=parsed.length-accepted.length;
  return true;
 }
 function assist(row){
  if(!training || !additions.length || !codes.includes(row.status))return '';
  const {item,d}=predict(row,additions);
  const actions={
   KNOWN:'Compare the strongest match with a verified local example.',
   UNKNOWN_CANDIDATE:'Check another sensor and rule out recurring equipment noise.',
   AMBIGUOUS:'Check competing labels and collect a clearer observation.',
   NOISE:'Inspect the recording for wind and device interference.'
  };
  const evidence=[row.snr_db!=null?'SNR '+Number(row.snr_db).toFixed(1)+' dB':'',
   row.min_cosine_distance!=null?'reference distance '+row.min_cosine_distance.toFixed(3):'',
   !row.has_image?'image missing':'',!row.has_audio?'audio missing':''].filter(Boolean);
  return `<details><summary>Review guidance · ${esc(origin)}</summary>
   <p>${esc(evidence.join(' · '))}</p><p>${actions[row.status]}</p>
   ${d<.15 && item.reason && item.status===row.status?`<p>Similar training example · ${esc(item.reason)}</p>`:''}</details>`;
 }
 function render(panel){
  const section=document.createElement('section');
  section.className='glass card section';
  const tableRow=(title,examples,tests)=>`<tr><th>${title}</th>${measure(examples,tests).map(value=>`<td>${value}</td>`).join('')}</tr>`;
  const stress=held.map(row=>({...row,eco_plausibility:null,snr_db:row.snr_db-6}));
  const augmented=training.concat(additions);
  section.innerHTML=`<h2>Adaption AI · Triage experiment</h2>
   <p>${esc(origin)} · ${training.length} baseline examples · ${additions.length} added · ${held.length} held out · ${rejected} rejected</p>
   <div class="wide"><table><thead><tr><th>Training set</th><th>Correct decisions</th><th>Unknowns found</th><th>False alerts</th></tr></thead>
   <tbody>${tableRow('Baseline',training)}${tableRow('Augmented',augmented)}
   ${tableRow('Baseline · stress',training,stress)}${tableRow('Augmented · stress',augmented,stress)}</tbody></table></div>
   <small>Stress test removes ecological context and lowers SNR by 6 dB while retaining the original labels.</small>
   <p>Both runs use the same held-out synthetic observations. The local classifier votes across five similar examples. Scores measure agreement with mock decisions.</p>
   <div class="labfoot"><button class="btn glass" id="seed-export">Download training seeds</button><button class="btn glass" id="reset-experiment">Use local simulation</button></div>
   <details><summary>Generate examples with Adaption</summary><p>Upload the seeds in Adaptive Data. Use the instruction below, then load the resulting JSONL or sync cases in Field review practice.</p>
   <p>Generate diverse rare wildlife, interference, missing image, missing metadata and conflicting evidence cases. Preserve the instruction as a JSON string with exactly snr_db, min_cosine_distance, eco_plausibility, has_audio and has_image. Use numbers or null for measurements and booleans for availability. Start each response with KNOWN, UNKNOWN_CANDIDATE, AMBIGUOUS or NOISE, followed by an evidence-based explanation and one field check. Avoid exact copies.</p></details>`;
  panel.prepend(section);
  section.querySelector('#reset-experiment').onclick=()=>{
   reset();activeCases=null;casesRun=null;localStorage.removeItem('canopy-cases-v1');
   canopyFetch('/api/adaption/saved/clear',{method:'POST',headers:{'X-Canopy':'local'}}).catch(()=>{});
   cases=practiceDefaults;caseSource='Local examples';caseIndex=score=0;answered=false;
   if(runId==='cases')changeRun(bundle.run_order[0]);
   lab();
  };
  section.querySelector('#seed-export').onclick=()=>{
   const lines=training.map(row=>JSON.stringify({instruction:signature(row),response:row.status+' — '+row.field_brief}));
   const link=document.createElement('a');
   link.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'application/x-ndjson'}));
   link.download='canopy-training-seeds.jsonl';link.click();
   setTimeout(()=>URL.revokeObjectURL(link.href),2000);
  };
 }
 function summary(){
  if(!activeCases)return '';
  const baseline=measure(training),updated=measure(training.concat(additions));
  const avg=key=>{
   const vals=additions.map(r=>r[key]).filter(Number.isFinite);
   return vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;
  };
  const snr=avg('snr_db'),dist=avg('min_cosine_distance'),eco=avg('eco_plausibility');
  const both=additions.filter(r=>r.has_audio&&r.has_image).length;
  const audioOnly=additions.filter(r=>r.has_audio&&!r.has_image).length;
  const imageOnly=additions.filter(r=>!r.has_audio&&r.has_image).length;
  return `<section class="glass card section" id="training-summary">
   <div class="row"><h2>${esc(activeCases.source)} · Training cases</h2><a href="#lab">Field Lab ↗</a></div>
   <p>${esc(activeCases.name)} · ${esc(new Date(activeCases.time).toLocaleString())}</p>
   <p>${cases.length} labelled cases · ${additions.length} added to training · ${rejected} practice only</p>
   ${additions.length?`<div class="readings"><div><small>Avg SNR</small><strong>${snr==null?'—':snr.toFixed(1)+' dB'}</strong></div><div><small>Avg ref distance</small><strong>${dist==null?'—':dist.toFixed(3)}</strong></div><div><small>Avg ecology</small><strong>${eco==null?'—':Math.round(eco*100)+'%'}</strong></div><div><small>Modalities</small><strong>${both} A+I · ${audioOnly} A · ${imageOnly} I</strong></div></div>`:''}
   <div class="labfoot">${codes.map(code=>`<span>${byStatus(code)} ${cases.filter(c=>c.status===code).length}</span>`).join('')}</div>
   ${additions.length?`<p>Mock holdout · Correct decisions ${baseline[0]} → ${updated[0]} · Unknowns found ${baseline[1]} → ${updated[1]} · False alerts ${baseline[2]} → ${updated[2]}</p>`:'<p>These cases lack new valid feature records. Training scores are unchanged.</p>'}
   <small>${runId==='cases'?'Dashboard charts above are displaying this active training dataset. Switch the dataset selector to Baseline to return to the synthetic survey.':'Select this training dataset in the dataset selector above to inspect it in the dashboard.'}</small>
   <details><summary>Inspect imported cases</summary>${cases.map((c,i)=>`<p><button class="btn glass" data-case-index="${i}">CASE_${String(i+1).padStart(3,'0')}</button> ${byStatus(c.status)} ${esc(c.question)}<br>${esc(c.explanation)}</p>`).join('')}</details></section>`;
 }
 return {init,render,assist,load,summary};
})();

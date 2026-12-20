'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const esc=x=>String(x??'').replace(/[&<>"']/g,g=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[g]));
const pretty=x=>String(x||'Unspecified').replace(/^sp_[a-z]_/,'').replace(/_/g,' ').replace(/\b\w/g,s=>s.toUpperCase());
const icon=(name,size=18)=>`<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${ICONS[name].map(([kind,props])=>`<${kind} ${Object.entries(props).map(([k,v])=>`${k}="${v}"`).join(' ')}/>`).join('')}</svg>`;
const statusMap={
 KNOWN:['Known','Bird','#b3f6b4'],UNKNOWN_CANDIDATE:['Unknown candidates','Radar','#ffbe72'],AMBIGUOUS:['Ambiguous','CircleHelp','#b7acf9'],NOISE:['Noise','Waves','#77cced'],SKIPPED:['No signal','TriangleAlert','#acb9bd']
};
const runNames=['Baseline','Renamed labels','Resampled audio','Class imbalance','Missing data','Noise shift · −6 dB','Unlabelled'];
const TRIAGE=Object.keys(statusMap), main=$('#main'),modal=$('#modal');
let savedRuns=[];
let bundle,run,rows,clusters,runId,localRun,casesRun=null,wildlifeCatalog=[],mode,filter='ALL',query='',habitat='',page=0,selected=0,activeGroup=0,clusterPreviewIdx=0,chartMode='time',cases=[],caseIndex=0,score=0,answered=false,urls=[],toastTimer;
const count=k=>rows.filter(r=>r.status===k).length;
const groupBy=(key,list=rows)=>[...new Set(list.map(o=>o[key]).filter(x=>x!=null&&x!==''))];
const percent=x=>x==null?'—':Math.round(100*x)+'%';
const fmt=(x,units='',p=1)=>x==null||!Number.isFinite(+x)?'—':Number(x).toFixed(p)+units;
const hour=h=>h==null?'—':String(h).padStart(2,'0')+':00';
const label=r=>r.status==='KNOWN'?pretty(r.nearest_known_label):({UNKNOWN_CANDIDATE:'Unfamiliar pattern',AMBIGUOUS:'Needs review',NOISE:'Background noise',SKIPPED:'Missing evidence'}[r.status]);
const byStatus=k=>`<span class="tag" style="--accent:${statusMap[k][2]}"><b></b>${k==='UNKNOWN_CANDIDATE'?'Candidate':statusMap[k][0]}</span>`;
const displayGroup=c=>'Cluster '+String(clusters.indexOf(c)+1).padStart(2,'0');
const media=r=>`${r.has_audio?icon('Mic',16):''}${r.has_image?icon('Camera',16):''}${!r.has_audio&&!r.has_image?(r.peak_freq_hz?icon('AudioLines',16):'—'):''}`;
function toast(msg){clearTimeout(toastTimer);$('#toast').textContent=msg;$('#toast').classList.add('on');toastTimer=setTimeout(()=>$('#toast').classList.remove('on'),3800)}
function nearestDemoRef(feats,status){
 const pool=(bundle?.runs?.v0_baseline?.observations||[]).filter(o=>o.audio_url&&o.image_url);
 if(!pool.length)return null;
 const same=pool.filter(o=>o.status===status);
 const list=same.length?same:pool;
 const pairs=[['snr_db',25],['min_cosine_distance',.4],['eco_plausibility',1]];
 let best=list[0],bestDist=Infinity;
 for(const cand of list){
  let sum=0,used=0;
  for(const [k,scale] of pairs){
   const a=feats[k],b=cand[k];
   if(Number.isFinite(a)&&Number.isFinite(b)){sum+=Math.min(1,Math.abs(a-b)/scale)**2;used++}
  }
  const score=used?sum/used:1;
  if(score<bestDist){bestDist=score;best=cand}
 }
 return best;
}
function clusterCaseRecords(list){
 const candidates=list.filter(o=>o.status==='UNKNOWN_CANDIDATE');
 const dist=(a,b)=>{
  let sum=0,used=0;
  for(const [k,s] of [['snr_db',25],['min_cosine_distance',.4],['eco_plausibility',1]]){
   if(Number.isFinite(a[k])&&Number.isFinite(b[k])){sum+=Math.min(1,Math.abs(a[k]-b[k])/s)**2;used++}
  }
  if(a.has_audio!==b.has_audio){sum+=.36;used++}
  if(a.has_image!==b.has_image){sum+=.36;used++}
  return used?Math.sqrt(sum/used):1;
 };
 const pairDists=[];
 for(let i=0;i<candidates.length;i++)for(let j=i+1;j<candidates.length;j++)pairDists.push(dist(candidates[i],candidates[j]));
 pairDists.sort((a,b)=>a-b);
 const cut=pairDists.length?Math.min(.68,Math.max(.28,pairDists[Math.floor(pairDists.length*.45)])):.45;
 const parent=candidates.map((_,i)=>i);
 const find=x=>parent[x]===x?x:(parent[x]=find(parent[x]));
 for(let i=0;i<candidates.length;i++)for(let j=i+1;j<candidates.length;j++)if(dist(candidates[i],candidates[j])<=cut)parent[find(i)]=find(j);
 const map=new Map();
 candidates.forEach((o,i)=>{const r=find(i);if(!map.has(r))map.set(r,[]);map.get(r).push(o)});
 return [...map.values()].filter(g=>g.length>=2).sort((a,b)=>b.length-a.length).map((members,idx)=>{
  const cid='CANDIDATE_'+idx;
  members.forEach(m=>{m.cluster_id=cid});
  const avg=k=>{const v=members.map(m=>m[k]).filter(Number.isFinite);return v.length?v.reduce((a,b)=>a+b,0)/v.length:null};
  const meanDist=avg('min_cosine_distance')??0,meanSnr=avg('snr_db'),meanEco=avg('eco_plausibility')??.5;
  const habitats=[...new Set(members.map(m=>m.habitat).filter(Boolean))];
  const sizeComp=Math.min(1,members.length/8);
  const spreadComp=Math.min(1,habitats.length/3);
  const novComp=Math.min(1,Math.max(.15,meanDist));
  const qualComp=Math.min(1,Math.max(.15,meanSnr!=null?(meanSnr+5)/35:meanEco));
  const score=Math.min(1,0.3*sizeComp+0.2*spreadComp+0.3*novComp+0.2*qualComp);
  return {
   cluster_id:cid,size:members.length,priority_score:score,priority_score_100:Math.round(score*100),
   priority_components:{
    cluster_size:Number(sizeComp.toFixed(4)),
    modality_spread:Number(spreadComp.toFixed(4)),
    novelty_margin:Number(novComp.toFixed(4)),
    quality_score:Number(qualComp.toFixed(4))
   },
   habitats,sensors:[...new Set(members.map(m=>m.sensor).filter(Boolean))],
   member_ids:members.map(m=>m.obs_id),novelty_margin:meanDist,
   mean_snr_db:meanSnr,mean_min_cosine_distance:meanDist,
   summary:`${members.length} similar UNKNOWN_CANDIDATE cases grouped by feature proximity (${habitats.join(', ')}). Mean ref distance: ${meanDist.toFixed(3)}${meanSnr!=null?', mean SNR: '+meanSnr.toFixed(1)+' dB':''}.`,
   next_check:'Review the synthesized recordings and compare reference distance and SNR across members.'
  };
 });
}
function matchWildlifeRef(c,status,index){
 if(!wildlifeCatalog.length)return null;
 const spNorm=String(c?.species||'').trim().toLowerCase();
 const habNorm=String(c?.habitat||'').trim().toLowerCase();
 let pool=[];
 if(status==='NOISE'){
  pool=wildlifeCatalog.filter(w=>w.species==='Ambient interference'&&w.audio_url);
 }else if(status==='KNOWN'){
  if(spNorm)pool=wildlifeCatalog.filter(w=>w.species.toLowerCase()===spNorm&&w.image_url&&w.audio_url);
  if(!pool.length)pool=wildlifeCatalog.filter(w=>!['Unidentified signal','Ambient interference'].includes(w.species)&&w.image_url&&w.audio_url);
 }else{
  pool=wildlifeCatalog.filter(w=>w.species==='Unidentified signal'&&w.image_url&&w.audio_url);
 }
 if(!pool.length)pool=wildlifeCatalog.filter(w=>w.image_url&&w.audio_url);
 if(!pool.length)return null;
 if(habNorm){
  const habPool=pool.filter(w=>w.habitat.toLowerCase()===habNorm);
  if(habPool.length)pool=habPool;
 }
 return pool[index%pool.length];
}
function buildCasesRun(dataset){
 const effectiveId=dataset?.id||(dataset?.source==='Imported JSONL'?'local-jsonl':'configured-dataset');
 const list=(dataset?.cases||[]).map((c,i)=>{
  let feats={};
  try{const parsed=JSON.parse(c.question);if(parsed&&typeof parsed==='object')feats=parsed}catch{}
  const hasAudio=Boolean(feats.has_audio),hasImage=Boolean(feats.has_image);
  const wRef=matchWildlifeRef(c,c.status,i);
  const demoRef=nearestDemoRef(feats,c.status);
  const refSpecies=c.species||wRef?.species||(c.status==='KNOWN'?'Reference match':c.status==='NOISE'?'Ambient interference':'Unidentified signal');
  const refHabitat=c.habitat||wRef?.habitat||(hasAudio&&hasImage?'Audio + Image':hasAudio?'Audio only':hasImage?'Image only':'Text only');
  const refHour=Number.isInteger(c.hour)?c.hour:(Number.isInteger(wRef?.hour)?wRef.hour:null);
  const imgUrl=hasImage?(c.image_url||wRef?.image_url||demoRef?.image_url||null):null;
  const audUrl=hasAudio?(c.audio_url||wRef?.audio_url||`/api/adaption/saved/${encodeURIComponent(effectiveId)}/audio/${i}`):null;
  const isRealAudio=Boolean(hasAudio&&(c.audio_url||wRef?.audio_url));
  const isRealImage=Boolean(hasImage&&(c.image_url||wRef?.image_url));
  return {
   obs_id:`CASE_${String(i+1).padStart(3,'0')}`,
   status:c.status,
   nearest_known_label:refSpecies,
   confidence:null,
   cluster_id:null,
   priority_score:0,
   sensor:c.sensor||wRef?.sensor||dataset.source,
   habitat:refHabitat,
   hour:refHour,
   peak_freq_hz:hasAudio?(demoRef?.peak_freq_hz??null):null,
   snr_db:Number.isFinite(feats.snr_db)?feats.snr_db:null,
   min_cosine_distance:Number.isFinite(feats.min_cosine_distance)?feats.min_cosine_distance:null,
   eco_plausibility:Number.isFinite(feats.eco_plausibility)?feats.eco_plausibility:null,
   cluster_xy:Number.isFinite(feats.min_cosine_distance)&&Number.isFinite(feats.eco_plausibility)?[feats.min_cosine_distance,feats.eco_plausibility]:null,
   has_audio:hasAudio,
   has_image:hasImage,
   audio_url:audUrl,
   generated_audio:hasAudio&&!isRealAudio,
   real_media_credit:c.media_credit||(isRealImage||isRealAudio?`${wRef?.origin||'iNaturalist'} ${wRef?.license||'CC0'}`:null),
   image_url:imgUrl,
   xai_image_url:isRealImage?null:(hasImage?(demoRef?.xai_image_url||null):null),
   ref_obs_id:c.ref_obs_id||wRef?.obs_id||demoRef?.obs_id||null,
   ref_obs_status:c.status,
   ref_obs_snr:demoRef?.snr_db??null,
   ref_obs_dist:demoRef?.min_cosine_distance??null,
   field_brief:c.explanation||'',
   hints:[`${dataset.source} case · ${dataset.name}`,refSpecies?`Label: ${refSpecies}`:''].filter(Boolean),
   boxes:[]
  };
 });
 const clusters=clusterCaseRecords(list);
 return {
  source:dataset.source,
  sample:dataset.name,
  observations:list,
  naturalist:{clusters},
  summary:`${dataset.name} · ${list.length} training cases (${dataset.source}) · ${clusters.length} candidate cluster${clusters.length===1?'':'s'}.`,
  warnings:[]
 };
}
function changeRun(id){
 if(id==='cases'&&!casesRun)id=bundle.run_order[0];
 runId=id;run=id==='local'?localRun:id==='cases'?casesRun:bundle.runs[id];rows=run.observations;clusters=[...run.naturalist.clusters].sort((a,b)=>b.priority_score_100-a.priority_score_100);
 selected=rows.findIndex(o=>o.status==='UNKNOWN_CANDIDATE');if(selected<0)selected=0;
 activeGroup=page=0;hourFilter=null;query=habitat='';filter='ALL';sessionStorage.setItem('sample',id==='local' && run.saved_id?'saved-'+run.saved_id:id);
}
function picker(){
 const options=[
  ...bundle.run_order.map((k,i)=>`<option ${k===runId?'selected':''} value="${k}">${runNames[i]}</option>`),
  ...(localRun?[`<option ${runId==='local'?'selected':''} value="local">${localRun.sample||(localRun.saved_id?'Saved #'+localRun.saved_id:'Imported files')}</option>`]:[]),
  ...(casesRun?[`<option ${runId==='cases'?'selected':''} value="cases">Training · ${esc(activeCases?.name||'Loaded dataset')}</option>`]:[]),
  ...savedRuns.filter(entry=>entry.id!==localRun?.saved_id).map(entry=>`<option value="saved-${entry.id}">Saved #${entry.id} · ${esc(entry.title)}</option>`)
 ];
 const badge=runId==='cases'?`Training dataset · ${esc(activeCases?.source||'Loaded')}`:runId==='local'?(run.sample?'Synthetic test':`Local analysis · ${rows.length} record${rows.length===1?'':'s'}`):'Synthetic demo';
 return `<div class="chooser"><label class="glass btn">${icon('Database',16)}<select aria-label="Select dataset" id="run">${options.join('')}</select>${icon('ChevronDown',16)}</label>
 <span class="source">${badge}</span></div>`
}
 let argusObserver;
function applyArgusReveal(){
 if(argusObserver)argusObserver.disconnect();
 const targets=[...main.querySelectorAll('.stats,.duo > .card,.section,.cluster-map,.workspace > .card,.workspace > .list')];
 const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
 targets.forEach((el,i)=>{
  el.classList.add('argus-reveal');
  el.style.setProperty('--stagger',`${Math.min(i,5)*55}ms`);
  if(reduce)el.classList.add('in');
 });
 if(reduce)return;
 argusObserver=new IntersectionObserver(entries=>{
  for(const e of entries){
   if(e.isIntersecting){e.target.classList.add('in');argusObserver.unobserve(e.target)}
  }
 },{threshold:.06,rootMargin:'0px 0px -20px 0px'});
 targets.forEach(el=>argusObserver.observe(el));
 // Safety guarantee: ensure above-the-fold and fast-scroll cards reveal smoothly even in headless captures.
 requestAnimationFrame(()=>setTimeout(()=>targets.forEach(el=>{
  const rect=el.getBoundingClientRect();
  if(rect.top<window.innerHeight*1.15)el.classList.add('in');
 }),90));
}
function initArgusMotion(){
 if(window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 let raf=0,tx=0,ty=0,sy=0;
 const commit=()=>{
  raf=0;
  document.documentElement.style.setProperty('--px',tx.toFixed(3));
  document.documentElement.style.setProperty('--py',ty.toFixed(3));
  document.documentElement.style.setProperty('--sy',String(Math.round(sy)));
 };
 window.addEventListener('pointermove',e=>{
  tx=(e.clientX/Math.max(1,window.innerWidth)-.5)*2;
  ty=(e.clientY/Math.max(1,window.innerHeight)-.5)*2;
  if(!raf)raf=requestAnimationFrame(commit);
 },{passive:true});
 window.addEventListener('scroll',()=>{
  sy=window.scrollY||0;
  if(!raf)raf=requestAnimationFrame(commit);
 },{passive:true});
}
function render(){
 mode=location.hash.slice(1)||'overview';if(!['overview','observations','clusters','lab'].includes(mode))mode='overview';
 document.body.dataset.view=mode;
 $$('nav a').forEach(a=>{if(a.hash==='#'+mode)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
 main.classList.remove('argus-view-enter');
 void main.offsetWidth;
 main.innerHTML=mode==='overview'?overview():`<div class="page-head"><h1>${({observations:'Observations',clusters:'Discovery clusters',lab:'Field lab'})[mode]}</h1>${mode==='lab'?'<span class="source">Reviewer training</span>':picker()}</div><div id="panel"></div>`;
 main.classList.add('argus-view-enter');
 if(mode==='observations')records();
 if(mode==='clusters'){groups();discoveryHistory();clusterMap()}
 if(mode==='lab')lab();
 $('#three').target='_blank';$('#three').rel='noopener';
 if($('#run'))$('#run').onchange=async e=>{try{await selectRun(e.target.value);render()}catch{toast('Could not open saved import.');render()}};
 if(mode==='overview'){chart();shiftPanel()}
 applyArgusReveal();
}
function overview(){
 const stats=runId==='cases'
  ?[['Layers3','Training cases',rows.length,'ALL','#dcefe8'],['Bird','Known matches',count('KNOWN'),'KNOWN','#b3f6b4'],['Radar','Unknown candidates',count('UNKNOWN_CANDIDATE'),'UNKNOWN_CANDIDATE','#ffbe72'],['Orbit','Clusters',clusters.length,'clusters','#c2afff']]
  :[['Layers3','Observations',rows.length,'ALL','#dcefe8'],['Bird','Known matches',count('KNOWN'),'KNOWN','#b3f6b4'],['Radar','Unknown candidates',count('UNKNOWN_CANDIDATE'),'UNKNOWN_CANDIDATE','#ffbe72'],['Orbit','Clusters',clusters.length,'clusters','#c2afff']];
 const chartLabels=runId==='cases'?['Modality','SNR bands']:['Hourly','Habitat'];
 const activityTitle=runId==='cases'?'Parameter breakdown':'Detection activity';
 return `<section class="hero"><div class="eyebrow"><b></b>Biodiversity observatory</div>
 <h1>Beyond the <em>Canopy</em></h1>
 ${picker()}</section>
 ${adaptionLab.summary()}
 <section class="stats glass">${stats.map(([i,name,n,key,col])=>`<button data-filter="${key}" style="--accent:${col}"><span class="stat-icon">${icon(i,24)}</span><span><span class="caption">${name}</span><strong>${n}</strong></span>${icon('ArrowUpRight',16)}</button>`).join('')}</section>
 <div class="duo">
 <section class="glass card"><div class="row"><h2>${icon('Activity',21)}${activityTitle}</h2><div class="seg">${['time','habitat'].map((k,i)=>`<button data-chart="${k}" aria-pressed="${chartMode===k}">${chartLabels[i]}</button>`).join('')}</div></div><div id="chart"></div></section>
 <section class="glass card"><div class="row"><h2>${icon('ChartPie',20)}Signal breakdown</h2><button class="circle" title="Show all observations" data-filter="ALL">${icon('ArrowUpRight')}</button></div>${donut()}</section>
 </div>
 <section class="section"><div class="row"><h2>${icon('Crosshair',21)}Investigation priorities</h2><a href="#clusters">View clusters ${icon('ArrowRight',16)}</a></div>
 <div class="priorities">${clusters.length?clusters.slice(0,2).map(priority).join(''):empty(runId==='cases'?'Training cases active':'No recurring candidates',runId==='cases'?'Open Observations to inspect each case or switch the dataset selector back to Baseline.':'Open observations to inspect single detections.')}</div></section>
 ${runId==='local'?importSummary()+fieldEvaluation()+evaluation():''}${runId==='cases'?'':distribution()}`
}
function distribution(){
 const known=rows.filter(r=>r.status==='KNOWN'&&r.nearest_known_label);
 if(!known.length)return '';
 const sites=groupBy('habitat',known).slice(0,5);
 const species=groupBy('nearest_known_label',known).map(name=>({name,list:known.filter(r=>r.nearest_known_label===name)})).sort((a,b)=>b.list.length-a.list.length);
 return `<section class="glass card section"><div class="row"><h2>${icon('Trees')}Reference matches by habitat</h2><button class="circle" data-filter="KNOWN" title="All matches">${icon('ArrowUpRight')}</button></div>
 <div class="wide"><table><thead><tr><th>Reference</th>${sites.map(site=>`<th>${esc(pretty(site))}</th>`).join('')}<th>All sites</th></tr></thead><tbody>
 ${species.slice(0,12).map(({name,list})=>`<tr><td><button data-species="${esc(name)}">${esc(pretty(name))} ${icon('ChevronRight',14)}</button></td>${sites.map(site=>{const n=list.filter(r=>r.habitat===site).length;return `<td><span style="background:rgba(143,229,158,${.04+.32*n/list.length})">${n}</span></td>`}).join('')}<td>${list.length}</td></tr>`).join('')}</tbody></table></div>
 <small>Up to 12 labels and 5 habitats shown. Counts include reference records. Sampling effort varies by site.</small></section>`
}

// Evaluation uses the optional truth column only after all predictions have been made.
function fieldEvaluation(){
 const report=run.field_evaluation;
 if(!report)return '';
 const ratio=([hits,total])=>total?`${percent(hits/total)} (${hits}/${total})`:'— (0 eligible)';
 const table=metrics=>`<div class="wide"><table><thead><tr><th>Evidence</th><th>Named species accuracy</th><th>Species macro F1</th><th>Unknown recall</th><th>Unknown precision</th><th>False alert rate</th><th>Skipped</th></tr></thead>
 <tbody>${['audio','image','combined'].map(mode=>[mode,metrics[mode]]).map(([mode,m])=>`<tr><th>${esc(pretty(mode))}</th><td>${ratio(m.species)}</td><td>${percent(m.macro_f1)}</td><td>${ratio(m.unknown_recall)}</td><td>${ratio(m.unknown_precision)}</td><td>${ratio(m.false_alerts)}</td><td>${m.skipped}</td></tr>`).join('')}</tbody></table></div>`;
 return `<section class="glass card section"><h2>Held-out field sites</h2><p>${report.observations.length} labelled observations. Each site's predictions use references and feature learning from other sites. Missing evidence counts as a skipped decision. A false alert is an unknown candidate raised on a non-unknown observation.</p>
 ${table(report.overall)}
 ${Object.entries(report.sites).map(([site,metrics])=>`<details><summary>${esc(site)}</summary>${table(metrics)}</details>`).join('')}
 <details><summary>Compare individual predictions</summary><div class="wide"><table><thead><tr><th>Site</th><th>Observation</th><th>Expert truth</th><th>Audio</th><th>Image</th><th>Combined</th></tr></thead><tbody>
 ${report.observations.map(r=>`<tr><td>${esc(r.site)}</td><td>${esc(r.obs_id)}</td><td>${esc(r.truth)}</td>${['audio','image','combined'].map(mode=>{const [status,label]=r.predictions[mode];return `<td>${esc(status==='KNOWN'?label:status)}</td>`}).join('')}</tr>`).join('')}</tbody></table></div></details></section>`
}
function evaluation(){
 const normalize=x=>String(x||'').toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ').trim();
 const tests=rows.filter(r=>r.truth&&!r.hints.some(h=>h.startsWith('Reference annotation · '))).map(r=>{
  const code=TRIAGE.find(k=>normalize(k)===normalize(r.truth));
  return {expected:code||'KNOWN', predicted:r.status, species:!code,
   exact:r.status==='KNOWN'&&normalize(r.nearest_known_label)===normalize(r.truth)};
 });
 if(!tests.length)return '';
 const species=tests.filter(t=>t.species);
 return `<section class="glass card section"><h2>${icon('ScanEye')}Held-out labels</h2>
 <p>These results cover the ${tests.length} labelled test ${tests.length===1?'row':'rows'} in this batch. Reference rows are excluded.</p>
 <div class="wide"><table><thead><tr><th>Decision</th><th>Expected</th><th>Predicted</th><th>Precision</th><th>Recall</th></tr></thead><tbody>
 ${TRIAGE.map(k=>{
  const expected=tests.filter(t=>t.expected===k).length,
        predicted=tests.filter(t=>t.predicted===k).length,
        correct=tests.filter(t=>t.expected===k&&t.predicted===k).length;
  if(!expected&&!predicted)return '';
  return `<tr><td>${statusMap[k][0]}</td><td>${expected}</td><td>${predicted}</td><td>${predicted?percent(correct/predicted):'—'}</td><td>${expected?percent(correct/expected):'—'}</td></tr>`
 }).join('')}</tbody></table></div>
 ${species.length?`<p>Exact name matches · ${species.filter(t=>t.exact).length} of ${species.length} named test ${species.length===1?'row':'rows'}</p>`:''}
 <small>Names count as known in the decision table. A dash means there are no cases to score. Use independent field data to estimate performance.</small></section>`
}
function importSummary(){return `<section class="glass card section"><h2>${icon('FileText')}Analysis log</h2><p>${esc(run.summary)}</p>${run.warnings.length?`<details><summary>${run.warnings.length} import note${run.warnings.length===1?'':'s'}</summary><ul>${run.warnings.map(w=>`<li>${esc(w)}</li>`).join('')}</ul></details>`:''}</section>`}
function donut(){
 let start=0;
 const arcs=TRIAGE.filter(k=>count(k)).map(k=>{let f=count(k)/rows.length*100,pad=Math.min(1.05,f*.2);
 const p=`<circle cx="100" cy="100" r="84" pathLength="100" stroke="${statusMap[k][2]}" stroke-width="19" fill="none" stroke-dasharray="${f-pad} ${100-f+pad}" stroke-dashoffset="${-start}" data-filter="${k}"><title>${statusMap[k][0]} · ${count(k)}</title></circle>`;start+=f;return p}).join('');
 return `<div class="breakdown"><div class="ring"><svg viewBox="0 0 200 200" aria-label="Observation outcomes">${arcs}</svg><div><strong>${rows.length}</strong>Total</div></div>
 <div class="legend">${TRIAGE.filter(k=>k!=='SKIPPED'||count(k)).map(k=>`<button data-filter="${k}" style="--accent:${statusMap[k][2]}"><b></b><span>${k==='UNKNOWN_CANDIDATE'?'Candidates':statusMap[k][0]}</span><strong>${count(k)}</strong><small>${percent(count(k)/rows.length)}</small></button>`).join('')}</div></div>`
}
function chart(){
 const legend=`<div class="keys"><span><b></b>All ${runId==='cases'?'cases':'observations'}</span><span><b></b>Candidates</span></div>`;
 if(runId==='cases'){
  if(chartMode==='time'){
   const keys=groupBy('habitat');
   const data=keys.map(k=>rows.filter(r=>r.habitat===k));
   const max=Math.max(1,...data.map(d=>d.length));
   $('#chart').innerHTML=legend+`<div class="habits">${keys.map((k,i)=>`<button data-hab="${esc(k)}"><span>${esc(k)}</span><span class="bar" style="width:${100*data[i].length/max}%"><span style="width:${100*data[i].filter(r=>r.status==='UNKNOWN_CANDIDATE').length/data[i].length}%"></span></span><strong>${data[i].length}</strong></button>`).join('')}</div>`;
  }else{
   const bands=[
    ['< 5 dB',r=>r.snr_db!=null&&r.snr_db<5],
    ['5–15 dB',r=>r.snr_db!=null&&r.snr_db>=5&&r.snr_db<15],
    ['15–25 dB',r=>r.snr_db!=null&&r.snr_db>=15&&r.snr_db<25],
    ['≥ 25 dB',r=>r.snr_db!=null&&r.snr_db>=25],
    ['No audio',r=>r.snr_db==null],
   ];
   const data=bands.map(([,fn])=>rows.filter(fn)).filter(list=>list.length);
   const labels=bands.filter(([,fn])=>rows.some(fn)).map(([name])=>name);
   const max=Math.max(1,...data.map(d=>d.length));
   $('#chart').innerHTML=legend+`<div class="habits">${labels.map((name,i)=>`<button data-filter="ALL"><span>${esc(name)}</span><span class="bar" style="width:${100*data[i].length/max}%"><span style="width:${100*data[i].filter(r=>r.status==='UNKNOWN_CANDIDATE').length/data[i].length}%"></span></span><strong>${data[i].length}</strong></button>`).join('')}</div>`;
  }
  return;
 }
 const time=chartMode==='time',keys=time?Array.from({length:24},(_,i)=>i):groupBy('habitat').slice(0,10);
 const data=keys.map(k=>rows.filter(r=>r[time?'hour':'habitat']===k));
 const series=[data.map(r=>r.length),data.map(list=>list.filter(r=>r.status==='UNKNOWN_CANDIDATE').length)];
 if(!series[0].some(Boolean)){$('#chart').innerHTML=empty('No matching metadata',time?'Include an hour or timestamp in your CSV.':'Include habitat in your CSV.');return}
 if(!time){$('#chart').innerHTML=legend+`<div class="habits">${keys.map((k,i)=>`<button data-hab="${esc(k)}"><span>${esc(pretty(k))}</span><span class="bar" style="width:${100*data[i].length/Math.max(...series[0])}%"><span style="width:${100*series[1][i]/data[i].length}%"></span></span><strong>${data[i].length}</strong></button>`).join('')}</div>`;return}
 const w=620,H=146,max=Math.max(4,Math.ceil(Math.max(...series[0])/4)*4),x=i=>27+i*(w-45)/23,y=n=>H+9-n*H/max;
 const line=a=>a.reduce((d,n,i)=>i?`${d} C${x(i-.53)} ${y(a[i-1])} ${x(i-.47)} ${y(n)} ${x(i)} ${y(n)}`:`M${x(i)} ${y(n)}`,'');
 $('#chart').innerHTML=legend+`<div class="plot"><svg viewBox="0 0 ${w} 184" preserveAspectRatio="none" role="img" aria-label="Hourly detection counts"><defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#a6f7bd" stop-opacity=".36"/><stop offset="1" stop-color="#a6f7bd" stop-opacity="0"/></linearGradient></defs>
 ${[0,1,2,3,4].map(i=>`<path d="M27 ${y(i*max/4)}H602" stroke="#ffffff20" stroke-dasharray="4 5"/><text x="2" y="${y(i*max/4)+4}">${i*max/4}</text>`).join('')}
 <path d="${line(series[0])} L602 155H27Z" fill="url(#fade)"/>
 ${series.map((a,i)=>`<path d="${line(a)}" fill="none" stroke="${i?'#ffbe72':'#aff5b3'}" stroke-width="${i?2:2.6}" stroke-linecap="round"/>`).join('')}
 ${[0,4,8,12,16,20,23].map(k=>`<text x="${x(k)}" text-anchor="middle" y="180">${hour(k)}</text>`).join('')}
 ${keys.map(k=>`<g class="point" data-hour="${k}"><rect x="${x(k)-12}" y="0" width="24" height="161" fill="transparent"/><path d="M${x(k)} 0V155" stroke="#ffffff80" stroke-dasharray="3 4"/><circle cx="${x(k)}" cy="${y(series[0][k])}" r="4" fill="#affaac"/></g>`).join('')}</svg><div class="tip"></div></div>`;
 $$('.point').forEach((p,i)=>{
 p.onpointerenter=()=>{let t=$('.tip');t.innerHTML=`${hour(i)} · ${series[0][i]} total · ${series[1][i]} candidate${series[1][i]===1?'':'s'}`;t.style.left=`${Math.max(0,Math.min(100*x(i)/w-19,51))}%`;t.hidden=false;t.style.display='block'};
 p.onpointerleave=()=>$('.tip').style.display='none'
 })
}
const empty=(a,b)=>`<div class="empty">${icon('SearchX',28)}<h3>${esc(a)}</h3><p>${esc(b)}</p></div>`;
const members=c=>rows.filter(r=>r.cluster_id===c.cluster_id);
function constellation(c){
 const list=members(c).slice(0,60);
 const coord=(r,i)=>r.umap_2d?.[i]??(i?(r.peak_freq_hz??r.priority_score):(r.snr_db??r.hour));
 const xs=list.map(o=>coord(o,0)||0),ys=list.map(o=>coord(o,1)||0);
 const pos=(a,i)=>12+56*(a[i]-Math.min(...a))/(Math.max(...a)-Math.min(...a)||1);
 return `<svg class="sky" viewBox="0 0 80 80" aria-label="Feature projection">${list.map((r,i)=>`<path d="M40 40L${pos(xs,i)} ${pos(ys,i)}" stroke="currentColor" opacity=".4"/><circle cx="${pos(xs,i)}" cy="${pos(ys,i)}" r="3.2" fill="currentColor"/>`).join('')}</svg>`
}
function priority(c,i){let n=groupBy("sensor",members(c)).length;return `<button data-group="${i}" class="glass priority ${mode==='clusters'&&i===activeGroup?'chosen':''}">${constellation(c)}<span><strong>${displayGroup(c)}</strong><small>${c.size} observations · ${n} sensor${n===1?'':'s'}</small></span><span class="rank">${c.priority_score_100}<small>Priority / 100</small></span>${icon('ChevronRight')}</button>`}

let hourFilter=null,caseSource='Local examples',activeCases=null,practiceDefaults=[];
function filtered(){
 return rows.filter(r=>(filter==='ALL'||r.status===filter)&&(!habitat||habitat===r.habitat)&&(hourFilter===null||r.hour===hourFilter)&&[r.obs_id,r.habitat,r.sensor,r.nearest_known_label,label(r),r.cluster_id,...(r.hints||[])].join(' ').toLowerCase().replaceAll('_',' ').includes(query.toLowerCase().trim().replaceAll('_',' ')))
}
function records(){
 $('#panel').innerHTML=`<div class="tools"><label class="search">${icon('Search')}<input placeholder="Search ID, label, habitat…" aria-label="Search observations" value="${esc(query)}"></label>
 <select id="filter" aria-label="Signal type">${['ALL',...TRIAGE].map(k=>`<option value="${k}" ${k===filter?'selected':''}>${k==='ALL'?'All signals':statusMap[k][0]}</option>`).join('')}</select>
 <select id="hab" aria-label="Filter by habitat"><option value="">All habitats</option>${groupBy('habitat').map(k=>`<option value="${esc(k)}" ${k===habitat?'selected':''}>${esc(pretty(k))}</option>`).join('')}</select>
 ${hourFilter!==null?`<button class="btn" data-filter="ALL">${hour(hourFilter)} ${icon('X',14)}</button>`:''}
 <button class="btn glass" data-action="export">${icon('Download',16)}Export CSV</button></div>
 <div class="workspace"><div class="glass list" id="list"></div><section class="glass card" id="inspect"></section></div>`;
 $('.search input').oninput=e=>{query=e.target.value;page=0;list()};
 $('#filter').onchange=e=>{filter=e.target.value;page=0;list()};
 $('#hab').onchange=e=>{habitat=e.target.value;page=0;list()};
 list()
}
function list(){
 const all=filtered(),slice=all.slice(page*10,page*10+10);
 if(!slice.includes(rows[selected]))selected=rows.indexOf(slice[0]);
 $('#list').innerHTML=`<div class="row listhead"><strong>${all.length} result${all.length===1?'':'s'}</strong><button data-filter="ALL">Clear filters</button></div>${slice.map(rowButton).join('')||empty('No records','Try clearing the filters.')}
 <div class="row listhead"><button class="circle" data-page="-1" title="Previous" ${page?'':'disabled'}>${icon('ChevronLeft')}</button><span>Page ${page+1} of ${Math.ceil(all.length/10)||1}</span><button class="circle" data-page="1" title="Next" ${all.length>(page+1)*10?'':'disabled'}>${icon('ChevronRight')}</button></div>`;
 inspect()
}
function rowButton(r){let i=rows.indexOf(r);return `<button class="record ${selected===i&&mode==='observations'?'chosen':''}" data-id="${i}"><span><strong>${esc(label(r))}</strong><small>${esc(r.obs_id)} · ${hour(r.hour)}</small></span><span class="mic">${media(r)}</span>${byStatus(r.status)}${icon('ChevronRight',15)}</button>`}
function inspect(){
 const r=rows[selected],box=$('#inspect');
 if(!r){box.innerHTML=empty('No selection','Choose an observation to see its evidence.');return}
 const group=clusters.findIndex(c=>c.cluster_id===r.cluster_id);
 const agreement=runId==='local'?percent(r.confidence):r.min_cosine_distance==null?'—':percent(1-r.min_cosine_distance);
 box.innerHTML=`<div class="row"><span class="eyebrow">${esc(r.obs_id)}</span>${byStatus(r.status)}</div>
 <h2 class="subject">${esc(label(r))}</h2><p>${esc(pretty(r.habitat))} · ${esc(r.sensor||'No sensor')} · ${hour(r.hour)}</p>
 <div class="readings">${(runId==='cases'
  ?[['Ref distance',fmt(r.min_cosine_distance,'',3)],['Modality',r.habitat||'—'],['SNR',fmt(r.snr_db,' dB')],['Ecology',percent(r.eco_plausibility)]]
  :[[runId==='local'?'Decision score':'Cosine similarity',agreement],['Peak',fmt(r.peak_freq_hz,' Hz',0)],['SNR',fmt(r.snr_db,' dB')],['Ecology',percent(r.eco_plausibility)]]
 ).map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')}</div>
 ${runId==='cases'&&(r.real_media_credit||r.generated_audio)?`<div class="hint">${r.real_media_credit?`Reference media: <strong>${esc(r.real_media_credit)}</strong>${r.ref_obs_id?' ('+esc(r.ref_obs_id)+')':''}. `:''}${r.generated_audio?'Audio synthesized locally from case SNR/status/distance.':''}</div>`:''}
 ${r.image_url?`<div class="row"><h3>${icon('Camera')}Visual evidence</h3>${r.xai_image_url?`<button id="saliency">Show gradient overlay</button>`:''}</div><div class="node-media"><img alt="Observation ${esc(r.obs_id)}" src="${esc(r.image_url)}"><span class="media-pill">${esc(pretty(r.habitat))} · ${hour(r.hour)}</span>${(r.boxes||[]).map(({coords:[a,b,c,d],name})=>`<span class="box" style="top:${a*100}%;left:${b*100}%;height:${(c-a)*100}%;width:${(d-b)*100}%">${esc(name)}</span>`).join('')}</div>`:runId==='cases'?`<p class="muted">No image in this case (has_image: false).</p>`:''}
 ${r.audio_url?`<h3>${icon('AudioLines')}Acoustic evidence</h3><canvas aria-label="Signal frequency over time" id="spec" width="780" height="206"></canvas><audio controls preload="metadata" src="${esc(r.audio_url)}"></audio>`:runId==='cases'?`<p class="muted">No audio in this case (has_audio: false).</p>`:''}
 <h3>${icon('ScanEye')}Evidence</h3><p>${esc(r.field_brief)}</p>
 ${(r.hints||[]).map(h=>`<div class="hint">${esc(h)}</div>`).join('')}
 <p class="muted">${runId==='local'?'Model scores are screening estimates. Check against field references.':'Synthetic signals and labels. Similarity measures proximity to a reference.'}</p>
 ${group<0?'':`<button class="btn primary" data-group="${group}">Explore ${displayGroup(clusters[group])}${icon('ArrowRight')}</button>`}`;
 box.insertAdjacentHTML('beforeend',adaptionLab.assist(r));
 evidenceTools(r,box);
 if(r.uncertainty!=null){
  const info=document.createElement('section');
  info.innerHTML=`<h3>Decision uncertainty · ${percent(r.uncertainty)}</h3><p>Largest factor · ${esc(r.uncertainty_reason)}. Heuristic screening score.</p>`+
    (r.support||[]).map(s=>`<p>${esc(s.source)} · ${esc(s.label)} · ${percent(s.score)}</p>`).join('');
  box.querySelector('.readings').after(info);
 }
 if(r.audio_url)separationPanel(box,r.audio_url);
 if($('#saliency')){let show=false;$('#saliency').onclick=e=>{show=!show;$('.photo img').src=show?r.xai_image_url:r.image_url;e.target.textContent=show?'Show original':'Show gradient overlay'}}
 if($('#spec'))spectrogram($('#spec'),r.audio_url)
}
function separationPanel(box,url){
 const panel=document.createElement('div');
 panel.innerHTML='<button class="btn glass">Separate overlapping calls</button><div role="status"></div>';
 box.querySelector('audio').after(panel);
 const button=panel.querySelector('button'),output=panel.lastElementChild;
 button.onclick=async()=>{
  button.disabled=true;output.textContent='Analysing simultaneous peaks…';
  try{
   const body=new FormData();
   body.append('audio',await (await fetch(url)).blob(),'recording.wav');
   const res=await canopyFetch('/api/separate',{method:'POST',headers:{'X-Canopy':'local'},body});
   if(!res.ok)throw Error((await res.json()).error);
   const buffer=await new OfflineAudioContext(2,1,48000).decodeAudioData(await res.arrayBuffer());
   output.textContent=`Overlap in ${percent(Number(res.headers.get('X-Overlap')))} of frames. Frequency bands may include harmonics of one animal. First 30 seconds maximum.`;
   for(const [index,name] of ['Low','High'].entries()){
    const samples=buffer.getChannelData(index);
    const bytes=new ArrayBuffer(44+2*samples.length),view=new DataView(bytes);
    const put=(offset,text)=>new Uint8Array(bytes,offset,text.length).set(new TextEncoder().encode(text));
    put(0,'RIFF');put(8,'WAVEfmt ');put(36,'data');
    for(const [offset,value] of [[4,bytes.byteLength-8],[16,16],[24,48000],[28,96000],[40,bytes.byteLength-44]])view.setUint32(offset,value,true);
    for(const [offset,value] of [[20,1],[22,1],[32,2],[34,16]])view.setUint16(offset,value,true);
    samples.forEach((v,i)=>view.setInt16(44+i*2,Math.round(v*32767),true));
    const link=document.createElement('a'),audio=document.createElement('audio');
    audio.controls=true;link.download=name+'-band.wav';
    link.textContent=`Download ${name.toLowerCase()} band · median peak ${res.headers.get('X-'+name)} Hz`;
    audio.src=link.href=URL.createObjectURL(new Blob([bytes],{type:'audio/wav'}));
    output.append(document.createElement('br'),link,audio);
    const cleanup=new MutationObserver(()=>{
     if(!panel.isConnected){URL.revokeObjectURL(link.href);cleanup.disconnect()}
    });
    cleanup.observe(main,{childList:true,subtree:true});
   }
   button.remove();
  }catch(err){output.textContent=err.message;button.disabled=false}
 };
}

function shiftPanel(){
 const current=run;
 const panel=document.createElement('section');
 panel.className='glass card section';
 const scored=rows.filter(r=>Number.isFinite(r.uncertainty));
 panel.innerHTML=`<h2>Distribution shift</h2>
 ${scored.length?`<p>High uncertainty (≥70%) · ${scored.filter(r=>r.uncertainty>=.7).length} of ${scored.length} scored observations</p>`:''}
 <label>Compare with <select></select></label><div class="wide"></div>`;
 main.querySelector('.duo').after(panel);
 const select=panel.querySelector('select'),out=panel.querySelector('.wide');
 if(runId==='local'){
  for(const item of savedRuns)if(item.id!==current.saved_id)select.add(new Option('#'+item.id+' · '+item.title,item.id));
 }else bundle.run_order.forEach((id,i)=>{if(id!==runId)select.add(new Option(runNames[i],id))});
 if(!select.length){select.parentElement.remove();out.textContent='Save another import to compare surveys.';return}
 const observations=rows;
 select.onchange=async()=>{
  const id=select.value;
  out.textContent='Comparing surveys…';
  try{
   const baseline=runId==='local'?await (await canopyFetch('/api/runs/'+id)).json():bundle.runs[id];
   if(select.value!==id)return;
   const metrics=compareSurveys(baseline.observations,observations);
   out.innerHTML=`<p>${baseline.observations.length} baseline and ${observations.length} current observations · ${metrics.filter(m=>m.flag).length} shift flags</p>
   <table><thead><tr><th>Measure</th><th>Baseline</th><th>Current</th><th>Distance</th><th>Assessment</th></tr></thead><tbody>
   ${metrics.map(m=>`<tr><th>${m.label}</th><td>${m.before}</td><td>${m.after}</td><td>${percent(m.distance)}</td><td>${m.distance==null?'Insufficient data':m.flag?'Shift flagged':'Below threshold'}</td></tr>`).join('')}</tbody></table>
   <small>Numeric rows show medians and maximum cumulative distribution gaps. Categorical rows show category counts and total variation distance. Flags use a 30% gap with at least five values per survey. Differences can reflect sampling or equipment.</small>`;
  }catch{out.textContent='Could not load this baseline.'}
 };
 select.onchange();
}

function compareSurveys(base,current){
 const metrics=[];
 for(const [label,get,numeric] of [
  ['Peak Hz',r=>r.peak_freq_hz,true],['SNR dB',r=>r.snr_db,true],
  ['Image edge variance',r=>r.blur_score,true],['Habitat',r=>r.habitat],
  ['Signal decisions',r=>r.status],['Sensor coverage',r=>[!!r.has_audio,!!r.has_image].join('/')],
  ['Unknown candidate rate',r=>Number(r.status==='UNKNOWN_CANDIDATE'),true]
 ]){
  const [a,b]=[base,current].map(list=>list.map(get).filter(v=>numeric?Number.isFinite(v):!!v));
  const rate=label==='Unknown candidate rate';
  function display(values){
   if(!values.length)return '—';
   if(rate)return percent(values.reduce((x,y)=>x+y,0)/values.length);
   if(!numeric)return new Set(values).size;
   values.sort((x,y)=>x-y);
   return ((values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2).toFixed(1);
  }
  const share=(values,x)=>values.filter(v=>numeric?v<=x:v===x).length/values.length;
  let distance=null;
  if(Math.min(a.length,b.length)>=5){
   const gaps=[...new Set([...a,...b])].map(x=>Math.abs(share(a,x)-share(b,x)));
   distance=numeric?Math.max(...gaps):gaps.reduce((sum,v)=>sum+v,0)/2;
  }
  metrics.push({label,before:display(a),after:display(b),distance,flag:distance!=null&&distance>=.3-1e-9});
 }
 return metrics;
}

let ctx;
async function spectrogram(canvas,url){
 try{
 ctx??=new (window.AudioContext||window.webkitAudioContext)({sampleRate:24000});
 const buffer=await ctx.decodeAudioData(await (await fetch(url)).arrayBuffer()),samples=buffer.getChannelData(0).subarray(0,buffer.sampleRate*30);
 if(!canvas.isConnected)return;
 const g=canvas.getContext('2d'),w=canvas.width,h=canvas.height,n=512;
 const im=g.createImageData(w,h),a=new Float32Array(n),b=new Float32Array(n);
 for(let x=0;x<w;x++){
  let offset=Math.floor(Math.max(0,samples.length-n)*x/w);
  for(let i=0,j=0;i<n;i++){
   a[j]=(samples[offset+i]||0)*(.5-.5*Math.cos(i*2*Math.PI/n));b[j]=0;
   let bit=n/2;while(bit&&j&bit){j^=bit;bit>>=1}j^=bit
  }
  for(let k=2;k<=n;k*=2)for(let j=0;j<k/2;j++){
   let co=Math.cos(-2*Math.PI*j/k),si=Math.sin(-2*Math.PI*j/k);
   for(let i=j;i<n;i+=k){let q=i+k/2,u=a[q]*co-b[q]*si,v=a[q]*si+b[q]*co;a[q]=a[i]-u;b[q]=b[i]-v;a[i]+=u;b[i]+=v}
  }
  for(let y=0;y<h;y++){
   let i=Math.floor((h-y)*n/(2*h)),v=Math.max(0,Math.min(1,(20*Math.log10(Math.hypot(a[i],b[i])/128+1e-8)+75)/70)),j=4*(y*w+x);
   im.data.set([7+248*v**2,27+213*v,31+150*Math.sin(v*2.7),255],j)
  }
 }
 g.putImageData(im,0,0);g.font='20px Segoe UI';g.fillStyle='#061915bb';g.fillRect(0,0,92,30);g.fillRect(w-110,h-30,110,30);g.fillStyle='white';g.fillText(`${buffer.sampleRate/2000} kHz`,8,22);g.fillText(`${(samples.length/buffer.sampleRate).toFixed(2)} s`,w-100,h-8)
 }catch{canvas.replaceWith('Spectrogram unavailable for this recording.')}
}
function groups(target=$('#panel')){
 if(!clusters.length){$('#panel').innerHTML=empty('No recurring candidates','Two or more comparable observations are needed for a cluster.')+'<button data-filter="ALL" class="btn">View observations</button>';return}
 const c=clusters[activeGroup],list=members(c),parts=c.priority_components||{};
 const withMedia=list.filter(o=>o.image_url||o.audio_url).sort((a,b)=>Number(!!b.image_url)-Number(!!a.image_url));
 const leadPool=withMedia.length?withMedia:list;
 const pIdx=((clusterPreviewIdx%leadPool.length)+leadPool.length)%leadPool.length;
 const lead=leadPool[pIdx];
 const photo=clusterPhoto(lead,list);
 const previewHtml=lead&&(photo||lead.audio_url)?`
  <div class="cluster-preview">
   <div class="cluster-preview-head">
    <span><strong>${esc(pretty(lead.nearest_known_label||label(lead)))}</strong> · ${esc(lead.obs_id)} (${pIdx+1}/${leadPool.length})</span>
    <span class="labfoot">
     ${leadPool.length>1?`<button class="circle" id="cp-prev" title="Previous member">${icon('ChevronLeft',16)}</button><button class="circle" id="cp-next" title="Next member">${icon('ChevronRight',16)}</button>`:''}
     <button class="btn glass" data-id="${rows.indexOf(lead)}">Inspect</button>
    </span>
   </div>
   ${photo?`<div class="node-media"><img alt="${esc(photo.caption)}" src="${esc(photo.url)}"><span class="media-pill">${esc(photo.caption)}</span></div>`:''}
   ${lead.audio_url?`<h3>${icon('AudioLines',16)} Acoustic evidence</h3><canvas id="cluster-spec" width="640" height="148" aria-label="Cluster member spectrogram"></canvas><audio controls preload="metadata" src="${esc(lead.audio_url)}"></audio>`:''}
   ${lead.real_media_credit?`<small class="muted">Reference media: ${esc(lead.real_media_credit)}${lead.ref_obs_id?' · '+esc(lead.ref_obs_id):''}</small>`:''}
  </div>`:'';
 target.innerHTML=`<div class="workspace groups"><section><h3>Ranked for review</h3>${clusters.map(priority).join('')}<p>Repeated patterns deserve a closer look. A cluster can also reflect a shared recording artefact.</p><button class="btn glass" data-filter="UNKNOWN_CANDIDATE">Inspect all candidates ${icon('ArrowRight')}</button></section>
 <section class="glass card"><div class="row"><h2>${displayGroup(c)}</h2><span class="tag" style="--accent:#b18cff">Priority ${c.priority_score_100} / 100</span></div>
 <p>${list.length} detections across ${groupBy('sensor',list).length} sensor${groupBy('sensor',list).length===1?'':'s'}. ${groupBy('habitat',list).map(x=>esc(pretty(x))).join(' · ')}</p>
 ${previewHtml}
 <div class="factors">${Object.entries(parts).map(([k,v])=>`<div><small>${pretty(k)}</small><meter min="0" max="1" value="${v}"></meter><strong>${percent(v)}</strong></div>`).join('')}</div>
 <h3>${icon('Compass')}Next field check</h3><p>${groupBy('sensor',list).length>1?'Compare calls or images across independent sensors. Check timing and background interference before proposing a biological match.':'Collect another sample at a different sensor to rule out device noise.'}</p>
 <h3>Cluster members</h3>${list.map(rowButton).join('')}</section></div>`;
 const cpSpec=target.querySelector('#cluster-spec');
 if(cpSpec&&lead?.audio_url)spectrogram(cpSpec,lead.audio_url);
 const prev=target.querySelector('#cp-prev'),next=target.querySelector('#cp-next');
 if(prev)prev.onclick=()=>{clusterPreviewIdx--;groups(target)};
 if(next)next.onclick=()=>{clusterPreviewIdx++;groups(target)};
}
async function discoveryHistory(){
 const section=document.createElement('section');
 section.className='glass card section';
 $('#panel').prepend(section);
 section.innerHTML='<h2>Unknown signature registry</h2><p>Loading discovery history…</p>';
 try{
  const response=await canopyFetch('/api/registry',{cache:'no-store'});
  if(!response.ok)throw Error();
  const {groups,comparison}=await response.json();
  const cmpHtml=comparison&&comparison.total_observations?`
   <div class="readings">
    <div><small>Prior known retention</small><strong>${comparison.prior_known_retention!=null?percent(comparison.prior_known_retention)+' ('+comparison.prior_known_retained+'/'+comparison.prior_known_total+')':'—'}</strong></div>
    <div><small>Unknown/ambiguous progressed</small><strong>${comparison.prior_unknown_resolved}/${comparison.prior_unknown_total}</strong></div>
    <div><small>Promoted references</small><strong>${comparison.promoted_references}</strong></div>
    <div><small>Active conflicts</small><strong>${comparison.conflicts}</strong></div>
   </div>`:'';
  section.innerHTML=`<div class="row"><h2>Unknown signature registry</h2><div class="labfoot"><a class="btn glass" href="/api/registry/report?view=1" target="_blank" rel="noopener">Open / Print PDF</a><a class="btn glass" href="/api/registry/report" download>Download HTML</a></div></div>
   <p>Signatures · ${groups.length} &nbsp; Expert references · ${groups.reduce((n,g)=>n+g.references,0)} &nbsp; Provisional matches · ${groups.reduce((n,g)=>n+g.matches,0)}</p>
   ${cmpHtml}
   <small>Priority combines novelty, signal quality, repeat observations and independent sensors. Expand a signature to inspect before → after changes.</small>`;
  if(browserMode){
   const [view,download]=section.querySelectorAll('.labfoot a');
   for(const link of [view,download])link.onclick=async e=>{
    e.preventDefault();
    const response=await canopyFetch(link.getAttribute('href'));
    const a=document.createElement('a');
    a.href=URL.createObjectURL(await response.blob());
    if(link===view){a.target='_blank';a.rel='noopener'}else a.download='canopy-registry.html';
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000);
   };
  }
  if(!groups.length)section.insertAdjacentHTML('beforeend','<p>Save an import with unfamiliar evidence to begin. Try Import data → Run sample CSV.</p>');
  for(const group of groups){
   const {id,events}=group;
   const details=document.createElement('details');
   const runs=new Set(events.map(event=>event.run)).size;
   details.innerHTML=`<summary>${esc(id)} · Priority ${group.priority}/100 · ${events.length} sighting${events.length===1?'':'s'} across ${runs} import${runs===1?'':'s'}${group.scope.startsWith('v1:sample:')?' · Synthetic sample':''}</summary>
    <p>Sensors · ${group.sensors} · Quality ${percent(group.quality)} · Novelty ${percent(group.novelty)} · References · ${group.references} · Matches · ${group.matches}</p><p>${esc(group.action)}</p>`;
   for(const event of events){
    const button=document.createElement('button');
    button.className='btn glass';
    button.textContent=[event.timestamp||'Undated',event.sensor,event.obs,'Import #'+event.run].filter(Boolean).join(' · ');
    const change=document.createElement('p');
    change.textContent=assessmentText(event);
    details.append(change);
    button.onclick=async ()=>{
     try{
      await selectRun('saved-'+event.run);
      selected=rows.findIndex(row=>row.obs_id===event.obs);
      page=Math.floor(selected/10);go('observations')
     }catch{toast('Could not open the saved observation.')}
    };
    details.append(button);
   }
   section.append(details);
  }
 }catch{section.innerHTML='<h2>Across saved imports</h2><p>Discovery history could not be loaded.</p>'}
}
function assessmentText(event){
 return [pretty(event.before)+' → '+pretty(event.after),event.suggestion,
  event.source && 'Reference '+event.source+' · distance '+event.gap,
  !event.can_learn && 'Archived without individual features'].filter(Boolean).join(' · ');
}
function lab(){
 const q=cases[caseIndex],checks=bundle.robustness_summary;
 $('#panel').innerHTML=`<div class="workspace lab"><section class="glass card"><div class="row"><h2>${icon('BookOpenCheck')}Field review practice</h2><span class="source">${caseSource}</span></div>
 ${q?`<p>Synthetic case ${caseIndex+1} of ${cases.length} · ${score} correct</p><h3 class="question">${esc(q.question)}</h3><div class="choices">${TRIAGE.slice(0,4).map(k=>`<button class="btn" data-answer="${k}" ${answered?'disabled':''}>${byStatus(k)}</button>`).join('')}</div>
 ${answered?`<h3>${answered===q.status?'Agreed':'Review the difference'} · ${statusMap[q.status][0]}</h3><p>${esc(q.explanation)}</p><button class="btn primary" data-action="next">${caseIndex===cases.length-1?'Try again':'Next case'} ${icon('ArrowRight')}</button>`:''}`:`<p>Use an Adaption instruction dataset to practise distinguishing a known match, a candidate, an ambiguous record and noise. Import JSONL with instruction and response fields. Start each response with a triage code.</p>`}
 <h3>${icon("Database")}Adaption Labs</h3><p>Bring in an instruction dataset from Adaptive Data. ${browserMode?'Load a JSONL file to save it in this browser. Account connections require the desktop app.':'Load a local export or sync the dataset configured on this computer.'}</p>
 <div class="labfoot"><a target="_blank" rel="noopener" href="https://adaptionlabs.ai/app/dashboard">Dashboard ${icon('ExternalLink',15)}</a><button class="btn" id="sync" hidden>Load dataset</button><label class="btn">Load JSONL<input hidden id="casefile" type="file" accept=".jsonl,.json"></label></div><p class="muted">Practice scores show agreement with the example answers. They do not measure field accuracy.</p></section>
 <section class="glass card"><h2>${icon('Activity')}Robustness checks</h2><h1>${checks.passed_checks} / ${checks.total_checks}</h1><p>Original synthetic pipeline · ${checks.failed_checks} failed</p>
 ${checks.checks.filter(c=>!c.passed).map(c=>`<div class="hint">${esc(pretty(c.test_name))}<br>${esc(c.detail)}</div>`).join('')}
 <p>Recalibrating the noise cutoff held the flagged count at 31 in both runs. The fixed baseline cutoff flagged 43 after the shift.</p><details><summary>See all checks</summary>${checks.checks.map(c=>`<p>${c.passed?'✓':'×'} ${esc(pretty(c.test_name))} · ${esc(c.variant)}</p>`).join('')}</details></section></div>`;
 adaptionLab.render($('#panel'));
 if(!browserMode)renderGemini($('#panel'));
 const library=document.createElement('section');
 library.className='glass card section';
 library.innerHTML='<div class="row"><h2>Completed datasets</h2><a href="#overview">View dashboard ↗</a></div><p>Find completed datasets saved in canopy.sqlite3 (Gemini, JSONL, or synced Adaption) plus any completed datasets from your connected Adaption account.</p>';
 if(browserMode)library.querySelector('p').textContent='Find training datasets saved in this browser.';
 library.append($('#sync').parentElement);
 $('#panel').prepend(library);
 const browse=document.createElement('button');
 browse.className='btn glass';browse.textContent='Find completed datasets';
 const choices=document.createElement('select');
 choices.hidden=true;choices.setAttribute('aria-label','Completed dataset');
 $('#sync').before(browse,choices);
 const updateSyncLabel=()=>{
  const hasChoice=choices.options.length>0;
  $('#sync').hidden=!hasChoice;
  $('#sync').textContent='Load dataset';
 };
 choices.onchange=updateSyncLabel;
 browse.onclick=async()=>{
  browse.disabled=true;
  const options=[];
  let localCount=0, remoteCount=0, remoteNote='';
  try{
   const localRes=await canopyFetch('/api/adaption/saved/list');
   if(localRes.ok){
    const localData=await localRes.json();
    for(const d of localData.datasets||[]){
     const opt=new Option(`${d.name} · ${d.count} cases (${d.source}${d.active?' · active':''})`,d.id);
     opt.dataset.origin='local';
     opt.dataset.name=d.name;
     opt.dataset.source=d.source;
     options.push(opt);
     localCount++;
    }
   }
  }catch{}
  const seenLocal=new Set(options.map(o=>o.value));
  try{
   const res=await canopyFetch('/api/adaption/datasets',{method:'POST',headers:{'X-Canopy':'local'}});
   if(res.ok){
    const data=await res.json();
    for(const d of data.datasets||[]){
     if(seenLocal.has(d.id))continue;
     const opt=new Option(`${d.name} (Adaption cloud)`,d.id);
     opt.dataset.origin='adaption';
     opt.dataset.name=d.name;
     opt.dataset.source='Adaption Labs';
     options.push(opt);
     remoteCount++;
    }
   }else if(res.status===403){
    remoteNote='Adaption cloud requires localhost.';
   }else{
    const err=await res.json().catch(()=>({}));
    remoteNote=err.error||'Adaption cloud unavailable.';
   }
  }catch{remoteNote='Adaption cloud unavailable.'}
  choices.replaceChildren(...options);
  choices.hidden=!options.length;
  updateSyncLabel();
  if(options.length){
   const parts=[];
   if(localCount)parts.push(`${localCount} local`);
   if(remoteCount)parts.push(`${remoteCount} Adaption cloud`);
   toast(`Found ${parts.join(' · ')}. Select a dataset to load.`);
  }else{
   toast(remoteNote||'No completed datasets yet.');
  }
  browse.disabled=false;
 };
 $('#sync').onclick=async e=>{
 const btn=e.currentTarget;btn.disabled=true;
 const selected=choices.selectedOptions[0];
 if(selected?.dataset.origin==='local'){
  btn.textContent='Loading…';
  try{
   const res=await canopyFetch('/api/adaption/saved/activate',{method:'POST',headers:{'X-Canopy':'local','Content-Type':'application/json'},body:JSON.stringify({id:choices.value})});
   const data=await res.json();if(!res.ok)throw Error(data.error);
   const saved=data.active;
   cases=saved.cases;caseSource=saved.source;caseIndex=score=0;answered=false;activeCases=saved;
   casesRun=buildCasesRun(saved);
   if(!adaptionLab.load(saved.cases,saved.source))toast('Practice cases loaded. No new structured examples for training.');
   changeRun('cases');
   if(mode==='lab')go('overview');else if(mode==='overview')render();
  }catch(err){if(btn.isConnected){updateSyncLabel();btn.disabled=false;dialog('Load dataset','<p>'+esc(err.message)+'</p>')}}
  return;
 }
 btn.textContent='Syncing…';
 try{
 const body=new FormData();
 if(choices.value)body.append('dataset',choices.value);
 const res=await canopyFetch('/api/adaption',{method:'POST',headers:{'X-Canopy':'local'},body});
 if(res.status===403)throw Error('Use the local dashboard opened by Connect Adaption.cmd.');
 const data=await res.json();if(!res.ok)throw Error(data.error);
 applyCases(decodeCases(JSON.stringify(data.cases)),'Adaption Labs',selected?.dataset.name||'Configured dataset',data.dataset||choices.value||null);
 }catch(err){if(btn.isConnected){updateSyncLabel();btn.disabled=false;dialog('Adaption connection','<p>'+esc(err.message)+'</p>')}}
 };
 $('#casefile').onchange=async e=>{
  try{
   const file=e.target.files[0];
   if(file.size>4000000)return toast('Select a file under 4 MB.');
   applyCases(decodeCases(await file.text()),'Imported JSONL',file.name);
  }catch{toast('Use JSONL with instruction and labelled response pairs.')}
 }
}
function applyCases(parsed,source,name,datasetId=null){
 if(!parsed.length)throw Error('No labelled cases found.');
 const effectiveId=datasetId||(source==='Imported JSONL'?'local-jsonl':'configured-dataset');
 cases=parsed;caseSource=source;caseIndex=score=0;answered=false;
 activeCases={id:effectiveId,name,source,time:Date.now(),cases};
 casesRun=buildCasesRun(activeCases);
 if(!adaptionLab.load(parsed,source))toast('Practice cases loaded. No new structured examples for training.');
 const persist=canopyFetch('/api/adaption/saved',{
  method:'POST',
  headers:{'X-Canopy':'local','Content-Type':'application/json'},
  body:JSON.stringify({id:effectiveId,name,source,cases:parsed})
 }).then(res=>{
  if(res.ok)localStorage.removeItem('canopy-cases-v1');
  else toast('Could not save training cases to SQLite. Cases available until refresh.');
 }).catch(()=>toast('Could not save training cases to SQLite. Cases available until refresh.'));
 changeRun('cases');
 persist.finally(()=>{
  if(mode==='lab')go('overview');
  else if(mode==='overview')render();
  else if(mode==='observations')inspect();
 });
}
function decodeCases(data){
 const list=data.trim().startsWith('[')?JSON.parse(data):data.trim().split(/\r?\n/).filter(s=>s.trim()).map(s=>JSON.parse(s));
 return list.map(item=>{
 let question=item.enhanced_prompt||item.instruction||item.prompt||item.input||item.question||item.messages?.find(x=>x.role==='user')?.content;
 const response=item.enhanced_completion||item.response||item.output||item.answer||item.completion||item.messages?.find(x=>x.role==='assistant')?.content;
 const match=String(response).replaceAll('**','').match(/^\s*(KNOWN|UNKNOWN_CANDIDATE|AMBIGUOUS|NOISE)\b[ .:\-–—]*([\s\S]*)/i);
 if(!question||!match)return null;
 const out={question,status:match[1].toUpperCase(),explanation:match[2]};
 for(const k of ['species','habitat','hour','image_url','audio_url','ref_obs_id','sensor','media_credit']){
  if(item[k]!=null)out[k]=item[k];
 }
 return out;
 }).filter(Boolean)
}

function dialog(title,body){
 modal.innerHTML=`<div class="row"><h2 id="modal-title">${title}</h2><button class="circle" data-action="close" title="Close">${icon('X')}</button></div>${body}`;modal.showModal()
}
function upload(){
 dialog('Import observations',`<p>Select recordings, images and an optional CSV together. Files with matching names are paired. ${browserMode?'Analysis runs in your browser. The first import downloads the analysis tools and any required models.':'Analysis stays on this computer.'}</p>
 <form id="upload"><label class="drop">${icon('FileUp',31)}<strong id="files">Choose files or drop them here</strong><small>WAV, FLAC, MP3, OGG, JPG, PNG, WebP, CSV</small><input required multiple type="file" accept=".wav,.flac,.mp3,.ogg,.jpg,.jpeg,.png,.webp,.csv"></label>
 <p>Up to 100 records and 128 MB per batch. Audio analysis uses the first 30 seconds. ${browserMode?'Saved imports and reviews stay in this browser. Clearing site data removes them.':'Choose Save import to retain media and expert reviews on this computer.'}</p><label><input type="checkbox" id="save-import" checked> Save import locally</label>
 <label><input type="checkbox" id="field-eval"> Evaluate held-out sites</label><small>Include a site on every CSV row, reference_label for trusted examples and truth for observations to score.</small>
 <details><summary>CSV columns and reference labels</summary><p>Use obs_id, audio, image, habitat, sensor, timestamp (ISO date and time), hour and reference_label. Leave reference_label blank for unknowns. For measurements alone, include peak_freq_hz and snr_db. Optional truth is reserved for evaluation.</p><a href="assets/template.csv" download>Download example CSV ${icon('Download',16)}</a></details>
 <p id="progress" role="status"></p><div class="row"><button class="btn primary" type="submit">${icon('ScanLine')}Analyse files</button></div><div class="examples"><small>Try local analysis with synthetic examples</small><div class="row"><button class="btn glass" id="example" type="button">Run sample CSV</button><button class="btn glass" id="art" type="button">Test bird image</button></div></div></form>`);
 const input=$('.drop input'),drop=$('.drop');
 input.onchange=()=>$('#files').textContent=`${input.files.length} file${input.files.length===1?'':'s'} selected`;
 drop.ondragover=e=>{e.preventDefault();drop.classList.add('drag')};drop.ondragleave=()=>drop.classList.remove('drag');
 drop.ondrop=e=>{e.preventDefault();drop.classList.remove('drag');input.files=e.dataTransfer.files;sample='';input.onchange()};
 let sample='';
 async function demo(image){
  try{
   const response=await fetch(image?'assets/canopy.webp':'assets/template.csv');
   if(!response.ok)throw Error();
   const transfer=new DataTransfer();
   transfer.items.add(new File([await response.blob()],image?'generated-bird.webp':'template.csv',{type:image?'image/webp':'text/csv'}));
   if(!input.isConnected)return;
   input.files=transfer.files;input.onchange();sample=image?'Generated image':'Sample CSV';$('#upload').requestSubmit()
  }catch{toast('Unable to open this sample.')}
 }
 $('#example').onclick=()=>demo(false);
 $('#art').onclick=()=>demo(true);
 input.addEventListener('change',()=>sample='');
  $('#upload').onsubmit=async e=>{
 e.preventDefault();let files=[...input.files],f=new FormData(),msg=$('#progress'),btn=$('#upload button');
 if(files.reduce((s,i)=>s+i.size,0)>128*1024**2){msg.textContent='Select up to 128 MB at a time.';return}
 if($('#field-eval').checked)f.append('field_eval','yes');
 if($('#save-import').checked){f.append('save','yes');f.append('sample',sample)}
 files.forEach(file=>f.append('files',file));btn.disabled=true;input.disabled=true;$('#example').disabled=$('#art').disabled=true;
 msg.textContent=browserMode?'Preparing browser analysis and comparing evidence… The first download may take a minute.':'Extracting features and comparing evidence…';
 try{
 const res=await canopyFetch('/api/analyse',{method:'POST',body:f,headers:{'X-Canopy':'local'}});
 const data=await res.json();if(!res.ok)throw Error(data.error||'Cannot read this batch.');
 if(!modal.open||!msg.isConnected)return;
 urls.forEach(u=>URL.revokeObjectURL(u));urls=files.map(o=>URL.createObjectURL(o));
 if(data.saved_id)savedRuns.unshift({id:data.saved_id,title:sample||data.observations[0].obs_id});
 else for(let r of data.observations){r.audio_url=urls[r.audio_index];r.image_url=urls[r.image_index]}
 localRun=data;localRun.sample=sample;
 if(sample==='Generated image')data.observations[0].hints.unshift('AI-generated test image. Do not count as a field observation.');
 hourFilter=null;changeRun('local');modal.close();go(sample==='Generated image'?'observations':'overview');toast(`${rows.length} record${rows.length===1?'':'s'} analysed · ${data.warnings.length} note${data.warnings.length===1?'':'s'}`)
 }catch(err){msg.textContent=browserMode?'Browser analysis failed. Check the connection and available storage, then reload and try again.':err.message.includes('JSON')||err instanceof TypeError?'Start the local server with Start Canopy.cmd to run analysis.':err.message}
 finally{btn.disabled=false;input.disabled=false;if(msg.isConnected)$('#example').disabled=$('#art').disabled=false}
 }
}
function exportCSV(){
 const keys=['source','obs_id','status','nearest_known_label','confidence','cluster_id','pattern_id','timestamp','priority_score','sensor','habitat','hour','peak_freq_hz','snr_db','eco_plausibility','field_brief','hints'];
 const csvCell=v=>`"${String(v??'').replace(/^[\s]*[=+@-]/,m=>"'"+m).replaceAll('"','""')}"`;
 const a=document.createElement('a');a.download=`canopy-${runId}.csv`;a.href=URL.createObjectURL(new Blob(['\uFEFF',keys.join(',')+'\r\n',...filtered().map(r=>keys.map(k=>csvCell(k==='source'?(run.sample||run.source):r[k])).join(',')+'\r\n')],{type:'text/csv;charset=utf-8'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}
function go(dest){if(location.hash==='#'+dest){render();scrollTo(0,0)}else location.hash=dest}
document.addEventListener('click',e=>{
 const el=e.target.closest('button,[data-filter],[data-hour]');if(!el||el.disabled)return;
 const d=el.dataset;
 if(d.chart){chartMode=d.chart;$$('[data-chart]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.chart===chartMode));chart()}
 if(d.filter||d.hab||d.hour){
  if(d.filter==='clusters'){activeGroup=0;go('clusters');return}
  filter=d.filter||'ALL';hourFilter=d.hour==null?null:+d.hour;habitat=d.hab||'';query='';page=0;selected=rows.indexOf(filtered()[0]);go('observations')
 }
 if(d.species){query=d.species;filter='KNOWN';hourFilter=null;habitat='';page=0;go('observations')}
 if(d.page){page+=+d.page;list()}
 if(d.id){
 selected=+d.id;
 if(mode==='clusters'){filter='ALL';query=habitat='';hourFilter=null;page=Math.floor(selected/10);go('observations')}
 else{$$('.record').forEach(el=>el.classList.toggle('chosen',+el.dataset.id===selected));inspect()}
 if(matchMedia('(max-width:850px)').matches)setTimeout(()=>$('#inspect')?.scrollIntoView({behavior:'smooth'}),120)
 }
 if(d.group!=null){
  activeGroup=+d.group;clusterPreviewIdx=0;
  if(mode==='clusters')render();else location.hash='clusters';
  requestAnimationFrame(()=>document.querySelector('.workspace.groups > .card')?.scrollIntoView({block:'nearest'}));
 }
 if(d.caseIndex!=null&&casesRun){changeRun('cases');selected=Math.max(0,Math.min(+d.caseIndex,rows.length-1));page=Math.floor(selected/10);go('observations');return}
 if(d.answer&&!answered){answered=d.answer;if(answered===cases[caseIndex].status)score++;lab()}
 switch(d.action){
 case 'next':caseIndex=(caseIndex+1)%cases.length;if(!caseIndex)score=0;answered=false;lab();break;
 case 'export':exportCSV();break;
 case 'close':modal.close();break;
 case 'import':upload();break;
 case 'about':dialog('Methods & limitations',`<h3>Data sources</h3><p>The seven demo runs use synthetic audio, abstract images and offline descriptors. The forest and hornbill artwork is AI-generated decoration. The 3D view covers the demo runs only.</p>
 <h3>Local inference</h3><p>Powered by <a href="https://birdnet.cornell.edu/" target="_blank" rel="noopener">BirdNET</a> v2.4 for sound, SSD MobileNet for animal boxes and MobileNetV2 for visual suggestions. Non-commercial BirdNET weights carry CC BY-NC-SA 4.0 terms. Labelled examples can provide local references.</p>
 <p>Conflicting evidence, poor quality or missing context can prevent a match. Unfamiliar patterns and multiple calls are leads for verification. Scores are heuristic estimates and require local calibration. Cluster priority combines size, sensor and time spread, novelty and quality.</p>
 <h3>Adaption Labs</h3><p>Use Field lab for synthetic reviewer exercises. They are separate from real sensor data and model evaluation.</p>`);break;
 }
});
async function selectRun(id){
 if(id.startsWith('saved-')){const response=await canopyFetch('/api/runs/'+Number(id.slice(6)));if(!response.ok)throw Error();localRun=await response.json();id='local'}
 changeRun(id)
}
async function boot(){
 $$('i[data-i]').forEach(el=>el.outerHTML=icon(el.dataset.i));
 if(location.protocol==='file:'){main.innerHTML=`<div class="card glass section"><h2>Open the local observatory</h2><p>Double-click <strong>Start Canopy.cmd</strong> in this folder to run analysis and open the dashboard.</p></div>`;return}
 try{
 bundle=await (await fetch('data/runs_bundle.json')).json();
 try{wildlifeCatalog=await (await fetch('data/wildlife_catalog.json')).json()}catch{wildlifeCatalog=[]}
 adaptionLab.init(bundle.runs.v0_baseline.observations);
 const sample=sessionStorage.getItem('sample');savedRuns=(await (await canopyFetch('/api/runs')).json()).runs;
 await selectRun(bundle.run_order.includes(sample)||savedRuns.some(r=>'saved-'+r.id===sample)?sample:bundle.run_order[0]);
 try{cases=decodeCases(await (await fetch('assets/review.jsonl')).text())}catch{}
 practiceDefaults=cases;
 try{
  const savedRes=await canopyFetch('/api/adaption/saved');
  const savedState=savedRes.ok?await savedRes.json():null;
  let saved=savedState?.active;
  if(saved?.cases?.length){
   localStorage.removeItem('canopy-cases-v1');
  }else{
   // One-time migration from legacy browser localStorage.
   const legacy=JSON.parse(localStorage.getItem('canopy-cases-v1'));
   if(legacy?.cases?.length && ['Adaption Labs','Imported JSONL'].includes(legacy.source)){
    saved=legacy;
    canopyFetch('/api/adaption/saved',{
     method:'POST',
     headers:{'X-Canopy':'local','Content-Type':'application/json'},
     body:JSON.stringify({id:legacy.id||null,name:legacy.name||'',source:legacy.source,cases:legacy.cases})
    }).then(r=>{if(r.ok)localStorage.removeItem('canopy-cases-v1')}).catch(()=>{});
   }
  }
  if(saved?.cases?.length && ['Adaption Labs','Imported JSONL','Gemini'].includes(saved.source)){
   adaptionLab.load(saved.cases,saved.source);
   activeCases=saved;cases=saved.cases;caseSource=saved.source;
   casesRun=buildCasesRun(saved);
   if(sample==='cases'||!sample)changeRun('cases');
  }
 }catch{toast('Could not restore the previous training dataset.')}
 window.addEventListener('hashchange',()=>{render();scrollTo(0,0)});initArgusMotion();render()
 }catch(err){console.error(err);main.textContent=browserMode?'Could not open the data. Allow browser storage and reload the page.':'Could not open the data. Please use Start Canopy.cmd from the extracted folder.'}
}
boot()
function evidenceTools(row, panel){
 if(row.timestamp || row.pattern_id){
  const context=document.createElement('p');
  context.textContent=[row.pattern_id,row.timestamp].filter(Boolean).join(' · ');
  panel.prepend(context);
 }
 const audio = panel.querySelector('audio');
 for(const detection of row.detections || []){
  if(!audio) break;
  const play=document.createElement('button');
  play.className='btn glass';
  play.textContent=`Play ${detection.label} at ${detection.start}s`;
  play.onclick=()=>{audio.currentTime=detection.start;audio.play().catch(()=>toast('Use the audio player to start playback.'))};
  audio.after(play);
 }
 const ref=rows.find(item=>item.obs_id===row.reference_id);
 if(ref && row.obs_id!==ref.obs_id){
  const comparison=document.createElement('details');
  const preview=item=>`<section><h4>${esc(item.obs_id)}</h4>${item.image_url?`<img width="160" alt="Camera observation" src="${esc(item.image_url)}">`:''}
  ${item.audio_url?`<audio controls preload="none" src="${esc(item.audio_url)}"></audio>`:''}
  <p>Peak ${fmt(item.peak_freq_hz,' Hz')} · ${esc(item.habitat||'Habitat unavailable')}</p></section>`;
  comparison.innerHTML=`<summary>Compare nearest reference · ${esc(ref.obs_id)}</summary><div class="comparison">${preview(row)}${preview(ref)}</div>`;
  panel.append(comparison);
 }
 if(!run.saved_id)return;
 const key=run.saved_id, form=document.createElement('form');
 form.className='expert-review';
 const history=()=> (row.reviews||[]).map(item=>`<p><strong>${esc(item.decision)} ${esc(item.label)}</strong> · ${esc(item.reviewer)} · ${esc(item.created)} UTC<br>${esc(item.note)}</p>`).join('');
 form.innerHTML=`${row.assessment?`<h3>Current reassessment</h3><p>${esc(assessmentText(row.assessment))}</p>`:''}
 <h3>Expert review</h3><div class="history">${history()}</div>
 <label>Reviewer <input name="reviewer" required maxlength="150"></label>
 <label>Decision <select name="decision"><option>Unresolved</option><option>Confirmed</option><option>Corrected</option><option>Dismissed</option></select></label>
 <label>Species or corrected label <input name="label" maxlength="250"></label>
 ${row.assessment?.can_learn?`<div><label><input type="checkbox" name="learn" disabled> Use this verified label as a reference</label>
 <small>Choose Confirmed or Corrected and enter a species label. Saving a later review replaces this observation’s reference decision.</small></div>`:''}
 <label>Review note <textarea name="note" maxlength="2000"></textarea></label><button class="btn primary">Save review</button>`;
 form.onchange=()=>{
  const learn=form.elements.learn;
  if(learn){
   learn.disabled=!['Confirmed','Corrected'].includes(form.elements.decision.value);
   if(learn.disabled)learn.checked=false;
  }
  form.elements.label.required=form.elements.decision.value==='Corrected'||Boolean(learn?.checked);
 };
 form.onsubmit=async event=>{
  event.preventDefault();const button=form.querySelector('button');button.disabled=true;
  try{
   const payload=Object.fromEntries(new FormData(form));payload.obs=row.obs_id;
   payload.learn=Boolean(form.elements.learn?.checked);
   const response=await canopyFetch('/api/runs/'+key+'/reviews',{method:'POST',headers:{'Content-Type':'application/json','X-Canopy':'local'},body:JSON.stringify(payload)});
   if(!response.ok)throw Error();
   (row.reviews??=[]).push(await response.json());form.querySelector('.history').innerHTML=history();
   toast('Review saved');
   if(row.assessment && form.isConnected){
    const fresh=await canopyFetch('/api/runs/'+key,{cache:'no-store'}).then(res=>res.json()).catch(()=>null);
    if(!fresh?.observations){toast('Review saved. Reopen this import to refresh matches.');return}
    if(form.isConnected){
     localRun=run=fresh;rows=fresh.observations;inspect();
    }
   }else form.elements.note.value='';
  }catch{toast('Review could not be saved. Check the fields and try again.')}finally{button.disabled=false}
 };
 panel.append(form);
}

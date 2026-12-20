function clusterMap(){
 const panel=document.querySelector('#panel');
 const card=document.createElement('section');
 card.className='glass card cluster-map';
 panel.prepend(card);
 const palette=['#ffc078','#80d5ff','#c7a6ff','#8ceab2','#ff96ae','#ece283'];
 const groupIndex=new Map(clusters.map((group,i)=>[group.cluster_id,i]));
 const items=rows.map((row,index)=>({row,index,group:groupIndex.get(row.cluster_id)??-1}));
 const coordinates=r=>r.cluster_xy||r.umap_2d;
 const views=[
  ['Similarity',coordinates,'Projected feature distance','Nearby points have similar descriptors. Projection can distort distances.'],
  ['Acoustics',r=>[r.peak_freq_hz,r.snr_db],'Peak frequency (Hz) × SNR (dB)','Compare pitch and signal quality.'],
  ['Daily activity',r=>[r.hour,r.peak_freq_hz],'Local hour × peak frequency (Hz)','Hours combine observations across dates.'],
  ['Decision scores',r=>[r.confidence,r.uncertainty],'Decision score × uncertainty','Both scores are screening estimates.']
 ];
 const valid=(r,view)=>view[1](r)?.length===2 && view[1](r).every(Number.isFinite);
 const available=views.filter(view=>items.some(({row})=>valid(row,view)));
 if(!available.length){
  card.textContent='No comparable signal pairs to plot. Open a cluster or saved signature below to inspect its evidence.';
  return;
 }
 card.innerHTML=`<div class="row"><h2>Cluster explorer</h2><div class="map-controls">
  <select aria-label="Plot dimensions"></select><select aria-label="Filter sensor"><option value="">All sensors</option></select>
  <button aria-label="Zoom out">−</button><button aria-label="Zoom in">+</button><button aria-label="Reset explorer">Reset</button></div></div>
  <div class="map-key"></div><div class="map-layout"><div class="map-left">
  <div class="map-window"><div class="map-plane"></div></div><small class="map-caption"></small></div>
  <aside><select aria-label="Inspect plotted observation"></select><div class="map-info" aria-live="polite"></div></aside></div>`;
 const [dimension,sensor,picker]=card.querySelectorAll('select');
 const [minus,plus,reset]=card.querySelectorAll('.map-controls button');
 const legend=card.querySelector('.map-key'),plane=card.querySelector('.map-plane');
 const info=card.querySelector('.map-info'),viewport=plane.parentElement;
 available.forEach(([name],i)=>dimension.add(new Option(name,String(i))));
 groupBy('sensor',rows).forEach(name=>sensor.add(new Option(name,name)));
 let focus=null,zoom=1,chosen=items.find(p=>p.group===activeGroup)?.index;
 const color=p=>p.group<0?'#99b9b5':palette[p.group%palette.length];
 const title=p=>p.group<0?'Ungrouped':displayGroup(clusters[p.group]);
 const dots=new Map();
 function select(point){
  if(chosen!=null)dots.get(chosen)?.setAttribute('aria-pressed','false');
  chosen=point?.index;
  if(!point){info.textContent='No matching observations. Change the filters or dimensions.';return}
  dots.get(chosen).setAttribute('aria-pressed','true');
  picker.value=String(chosen);
  const r=point.row;
  const photo=clusterPhoto(r,rows);
  info.innerHTML=`<h3 style="color:${color(point)}">${title(point)}</h3>
   ${photo?`<figure class="map-photo"><img src="${esc(photo.url)}" alt="${esc(photo.caption)}"><figcaption>${esc(photo.caption)}</figcaption></figure>`:''}
   <strong>${esc(r.pattern_id||label(r))}</strong>
   <p>${esc(r.sensor||'Sensor unavailable')} · ${esc(pretty(r.habitat))}<br>${esc(r.timestamp||hour(r.hour))}</p>
   <dl>${[['Peak',fmt(r.peak_freq_hz,' Hz')],['SNR',fmt(r.snr_db,' dB')],['Uncertainty',percent(r.uncertainty)],
   ['Priority',point.group<0?'—':clusters[point.group].priority_score_100+'/100']].map(([key,value])=>`<dt>${key}</dt><dd>${value}</dd>`).join('')}</dl>
   <button class="btn primary" data-id="${chosen}">Open evidence</button>
   ${point.group>=0?'<button class="btn glass map-jump">Compare members</button>':''}`;
  const jump=info.querySelector('.map-jump');
  if(jump)jump.onclick=()=>{
   activeGroup=point.group;
   clusterPreviewIdx=0;
   panel.querySelector('.workspace.groups')?.remove();
   const holder=document.createElement('div');
   panel.append(holder);
   groups(holder);
   holder.replaceWith(...holder.childNodes);
   panel.querySelector('.workspace.groups')?.scrollIntoView({block:'start'});
  };
 }
 function draw(){
  const view=available[+dimension.value];
  const filtered=items.filter(p=>(focus===null||p.group===focus)&&(!sensor.value||p.row.sensor===sensor.value));
  const visible=filtered.filter(p=>valid(p.row,view));
  legend.replaceChildren();
  for(const key of [null,...clusters.map((_,i)=>i),-1]){
   const count=items.filter(p=>(key===null||p.group===key)&&(!sensor.value||p.row.sensor===sensor.value)).length;
   if(key===-1&&!count&&focus!==key)continue;
   const button=document.createElement('button');
   button.textContent=(key===null?'All':title({group:key}))+' · '+count;
   button.style.setProperty('--point',key===null?'var(--mint)':color({group:key}));
   button.setAttribute('aria-pressed',String(focus===key));
   button.onclick=()=>{focus=key;draw()};
   legend.append(button);
  }
  plane.replaceChildren();dots.clear();picker.replaceChildren();
  picker.disabled=!visible.length;
  card.querySelector('.map-caption').textContent=`${visible.length}/${filtered.length} plotted · ${view[2]}. ${view[3]} Missing measurements are omitted.`;
  if(!visible.length){select(null);resize(1);return}
  const points=visible.map(p=>view[1](p.row));
  const limits=[0,1].map(i=>{
   const values=points.map(pair=>pair[i]);
   return [Math.min(...values),Math.max(...values)];
  });
  if(view===views[0]){
   const dimensions=[viewport.clientWidth,viewport.clientHeight];
   const unit=Math.max(...limits.map(([lo,hi],i)=>(hi-lo)/Math.max(1,dimensions[i])));
   limits.forEach(([lo,hi],i)=>{
    const centre=(hi+lo)/2,half=unit*dimensions[i]/2;
    limits[i]=[centre-half,centre+half];
   });
  }
  const position=(v,[lo,hi])=>lo===hi?50:6+88*(v-lo)/(hi-lo);
  if(view!==views[0]){
   for(const [axis,[lo,hi]] of limits.entries()){
    for(const fraction of lo===hi?[.5]:[0,.25,.5,.75,1]){
     const tick=document.createElement('small');
     tick.className=axis?'y-tick':'x-tick';
     tick.style[axis?'bottom':'left']=(6+88*fraction)+'%';
     tick.textContent=Number((lo+(hi-lo)*fraction).toFixed(2));
     plane.append(tick);
    }
   }
  }
  visible.forEach((p,i)=>{
   const dot=document.createElement('button');
   const [x,y]=points[i];
   dot.className='map-dot'+(p.group<0?' muted-dot':'');
   dot.style.left=position(x,limits[0])+'%';
   dot.style.bottom=position(y,limits[1])+'%';
   dot.style.setProperty('--point',color(p));
   dot.title=`${p.row.obs_id} · ${title(p)} · ${x.toFixed(2)}, ${y.toFixed(2)}`;
   dot.setAttribute('aria-label',dot.title);
   dot.setAttribute('aria-pressed','false');
   dot.onclick=()=>select(p);
   dots.set(p.index,dot);plane.append(dot);
   picker.add(new Option(p.row.obs_id,String(p.index)));
  });
  select(visible.find(p=>p.index===chosen)||visible[0]);
  picker.onchange=()=>{select(items[+picker.value]);dots.get(chosen).scrollIntoView({block:'nearest',inline:'nearest'})};
  resize(1);
 }
 function resize(value){
  zoom=value;minus.disabled=zoom===1;plus.disabled=zoom===4;
  plane.style.width=plane.style.height=zoom*100+'%';
  const dot=dots.get(chosen);
  viewport.scrollLeft=dot?dot.offsetLeft-viewport.clientWidth/2:0;
  viewport.scrollTop=dot?dot.offsetTop-viewport.clientHeight/2:0;
 }
 minus.onclick=()=>resize(zoom-1);plus.onclick=()=>resize(zoom+1);
 reset.onclick=()=>{dimension.selectedIndex=sensor.selectedIndex=0;focus=null;draw()};
 sensor.onchange=dimension.onchange=draw;
 draw();
}

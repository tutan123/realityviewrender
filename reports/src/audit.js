(()=>{
 const el=id=>document.getElementById(id), query=el('findFlow'), group=el('groupFlow')
 function filter(){
  const needle=query.value.trim().toLowerCase()
  let count=0
  for(const part of document.querySelectorAll('.flowgroup')){
   let matches=0
   for(const row of part.querySelectorAll('.flowcase')){
    row.hidden=!!((group.value && part.dataset.part!==group.value) || (needle && !row.textContent.toLowerCase().includes(needle)))
    if(!row.hidden)matches++
   }
   part.hidden=matches===0
   count+=matches
  }
  el('foundFlow').textContent=count+' 项'
 }
 query.oninput=group.onchange=filter
 el('clearFlow').onclick=()=>{query.value=group.value='';filter()}
 for(const box of document.querySelectorAll('.auditplayer')){
  const v=box.querySelector('video')
  const idx=()=>Math.min(110,Math.floor(v.currentTime*10+.00001))
  const seek=i=>{v.pause();v.currentTime=(Math.max(0,Math.min(110,i))+.25)/10}
  for(const b of box.querySelectorAll('[data-idx]'))b.onclick=()=>seek(Number(b.dataset.idx))
  for(const b of box.querySelectorAll('[data-jump]'))b.onclick=()=>seek(idx()+Number(b.dataset.jump))
  box.querySelector('select').onchange=e=>{v.playbackRate=Number(e.target.value)}
  function show(){
   const i=idx()
   box.querySelector('output').textContent=['台场','品川','涩谷'][Math.floor(i/37)]+' · '+(i%37+1)+' / 37'
  }
  v.onseeked=v.ontimeupdate=show
  show()
 }
 const cameras=document.querySelectorAll('#camTabs button')
 function pick(k){
  for(const b of cameras){
   const selected=b.dataset.cam===k
   el('cam'+b.dataset.cam).hidden=!selected
   b.setAttribute('aria-pressed',String(selected))
  }
 }
 for(const b of cameras)b.onclick=()=>pick(b.dataset.cam)
 pick('21')
})()

'use strict';
const one=(selector,root=document)=>root.querySelector(selector);
const all=(selector,root=document)=>Array.from(root.querySelectorAll(selector));
const toc=all('aside a');
function scrollMeter(){
 const top=window.scrollY, limit=document.documentElement.scrollHeight-innerHeight;
 one('#progress').style.width=(100*top/Math.max(1,limit))+'%';
 const active=toc.filter(a=>one(a.hash).getBoundingClientRect().top<110).pop()||toc[0];
 toc.forEach(a=>a.classList.toggle('active',a===active));
}
addEventListener('scroll',scrollMeter,{passive:true});scrollMeter();
const chapters=all('#matrix details');
one('#expand').onclick=()=>{const open=chapters.some(x=>!x.open); chapters.forEach(x=>x.open=open);one('#expand').textContent=open?'收起全部':'展开全部'};
all('[data-open]').forEach(b=>b.onclick=()=>{let c=one('#'+b.dataset.open);c.open=true;c.scrollIntoView()});
let prevOpen=[];
addEventListener('beforeprint',()=>{prevOpen=all('details').map(x=>x.open);all('details').forEach(x=>x.open=true)});
addEventListener('afterprint',()=>all('details').forEach((x,i)=>x.open=prevOpen[i]));
one('#print').onclick=()=>window.print();
one('#font').onclick=()=>{document.body.classList.toggle('large');one('#font').textContent=document.body.classList.contains('large')?'标准字号':'大字阅读'};
all('.comparebox').forEach(box=>{
 const slider=one('input',box);
 slider.oninput=()=>{box.style.setProperty('--percent',slider.value+'%');slider.setAttribute('aria-valuetext','左侧显示 '+slider.value+'%')};
 slider.oninput();
});
if(one('#photos')){
 const imgs=JSON.parse(one('#photos').textContent);
 const pane=one('#pair');
 function draw(){
   let i=one('#shot').selectedIndex;
   for(let side of ['left','right']){
     const option=one('#'+side).selectedOptions[0];
     one('#'+side+'name').textContent=option.textContent;
     const image=one('img.'+side,pane);
     image.src=imgs[option.value][i];image.alt=option.textContent+' '+one('#shot').selectedOptions[0].textContent;
   }
 }
 all('#compare select').forEach(s=>s.onchange=draw);
 one('#swap').onclick=()=>{let left=one('#left'),right=one('#right');[left.value,right.value]=[right.value,left.value];draw()};
 all('[data-ab]').forEach(b=>b.onclick=()=>{const [a,z]=b.dataset.ab.split(' ');one('#left').value=a;one('#right').value=z;draw()});
 draw();
}
if(one('#clips')){
 const clips=JSON.parse(one('#clips').textContent),player=one('#compare video');
 let oldTime=1.925;
 function switchMovie(){
   const selected=clips[one('#film').value];
   if(player.readyState)oldTime=player.currentTime;
   player.pause();
   player.onloadedmetadata=()=>{player.currentTime=Math.min(oldTime,player.duration-.06)};
   player.src=selected[0]; one('#legend').textContent=selected[1];
 }
 one('#film').onchange=switchMovie;
 all('[data-delta]').forEach(b=>b.onclick=()=>{player.pause();let i=Number(b.dataset.delta);player.currentTime=i===0?1.925:Math.min(player.duration-.025,Math.max(.025,player.currentTime+.1*i))});
 player.ontimeupdate=()=>{let j=Math.floor(player.currentTime*10);one('#frame').textContent='片内第 '+(j+1)+' 帧'};
 switchMovie();
}
function gridDemo(){
 const native=one('#resolution').value==='native',w=native?52:20,h=native?30:12;
 const area=w*h;
 const variant=one('#layout').value, count=({base:13,reference:15,thin:12.5,still:4.5})[variant]*area;
 one('#spaces').textContent=w+' × '+h+' = '+area.toLocaleString('en-US');
 one('#tokens').textContent=count.toLocaleString('en-US');
 one('#attention').textContent=(count*count/1e6).toFixed(2)+' 百万';
}
one('#layout').onchange=one('#resolution').onchange=gridDemo;gridDemo();
function example(){
 const i=Number(one('#frameNo').value)-1;
 const start=i<17?0:17+20*Math.floor((i-17)/20);
 const first=!start,length=first?17:20;
 const latent=first?Math.ceil(i/4):Math.floor((i-start)/4);
 const seq=Array.from({length},(_,j)=>{const t=start+j;
 const l=first?Math.ceil(t/4):Math.floor(j/4);
 return '<div class="'+(t===i?'b':l===latent?'a':'')+'">'+(t+1)+'</div>'}).join('');
 one('#frameValue').textContent='第 '+(i+1)+' 张';
 one('#timeline').innerHTML=seq;
 const end=first?latent*4+1:start+4*(latent+1);
 one('#explain').textContent='窗口覆盖第 '+(start+1)+' 至 '+(start+length)+' 张。选中画面属于窗内第 '+(latent+1)+' 个潜帧，取第 '+end+' 张的姿态。若窗口一次生成，10 Hz 采集下还要等 '+((start+length-i-1)/10).toFixed(1)+' 秒才能收到窗尾，另计推理与显示。';
}
one('#frameNo').oninput=example;example();
const metrics=JSON.parse(one('#scores').textContent);
function metric(){
 const m=one('#metric').value,entries=metrics.map(a=>[a[0],a[1][m]]);
 const max=Math.max(...entries.map(a=>a[1]));
 one('#bars').innerHTML=entries.map(([key,n],i)=>'<div class="chartline"><span>'+key+'</span><div class="track"><i class="'+(i===0?'grey':i===1?'orange':'')+'" style="width:'+100*n/max+'%"></i></div><b>'+n.toFixed(m==='lpips'?4:2)+'</b></div>').join('');
}
one('#metric').onchange=metric;metric();

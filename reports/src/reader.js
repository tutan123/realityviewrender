const all = (sel, el=document) => [...el.querySelectorAll(sel)];
const one = (sel, el=document) => el.querySelector(sel);
const videos=all("video");
videos.forEach(video=>{
  video.addEventListener("play",()=>videos.forEach(other=>{if(other!==video)other.pause()}));
});
function seek(video,t){
  video.pause();
  if(video.readyState>=1){ video.currentTime=t; return }
  video.addEventListener("loadedmetadata",()=>{video.currentTime=t},{once:true});
  video.preload="auto";
  video.load();
}
all(".clip").forEach(box=>{
  const video=one("video",box);
  all("[data-cue]",box).forEach(b=>b.onclick=()=>seek(video,Number(b.dataset.cue)));
});
function switches(box,onselect){
  const choices=all("button",box);
  choices.forEach((b,i)=>b.onclick=()=>{
    choices.forEach(other=>other.setAttribute("aria-pressed",String(other===b)));
    onselect(i,b);
  });
}
all(".gallery").forEach(gallery=>{
  const items=all("figure",gallery);
  let current=0;
  items.forEach((panel,i)=>panel.hidden=i!==0);
  switches(one(".switch",gallery),i=>{
    const old=one("video",items[current]),at=old.currentTime;
    old.pause();
    items.forEach((panel,index)=>panel.hidden=index!==i);
    current=i;
    seek(one("video",items[i]),at);
  });
});
if(one("#ledger")){
  switches(one("#ledger .switch"),(i,b)=>all("#ledger details").forEach(d=>d.hidden=i>0 && b.dataset.state!==d.dataset.state));
}
const sim=one(".sim");
if(sim){
  const data=JSON.parse(one("#samples").textContent), mode=one("select",sim);
  const ms=s=>Math.round(s*1000).toLocaleString('zh-CN')+" ms";
  let rate=10;
  function redraw(){
    const [fps,counts,ends]=data[mode.selectedIndex];
    let ready=0, offset=0, last=0;
    const waits=[],latencies=[];
    for(let i=0;i<counts.length;i++){
      const end=offset+counts[i], arrival=(end-1)/rate;
      ready=Math.max(ready,arrival)+(ends[i]-last);
      for(let j=offset;j<end;j++){
        waits.push(arrival-j/rate);
        latencies.push(ready-j/rate);
      }
      offset=end;last=ends[i];
    }
    const sorted=latencies.slice().sort((a,b)=>a-b);
    const values=[fps.toFixed(2),ms(waits[0]),ms(latencies[0]),ms(sorted[Math.ceil(sorted.length*.95)-1])];
    all(".readings b",sim).forEach((b,i)=>b.textContent=values[i]);
    const bars=one(".bars",sim);
    bars.replaceChildren();
    latencies.forEach((v,i)=>{
      const bar=document.createElement("span"),pct=waits[i]*100/v;
      bar.style.height=v*100/sorted[sorted.length-1]+"%";
      bar.style.background="linear-gradient(to top,#b3cfc4 "+pct+"%,#087463 "+pct+"%)";
      bar.title="第 "+(i+1)+" 帧　"+ms(v);
      bars.appendChild(bar);
    });
    const quality=mode.selectedIndex>=5 && mode.selectedIndex<=6 ? "短窗出现严重失真。" :
      mode.selectedIndex===7 ? "近车几乎消失，不建议使用。" : mode.selectedIndex===4 ? "直接跳步尚未蒸馏。" : "";
    one(".answer",sim).textContent="首窗 "+counts[0]+" 帧，之后每窗 "+counts[1]+" 帧。"+
      (fps<rate ? "平均生成速度低于输入，继续运行会积压。" : "平均吞吐足够，首帧仍需等待分组和计算。")+quality;
  }
  switches(one(".switch",sim),(_,b)=>{rate=Number(b.dataset.fps);redraw()});
  mode.onchange=redraw;
  redraw();
}
const size=one("#size");
size.onclick=()=>{
  const big=document.documentElement.classList.toggle("big");
  size.setAttribute("aria-pressed",String(big));
  size.textContent=big?"恢复字号":"放大文字";
};
one("#print").onclick=()=>window.print();
let openBefore=[];
window.addEventListener("beforeprint",()=>{
  openBefore=all("details:not([open])");
  openBefore.forEach(d=>d.open=true);
});
window.addEventListener("afterprint",()=>openBefore.forEach(d=>d.open=false));
const links=all("nav a"), chapters=all("main section");
let active=-1;
function position(){
  one("progress").value=Math.min(1,window.scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight));
  let next=0;
  chapters.forEach((s,i)=>{if(s.getBoundingClientRect().top<Math.min(250,innerHeight*.37))next=i});
  if(next===active)return;
  active=next;
  links.forEach((a,i)=>i===active?a.setAttribute("aria-current","location"):a.removeAttribute("aria-current"));
  const nav=one("nav"), a=links[active];
  if(nav.scrollWidth>nav.clientWidth)nav.scrollLeft=a.offsetLeft-(nav.clientWidth-a.offsetWidth)/2;
}
window.addEventListener("scroll",position,{passive:true});
window.addEventListener("resize",position);
position();
const proof=one('.proof21')
if(proof){
  const desc=one('[role=status]',proof),film=one('video',proof)
  all('button',proof).forEach(b=>b.onclick=()=>{
    all('button',proof).forEach(t=>t.setAttribute('aria-pressed',String(t===b)))
    film.pause()
    film.hidden=true
    desc.textContent='正在从本机读取对照视频…'
    film.onloadedmetadata=()=>{film.hidden=false;desc.textContent=b.dataset.note}
    film.onerror=()=>{film.hidden=true;desc.textContent='本机缺少视频或当前浏览器无法播放。文件位置为 '+b.dataset.path+'。公开仓库保留下方的测试结果。'}
    film.preload='auto'
    film.src='../'+b.dataset.path
    film.load()
  })
}

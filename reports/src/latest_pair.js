(()=>{
const [data,images]=JSON.parse(one('#paired').textContent),trip=one('#trip'),local=!!images[trip.value];
let idx=15,blind=false,swap=false;
if(local){
 one('#abbox').innerHTML='<div class="row"><button id="hideAB">隐藏版本名并随机交换</button><button id="autoAB">连播</button><small>每秒 2.5 个观测时刻，浏览速度受设备影响。</small></div><div id="gridAB"></div>';
 one('#hideAB').onclick=()=>{blind=!blind;if(blind)swap=Math.random()<.5;draw()};
 let timer;
 one('#autoAB').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{idx=(idx+1)%data[trip.value].dmd.lp.length;draw()},400);one('#autoAB').textContent=timer?'暂停':'连播'};
}
function draw(){
 const k=trip.value,d=data[k],arr=d.dmd.lp.map((x,i)=>x-d.endpoint.lp[i]),mx=Math.max(...arr.map(Math.abs),1e-8);
 one('#when').textContent='原始第 '+(4*idx+1)+' 张';
 one('#ticks').innerHTML=arr.map((x,i)=>'<button aria-label="第 '+(4*i+1)+' 张" class="'+(i===idx?'sel':'')+'" style="background:'+(blind?'#59737b':x<0?'#057c68':'#b65d28')+';height:'+(blind?25:8+70*Math.abs(x)/mx)+'px"></button>').join('');
 all('#ticks button').forEach((b,i)=>b.onclick=()=>{idx=i;draw()});
 one('#point').innerHTML=blind?'两种训练目标的排列在本次盲看中保持不变。':('当前 LPIPS　V14 同噪声 '+d.v14.lp[idx].toFixed(4)+'　仅终点 '+d.endpoint.lp[idx].toFixed(4)+'　加 DMD '+d.dmd.lp[idx].toFixed(4)+'　差 '+arr[idx].toFixed(5));
 if(!local)return;
 one('#hideAB').textContent=blind?'显示答案':'隐藏版本名并随机交换';
 const names=[k.startsWith('jp')?'前摄实拍':'V15 两步教师','V14 同噪声','V16 仅终点','V16 加 DMD'];
 one('#gridAB').replaceChildren(...(swap?[0,1,3,2]:[0,1,2,3]).map((j,l)=>{
 const name=l>1&&blind?(l===2?'A':'B'):names[j];
 const figure=document.createElement('figure'),cap=document.createElement('figcaption'),img=new Image();
 cap.textContent=name;img.alt=name;img.src=images[k][j][idx];img.width=320;img.style.height='auto';
 figure.append(cap,img);return figure;
 }));
}
trip.onchange=()=>{idx=0;draw()};
one('#backOne').onclick=()=>{idx=Math.max(idx-1,0);draw()};
one('#nextOne').onclick=()=>{idx=Math.min(idx+1,data[trip.value].dmd.lp.length-1);draw()};
draw()
})();

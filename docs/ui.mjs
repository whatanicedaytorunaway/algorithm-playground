import catalog from './catalog.mjs'
const storageKey='algorithm-playground:pages:v1:'+new URL('.',location.href).pathname
let worker, pending
function calculate(ticket,key,params){
 if(pending)pending.reject(Error('Superseded'))
 return new Promise((resolve,reject)=>{
   if(!worker){
     worker=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'})
     worker.onerror=()=>{
       pending?.reject(Error('Worker failed'))
       pending=null
       worker.terminate()
       worker=null
     }
     worker.onmessage=({data})=>{
       if(data.ticket!==pending?.ticket)return
       if(data.error)pending.reject(Error('Experiment failed'))
       else pending.resolve(data.result)
       pending=null
     }
   }
   pending={ticket,resolve,reject}
   worker.postMessage({ticket,key,params})
 })
}
const $=s=>document.querySelector(s), id=s=>$('#'+s), fmt=v=>Number(v.toFixed(4)), str=JSON.stringify
let C,K,S,R,B,pos,mi,row,col,timer,seq=0,db={}
const paths=['M3 3H21V21H3Z M9 3V21 M15 3V21 M3 9H21 M3 15H21','M5 6L18 4L12 19Z M3 6h4 M16 4h4 M10 19h4','M3 18L9 12L13 15L21 5 M14 5H21V12','M4 7H20 M12 3V21 M1 15L5 7L9 15Z M15 15L19 7L23 15Z','M9 3H15 M10 3V10L4 20H20L14 10V3 M8 14H16','M3 7H21V20H3Z M12 3V7 M8 12V14 M16 12V14','M3 10A9 9 0 1 1 5 18 M3 4V10H9 M10 8L16 12L10 16Z','M3 20V13H6V20Z M10 20V8H13V20Z M17 20V3H20V20Z']
const refs=['Attention Is All You Need','Efficient Estimation of Word Representations in Vector Space','Training language models to follow instructions with human feedback','Direct Preference Optimization','Distilling the Knowledge in a Neural Network','ReAct','Playing Atari with Deep Reinforcement Learning','On Calibration of Modern Neural Networks']
function error(msg=''){id('error').hidden=!msg;id('error').textContent=msg}
try{db=JSON.parse(localStorage.getItem(storageKey))||{};if(typeof db!=="object"||Array.isArray(db))db={};for(const k of Object.keys(catalog))if(!db[k]||typeof db[k]!=="object"||Array.isArray(db[k]))db[k]={}}catch{error('无法读取本地记录')}
function save(){try{localStorage.setItem(storageKey,str(db));return true}catch{id('saved').textContent='保存失败，请导出实验'}}
function progress(){
 let n=Object.keys(C).filter(k=>db[k]?.done).length
 $('nav').innerHTML=Object.entries(C).map(([k,s],i)=>`<button class="${k==K?'active':''}" data-k="${k}"><svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" fill="none"><path d="${paths[i]}"/></svg>${s.name}<b>${db[k]?.done?'✓':''}</b></button>`).join('')
 $('nav').querySelectorAll('button').forEach(b=>b.onclick=()=>openLab(b.dataset.k))
 id('progress').innerHTML=`学习进度　${n} / 8<progress value="${n}" max="8"></progress><small>仅保存在此浏览器</small>`
 id('done').textContent=db[K].done?'✓ 已完成 · 撤销':'标为已完成'
 id('menu').innerHTML=Object.keys(C).map(k=>`<option value="${k}">${db[k]?.done?'✓ ':''}${C[k].name} · ${n}/8</option>`).join('')
 id('menu').value=K
}
function fields(p){
 id('fields').innerHTML=S.params.map(([k,l,a,b,h,d])=>{
 let v=p?.[k]??d, flag=b==1&&h==1
 return `<label><span class="between">${l}${flag?`<input type="checkbox" id="p-${k}" ${v?'checked':''}></span>`:`<output>${Number(v)}</output></span><input aria-label="${l}" type="range" id="p-${k}" min="${a}" max="${b}" step="${h}" value="${Number(v)}">`}</label>`
 }).join('')
}
function params(){return Object.fromEntries(S.params.map(([k])=>{let e=id('p-'+k);return [k,e.type=='checkbox'?+e.checked:+e.value]}))}
id('fields').oninput=e=>{if(e.target.type=='range')e.target.closest('label').querySelector('output').value=e.target.value
 id('status').textContent=str(params())==str(R?.params)?'与当前结果一致':'参数已变动 · 运行后更新图表'}
const cases={
 attention:['屏蔽未来词',{mask:1,gain:0}],
 embedding:['增加跨组语料',{noise:8}],
 sft:['计入全部提示损失',{alpha:1}],
 dpo:['平衡正反偏好',{flip:5}],
 distill:['只模仿错误教师',{wrong:1,mix:1,T:2}],
 agent:['将预算缩至两次',{budget:2}],
 rl:['关闭随机探索',{eps:0}],
 risk:['反转测试集关系',{shift:1}]
}
function interpret(f){
 let [x,y,z]=f.m
 switch(K){
 case 'attention':return R.params.mask?'因果掩码已开启。每一行只能读取自己和左侧的词。':'未限制未来位置。上三角权重占全部行权重的 '+(100*z).toFixed(1)+'%。'
 case 'embedding':return '按当前余弦相似度，猫与'+(y>z?'狗':y<z?'车':'狗和车')+'更接近。切换到预测概率，检查它们偏好的上下文。'
 case 'sft':return '当前加权目标为 '+fmt((1-R.params.bad/10)/(1+R.params.alpha))+'。下一步 w 的变化量为 '+fmt(-z*R.params.lr)+'。'
 case 'dpo':return '模型认为 A 更受偏好的概率为 '+fmt(f.maps[1][3][0][1])+'。它和策略实际选 A 的概率是两个不同的量。'
 case 'distill':return '学生在常温下最可能选择 '+f.maps[0][3].filter(r=>r[2]===Math.max(...f.maps[0][3].map(a=>a[2]))).map(r=>'ABC'[f.maps[0][3].indexOf(r)]).join('、')+'。硬标签始终为 A。'
 case 'risk':{let [[tn,fp],[fn,tp]]=f.maps[0][3];return '在 60 条留出记录中，共告警 '+(fp+tp)+' 次，其中误报 '+fp+' 次。另有 '+fn+' 条错误被放行。'}
 case 'rl':return '贪心评估'+(z===1?'到达右端大奖励。':z?'停在左端小奖励。':'在 12 步内没有到达终点。')
 case 'agent':return z?'报价成功，没有提交订单。':pos===R.frames.length-1?'任务未完成。查看最后一条观察，判断是否可以靠增加预算解决。':'尚未完成报价。'
 }
}
function openLab(k,imp){
 id('challenge').textContent='对照实验 · '+cases[k][0]
 id('saved').textContent='笔记保存在本浏览器' 
 stop(); K=k; S=C[K]; db.last=k; db[k]??={}; R=B=null; mi=0;row=k=='attention'?4:0;col=k=='attention'?6:0
 progress();fields(imp?.params||db[k].params)
 $('h1').innerHTML=S.name+'<span>'+S.en+'</span>'
 id('crumb').innerHTML='<span>算法实验室　/　</span>'+S.name
 id('model').textContent=k=='agent'?'规则模拟 · 无 LLM':k=='attention'?'手设向量 · 单头':'教学微型模型'
 for(let x of ['desc','formula','data','q','a'])id(x).textContent=(x==='desc'?'合成示例 · ':'')+S[x]
 id('cite').innerHTML=`延伸阅读 · ${refs[Object.keys(C).indexOf(k)]} <a href="https://arxiv.org/abs/${S.ref}" target="_blank" rel="noreferrer">arXiv ${S.ref} ↗</a>（需联网）`
 id('notes').value=db[k].notes||'';$('details').open=false
 id('hint').innerHTML='<h2>试一试</h2><p>'+S.q+'</p><small>先固定一组结果，再改变一个变量。点击矩阵中的数值查看细节。</small>'
 id('view').hidden=true;id('base').innerHTML=''
 window.scrollTo(0,0);run(imp)
}
function stop(){clearInterval(timer);timer=null;id('play').textContent='播放'}
async function run(imp){
 let ticket=++seq;stop();error();id('status').textContent='正在计算…';id('run').disabled=true;id('play').disabled=true
 try{
 let result=await calculate(ticket,K,params());if(ticket!=seq)return
 R=result;db[K].params=R.params;const saved=save()
 pos=R.frames.length-1;id('view').hidden=false
 id('maps').innerHTML=R.frames[0].maps.map(([t],i)=>`<option value="${i}">${t}</option>`).join('');id('maps').value=mi
 id('scrub').max=pos;id('status').textContent=str(params())!=str(R.params)?'参数已变动 · 运行后更新图表':imp?'已复跑配置 · 本地笔记未覆盖':saved?'✓ 已计算 · 配置已保存':'已计算 · 存储不可用'
 if(typeof imp?.notes==='string'&&imp.notes){let box=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');s.textContent='查看导入笔记';p.textContent=imp.notes;box.append(s,p);id('hint').append(box)}
 draw()
 }catch(e){if(ticket!=seq)return;console.error(e);error('计算失败，请通过 HTTP(S) 打开页面，并检查浏览器是否支持模块 Worker。');id('status').textContent='未更新'}finally{if(ticket==seq){id('run').disabled=false;id('play').disabled=false}}
}
function draw(){
 let f=R.frames[pos],a=K=='attention',b=B?.frames[Math.min(pos,B.frames.length-1)],agent=K=='agent'
 id('diagnosis').textContent=interpret(f)
 id('vis').textContent=a?'词元关联':agent?'调用轨迹':S.metrics[0]+'曲线'
 id('player').style.display=a?'none':'flex';id('scrub').value=pos;id('tick').textContent=pos+' / '+(R.frames.length-1)
 id('trace').hidden=!f.n;id('trace').textContent=f.n
 $('.stats').innerHTML=f.m.map((v,i)=>`<div><small>${S.metrics[i]}</small><strong>${fmt(v)}</strong>${b?`<small>Δ ${fmt(v-b.m[i])}</small>`:''}</div>`).join('')
 id('flow').style.display=a?'block':'none';id('plot').innerHTML=''
 if(a){
 let [,w,,A]=f.maps[0],r=A[row],x=i=>(i+.5)*100
 id('flow').innerHTML='<div>'+w.map((v,i)=>`<button data-i="${i}" class="${i==row?'active':''}">${v}</button>`).join('')+'</div><svg viewBox="0 0 700 82">'+r.map((v,i)=>`<path d="M${x(row)} 0 C${x(row)} 46 ${x(i)} 20 ${x(i)} 63" stroke="#008372" stroke-width="${1+v*12}" opacity="${v?0.25+v*.75:0}" fill="none"/><text x="${x(i)}" y="80" text-anchor="middle" font-size="17" fill="#32645e">${(100*v).toFixed(1)}%</text>`).join('')+'</svg>'
 id('flow').querySelectorAll('button').forEach(el=>el.onclick=()=>{row=+el.dataset.i;mi=0;id('maps').value=0;col=A[row].indexOf(Math.max(...A[row]));draw()})
 }else if(!agent){
 let vals=r=>r.frames.map(v=>v.m[0]),y=vals(R),z=B?vals(B):[],all=y.concat(z),lo=Math.min(...all),hi=Math.max(...all),N=Math.max(y.length,z.length)-1
 let X=i=>65+522*i/N,Y=v=>hi==lo?108:185-155*(v-lo)/(hi-lo),line=(arr,c)=>`<polyline points="${arr.map((v,i)=>X(i)+','+Y(v)).join(' ')}" fill="none" stroke="${c}" stroke-width="3"/>`
 id('plot').innerHTML='<svg viewBox="0 0 610 220">'+[0,.25,.5,.75,1].map(t=>`<path d="M65 ${30+t*155}h522" stroke="#e3e8ec"/><text x="54" y="${35+t*155}" fill="#748195" text-anchor="end">${(hi-(hi-lo)*t).toFixed(3)}</text>`).join('')+line(z,'#e2a345')+line(y,'#00796d')+`<path d="M${X(pos)} 20V185" stroke="#536675" stroke-dasharray="4 4"/><circle cx="${X(pos)}" cy="${Y(y[pos])}" r="6" fill="#00796d"/><text x="65" y="209">0</text><text x="587" y="209" text-anchor="end">${N}</text></svg>`
 id('plot').onclick=e=>{let rect=id('plot').getBoundingClientRect();stop();pos=Math.min(y.length-1,Math.max(0,Math.round(((e.clientX-rect.left)/rect.width*610-65)*N/522)));draw()}
 }
 let [title,rs,cs,M]=f.maps[mi],flat=M.flat(),max=Math.max(1e-10,...flat.map(Math.abs)),neg=Math.min(...flat)<0
 if(row>=rs.length)row=0;if(col>=cs.length)col=0
 let cell=(v,i,j)=>{let t=Math.abs(v)/max
 return `<td tabindex="0" data-i="${i}" data-j="${j}" class="${row==i&&col==j?'pick':''}" style="background:rgba(${v<0?'182,83,39':'0,119,109'},${.045+.955*t});color:${t>.62?'white':'#213544'}">${Number.isInteger(v)?v:v.toFixed(2)}</td>`}
 id('matrix').innerHTML=`<div class="between" style="margin-top:19px"><b>${title} · ${rs.length}×${cs.length}</b><small>${neg?'负值橙色 · ':''}0<span class="ramp"></span>${fmt(max)}</small></div><div class="box"><table><tr><th>${a&&mi<2?'Q / K':''}</th>${cs.map(v=>'<th>'+v+'</th>').join('')}</tr>${M.map((r,i)=>`<tr class="${i==row?'sel':''}"><th>${rs[i]}</th>${r.map((v,j)=>cell(v,i,j)).join('')}</tr>`).join('')}</table></div>`
 let r=M[row],best=r.indexOf(Math.max(...r))
 id('read').innerHTML=`${rs[row]} → ${cs[col]}　<b>${r[col].toFixed(6)}</b>`+(b?'　对照 '+b.maps[mi][3][row][col].toFixed(6):'')+(a&&!mi?`<br>行和 ${r.reduce((x,y)=>x+y,0).toFixed(4)}　最高权重指向「${cs[best]}」 · ${(100*r[best]).toFixed(1)}%`:'')
}
id('matrix').onclick=e=>{if(e.target.tagName=='TD'){row=+e.target.dataset.i;col=+e.target.dataset.j;draw()}}
id('matrix').onkeydown=e=>{if(e.key=='Enter')e.target.click()}
id('maps').onchange=e=>{mi=+e.target.value;col=0;draw()}
id('play').onclick=()=>{if(!R)return;if(timer)return stop();if(pos==R.frames.length-1)pos=0;draw();id('play').textContent='暂停';timer=setInterval(()=>{pos++;draw();if(pos==R.frames.length-1)stop()},K=='agent'?1000:135)}
id('scrub').oninput=e=>{stop();pos=+e.target.value;draw()}
id('menu').onchange=e=>openLab(e.target.value)
id('run').onclick=()=>run()
id('reset').onclick=()=>{fields();run()}
id('challenge').onclick=()=>{if(!R)return;id('freeze').click();fields({...R.params,...cases[K][1]});run()}
id('freeze').onclick=()=>{if(!R)return;B=R;id('base').innerHTML='<p>曲线对照用橙色。Δ 取同一步，超出时取对照末步。</p>'+str(B.params)+'<br><button>移除对照</button>';$('#base button').onclick=()=>{B=null;id('base').innerHTML='';draw()};draw()}
id('notes').oninput=e=>{db[K].notes=e.target.value;id('saved').textContent='已自动保存';save()}
id('done').onclick=()=>{db[K].done=!db[K].done;save();progress()}
id('export').onclick=()=>{if(!R)return;let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([str({...R,notes:db[K].notes||'',done:!!db[K].done,baseline:B?.params,step:pos})],{type:'application/json'}));a.download=K+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)}
id('importBtn').onclick=()=>id('file').click()
id('file').onchange=async e=>{try{let f=e.target.files[0];if(!f)return;if(f.size>3000000)throw Error()
 let o=JSON.parse(await f.text());if(!o || (o.notes!=null&&typeof o.notes!=='string') || !Object.keys(C).includes(o.key)||o.version!==1||!C[o.key].params.every(([k,l,a,b,h])=>{let v=o.params[k];return typeof v=='number'&&v>=a&&v<=b&&Math.abs(v/h-Math.round(v/h))<1e-7}))throw Error()
 openLab(o.key,o)
 }catch{error('请选择本实验室导出的有效 JSON 文件。')}finally{e.target.value=''}}
C=catalog
openLab(Object.keys(C).includes(db.last)?db.last:'attention')

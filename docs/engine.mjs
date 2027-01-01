import catalog from './catalog.mjs';

// MT19937 with a one-word integer seed. Match the order of random draws
// used by the Python reference for random() and randrange(2).
function sampler(seed) {
  const state = new Uint32Array(624);
  state[0] = 19650218;
  const mix = (x, factor) => Math.imul(x ^ (x >>> 30), factor);
  for (let i=1; i<624; i++) state[i] = mix(state[i-1],1812433253) + i;
  let cursor = 1;
  function blend(count, factor, offset) {
    for (let j=0; j<count; j++) {
      state[cursor] = (state[cursor] ^ mix(state[cursor-1],factor)) + offset(cursor);
      if (++cursor === 624) {
        state[0] = state[623];
        cursor = 1;
      }
    }
  }
  blend(624,1664525,()=>seed);
  blend(623,1566083941,i=>-i);
  state[0] = 0x80000000;
  cursor = 0;
  function word() {
    const i = cursor;
    cursor = (i+1)%624;
    const pair = (state[i]&0x80000000) | (state[cursor]&0x7fffffff);
    state[i] = state[(i+397)%624] ^ (pair>>>1) ^ ((pair&1) ? 0x9908b0df : 0);
    let n = state[i];
    n ^= n>>>11;
    n ^= (n<<7)&0x9d2c5680;
    n ^= (n<<15)&0xefc60000;
    return (n ^ (n>>>18))>>>0;
  }
  return {
    uniform: () => ((word()>>>5)*67108864 + (word()>>>6))/9007199254740992,
    action() {
      let a;
      do { a = word()>>>30; } while (a>=2);
      return a;
    }
  };
}

const range = n => Array.from({length:n},(_,i)=>i);
// Compensate low-order rounding errors in sums as in modern Python.
function sum(a) {
  let high=0, low=0;
  for (const x of a) {
    const next=high+x;
    low+=Math.abs(high)>=Math.abs(x) ? (high-next)+x : (x-next)+high;
    high=next;
  }
  return high+low;
}
// Exact binary halfway cases at five decimal places are odd multiples of 1/64.
function formatDelta(x) {
  if (Math.abs(x*64)%2!==1) return x.toFixed(5);
  const i=Math.floor(x*100000);
  return ((i+Math.abs(i%2))/100000).toFixed(5);
}
const dot = (a,b) => sum(a.map((v,i)=>v*b[i]));
const ln = v => Math.log(Math.max(v,1e-300));
const sig = x => 1/(1+Math.exp(-Math.max(-700,Math.min(x,700))));
function soft(a) {
  const peak = Math.max(...a);
  const z = a.map(x=>Math.exp(x-peak)), total=sum(z);
  return z.map(x=>x/total);
}
const transpose = a => a[0].map((_,i)=>a.map(r=>r[i]));
const product = (a,b) => a.map(r=>transpose(b).map(c=>dot(r,c)));
const dims = n => range(n).map(i=>'d'+(i+1));
const mat = (title,r,c,x) => [title,[...r],[...c],x.map(row=>row.slice())];
const frame = (t,m,...maps) => ({t,m,maps,n:''});

function attention({T,mask,scale,gain}) {
  const w='小猫 坐 在 窗边 看 着 飞鸟'.split(' ');
  const x=[[2,.5,0,-1],[0,1,1,0],[0,.5,0,1],[1,0,2,1],[2,0,1,2],[0,1,0,.5],[.5,2,2,0]];
  const q=x.map(row=>row.map(v=>gain*v));
  const k=x.map(([a,b,c,d])=>[b,a,d,c]);
  const scores=q.map(a=>k.map(b=>dot(a,b)/((scale?2:1)*T)));
  const A=scores.map((row,i)=>soft(row.map((v,j)=>mask && j>i ? -Infinity : v)));
  const entropy=-sum(A.flat().map(v=>v*ln(v)))/w.length;
  const future=sum(A.map((r,i)=>sum(r.slice(i+1))))/w.length;
  return [frame(0,[entropy,Math.max(...A.flat()),future],
    mat('注意力权重 A',w,w,A),mat('掩码前分数',w,w,scores),
    mat('查询 Q',w,dims(4),q),mat('键 K',w,dims(4),k),
    mat('值 V = X',w,dims(4),x),mat('输出 Y',w,dims(4),product(A,x)))];
}

function embedding({lr,steps,seed,noise}) {
  const rng=sampler(seed);
  const [E,U]=range(2).map(()=>range(4).map(()=>range(3).map(()=>-.3+.6*rng.uniform())));
  const C=[[3,3,noise,noise],[3,3,0,0],[0,0,3,3],[0,0,3,3]];
  const w='猫狗车船', z='吃睡开停', N=24+2*noise;
  return range(steps+1).map(t=>{
    const P=product(E,transpose(U)).map(soft);
    const loss=-sum(C.map((c,i)=>dot(c,P[i].map(ln))))/N;
    const D=C.map((c,i)=>c.map((y,j)=>(sum(c)*P[i][j]-y)/N));
    const G=product(D,U), H=product(transpose(D),E);
    const S=E.map(a=>E.map(b=>dot(a,b)/Math.max(1e-16,Math.sqrt(dot(a,a)*dot(b,b)))));
    const f=frame(t,[loss,S[0][1],S[0][2]],
      mat('余弦相似度',w,w,S),mat('预测概率',w,z,P),mat('配对次数',w,z,C),
      mat('词向量 E',w,dims(3),E),mat('上下文 U',z,dims(3),U),
      mat('∇E',w,dims(3),G),mat('∇U',z,dims(3),H));
    for (const [X,B] of [[E,G],[U,H]]) {
      X.forEach((row,i)=>row.forEach((_,j)=>row[j]-=lr*B[i][j]));
    }
    return f;
  });
}

function sft({lr,steps,alpha,bad}) {
  let w=-1;
  const r=1-bad/10;
  return range(steps+1).map(t=>{
    const p=sig(w), a=-ln(1-p), b=-r*ln(p)+(1-r)*a;
    const g=p-r/(alpha+1);
    const f=frame(t,[(alpha*a+b)/(1+alpha),p,g],
      mat('按位置分解',['提示','回答'],['目标 A','预测 A','CE','梯度贡献'],
        [[0,p,a,alpha*p/(1+alpha)],[r,p,b,(p-r)/(1+alpha)]]),
      mat('共享参数',['输出头'],['w','∇w','Δw'],[[w,g,-lr*g]]));
    w-=lr*g;
    return f;
  });
}

function dpo({lr,steps,beta,ref,flip}) {
  const w0=ln(ref/(1-ref)), r=1-flip/10;
  let w=w0;
  return range(steps+1).map(t=>{
    const p=sig(w), d=w-w0, h=sig(beta*d), g=beta*(h-r);
    const f=frame(t,[-r*ln(h)-(1-r)*ln(1-h),p,d],
      mat('策略对照','AB',['参考','当前','隐式奖励'],
        [[ref,p,beta*ln(p/ref)],[1-ref,1-p,beta*ln((1-p)/(1-ref))]]),
      mat('偏好梯度',['A ≻ B'],['标签','预测','w','∇w'],[[r,h,w,g]]));
    w-=lr*g;
    return f;
  });
}

function distill({lr,steps,T,mix,wrong}) {
  const u=wrong?[2,4,-1]:[4,2,-1], q=soft(u.map(v=>v/T));
  let z=[0,0,0];
  return range(steps+1).map(t=>{
    const p=soft(z.map(v=>v/T)), a=soft(z);
    const kl=sum(q.map((x,i)=>x*(ln(x)-ln(p[i]))));
    const g=a.map((v,i)=>(1-mix)*(v-Number(i===0))+mix*T*(p[i]-q[i]));
    const f=frame(t,[mix*T*T*kl-(1-mix)*ln(a[0]),a[0],kl],
      mat('类别概率','ABC',['教师 T','学生 T','学生 1','硬标签'],transpose([q,p,a,[1,0,0]])),
      mat('输出层','ABC',['教师','学生','∇学生'],transpose([u,z,g])));
    z=z.map((v,i)=>v-lr*g[i]);
    return f;
  });
}

function agent({item,qty,budget,invalid,retry}) {
  const stock=[[12,5],[20,2],[7,8]], out=[], trace=[];
  function lookup(id) {
    if (!Number.isInteger(id) || !stock[id-1]) throw Error('id 必须是有效整数');
    return stock[id-1];
  }
  function quote(price,qty) {
    if (![price,qty].every(v=>Number.isInteger(v)&&v>0)) throw Error('需要正整数');
    return price*qty;
  }
  let err=0, ok=0, price=0, count=0, total=0;
  function record(t,msg) {
    trace.push(msg);
    const f=frame(t,[budget-t,err,ok],
      mat('状态记录',['商品 '+item],['需求','单价','库存','总价'],[[qty,price,count,total]]),
      mat('模拟目录','123',['单价','库存'],stock));
    f.n=trace.join('\n');
    out.push(f);
  }
  record(0,`请求商品 ${item} × ${qty}，未知数值以 0 占位。`);
  for (let t=1;t<=budget;t++) {
    let end=false,msg;
    if (!price) {
      const arg=invalid && t===1 ? String(item) : item;
      msg=`lookup(id=${typeof arg==='string'?"'"+arg+"'":arg}) → `;
      try {
        [price,count]=lookup(arg);
        msg+=`单价 ${price}，库存 ${count}`;
        if (count<qty) { msg+=' · 缺货，停止'; end=true; }
      } catch (e) {
        err++; end=!retry;
        msg+=e.message+(end?' · 停止':' · 请求修正');
      }
    } else {
      total=quote(price,qty); ok=1; end=true;
      msg=`quote(price=${price}, qty=${qty}) → ${total} · 完成`;
    }
    if (t===budget && !end) msg+=' · 预算耗尽';
    record(t,msg);
    if (end) break;
  }
  return out;
}

function rl({episodes,eps,gamma,lr,seed}) {
  const rng=sampler(seed), Q=range(6).map(()=>[0,0]), rewards=[];
  const policy=s=>Number(Q[s][1]>Q[s][0]);
  function walk(train) {
    let s=2, delta=0, r=0;
    const path=[s];
    for (let i=0;i<12;i++) {
      const a=train && rng.uniform()<eps ? rng.action() : policy(s);
      const j=s+2*a-1;
      path.push(j);
      r=j===0 ? .1 : j===5 ? 1 : 0;
      delta=r+gamma*Math.max(...Q[j])-Q[s][a];
      if (train) Q[s][a]+=lr*delta;
      s=j;
      if (r) break;
    }
    return [r,path.join(' → '),delta];
  }
  return range(episodes+1).map(t=>{
    const [r,path,d]=t?walk(true):[0,'尚未采样',0];
    if (t) rewards.push(r);
    const [g,p]=walk(false);
    const f=frame(t,[sum(rewards.slice(-10))/Math.max(1,Math.min(t,10)),r,g],
      mat('动作价值 Q','1234',['向左','向右'],Q.slice(1,5)),
      mat('贪心策略','1234',['向左','向右'],[1,2,3,4].map(s=>[1-policy(s),policy(s)])));
    f.n=`训练轨迹  ${path}（末步 Δ = ${formatDelta(d)}）\n贪心轨迹  ${p}`;
    return f;
  });
}

function risk({lr,steps,threshold,shift,seed}) {
  const rng=sampler(seed), X=[], Y=[];
  for (let i=0;i<180;i++) {
    const a=-1+2*rng.uniform(), b=-1+2*rng.uniform();
    X.push([1,a,b]);
    Y.push(Number(rng.uniform()<sig(-1+2*a+(shift && i>=120?-3:3)*b)));
  }
  let w=[0,0,0];
  const features=transpose(X.slice(0,120));
  return range(steps+1).map(t=>{
    const P=X.map(x=>sig(dot(w,x)));
    const losses=P.map((p,i)=>-ln(Y[i]?p:1-p));
    const g=features.map(c=>sum(c.map((v,i)=>(P[i]-Y[i])*v))/120);
    const cm=[[0,0],[0,0]];
    for (let i=120;i<180;i++) cm[Y[i]][Number(P[i]>=threshold)]++;
    const f=frame(t,[sum(losses.slice(0,120))/120,sum(losses.slice(120))/60,cm[1][1]/Math.max(1,sum(cm[1]))],
      mat('测试混淆矩阵',['正确','错误'],['放行','告警'],cm),
      mat('参数与梯度',['偏置','难度','不确定度'],['w','∇w'],transpose([w,g])),
      mat('测试前六条','123456',['难度','不确定度','错误','预测'],
        X.slice(120,126).map((x,i)=>[...x.slice(1),Y[i+120],P[i+120]])));
    w=w.map((v,i)=>v-lr*g[i]);
    return f;
  });
}

const experiments={attention,embedding,sft,dpo,distill,agent,rl,risk};
export function run(key,input={}) {
  if (typeof key!=='string' || !Object.hasOwn(catalog,key) || !input ||
      typeof input!=='object' || Array.isArray(input)) throw Error('Unknown experiment or parameters');
  const params={}, {metrics,params:spec}=catalog[key];
  for (const [k,label,lo,hi,h,d] of spec) {
    const v=Object.hasOwn(input,k)?input[k]:d;
    if (!Number.isFinite(v) || v<lo || v>hi || Math.abs(v/h-Math.round(v/h))>1e-7)
      throw RangeError(label);
    params[k]=h===1?Math.trunc(v):Number(v.toFixed(6));
  }
  if (Object.keys(input).some(k=>!Object.hasOwn(params,k))) throw Error('Unknown parameter');
  return {version:1,key,params,metrics,frames:experiments[key](params)};
}

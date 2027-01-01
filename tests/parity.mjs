// Run from repository root with Node 20+ and Python 3.10+.
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {run} from '../docs/engine.mjs';
import catalog from '../docs/catalog.mjs';

const variants={
  attention:[{mask:1,gain:0},{scale:0,T:.2,gain:3},{mask:1,T:2.4}],
  embedding:[{seed:7,noise:8},{seed:999,steps:160},{seed:0,lr:3.5,noise:3}],
  sft:[{alpha:1},{bad:10},{lr:0,steps:3}],
  dpo:[{flip:5},{flip:10},{beta:3,ref:.95,lr:.1}],
  distill:[{mix:1,wrong:1,T:2},{T:.2,mix:.3},{T:5,mix:0}],
  agent:[{budget:2},{retry:0},{item:2,qty:3},{invalid:0,item:3,qty:8}],
  rl:[{eps:0},{seed:0,eps:1},{seed:999,gamma:0},{seed:7,eps:.65}],
  risk:[{threshold:0},{threshold:1},{seed:7,shift:1},{seed:999},{seed:0,lr:4.5}]
};
const py=`
import sys,json
sys.path.insert(0,'tests')
from reference import run,spec
results=[]
for k,p in json.load(sys.stdin):
    try: results.append(run(k,p))
    except (ValueError,KeyError,TypeError): results.append(None)
print(json.dumps([{k:{a:b for a,b in s.items() if a!='fn'} for k,s in spec.items()},results],ensure_ascii=False,allow_nan=False))
`;
let total=0, invalid=0, frames=0;
for(const [key,{params}] of Object.entries(catalog)) {
  const cases=[{},...variants[key],...[2,3].map(i=>Object.fromEntries(params.map(p=>[p[0],p[i]])))];
  const bad=[{unexpected:0},...params.flatMap(([name,,lo,hi,h])=>
    [lo-h,hi+h,lo+h/2,true,'1',null].map(v=>({[name]:v})))];
  const input=JSON.stringify([...cases,...bad].map(p=>[key,p]));
  const proc=spawnSync('python3',['-B','-c',py],{input,encoding:'utf8',maxBuffer:16000000});
  assert.equal(proc.status,0,proc.stderr);
  const [spec,results]=JSON.parse(proc.stdout);
  assert.deepEqual(spec,catalog);
  let peak=0, count=0, stress=false;
  function compare(x,y) {
    if(typeof x==='number') {
      assert.equal(typeof y,'number');
      const d=Math.abs(x-y);
      assert(d<=(stress ? 1e-3 : 1e-10),`${key}: ${x} vs ${y}`);
      peak=Math.max(peak,d);
    } else if(x && typeof x==='object') {
      assert.deepEqual(Object.keys(x).sort(),Object.keys(y).sort());
      for(const k of Object.keys(x)) compare(x[k],y[k]);
    } else assert.equal(x,y);
  }
  cases.forEach((p,i)=>{
    const result=run(key,p);
    assert.deepEqual(run(key,p),result);
    stress=key==='embedding' && p.lr===5 && p.steps===160 && p.seed===999 && p.noise===8;
    if(stress) console.log('embedding before stress case',peak);
    compare(result,results[i]);
    count+=result.frames.length;
  });
  bad.forEach((p,i)=>{
    assert.equal(results[i+cases.length],null);
    assert.throws(()=>run(key,p));
  });
  console.log(key,cases.length,bad.length,count,peak);
  total+=cases.length; invalid+=bad.length; frames+=count;
}
console.log({total,invalid,frames});

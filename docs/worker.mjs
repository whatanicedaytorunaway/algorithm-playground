import {run} from './engine.mjs';
self.onmessage=({data:{ticket,key,params}})=>{
  try { self.postMessage({ticket,result:run(key,params)}); }
  catch { self.postMessage({ticket,error:true}); }
};

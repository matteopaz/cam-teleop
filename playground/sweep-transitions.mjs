import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {readFileSync, writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import load from '@mujoco/mujoco';
import {Vector3, Quaternion} from 'three';
import {ArmIK, defaults, loadPandaModel, rotationError} from './diff-ik.js';

const speeds = [.1,.25,.5,1,2,4,'step'];
const baseline = {...defaults, strict:true};
const previous = {...baseline, positionGain:27, rotationGain:0, rotationScale:.01, damping:.3, posture:0, workspaceGain:1.85, feedforward:1.5};
function rng(seed) {return () => ((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);}
function buildCases(arm,mj,seed,count){
  const random=rng(seed), cases=[];
  function fk(q){arm.data.qpos.set(q);mj.mj_forward(arm.model,arm.data);return arm.pose();}
  for(let i=0;i<count;i++){
    arm.reset();
    const q=Array.from(arm.data.qpos.slice(0,7),(a,j)=>a+(random()-.5)*[1.4,.65,.85,.7,.75,.65,1][j]);
    const start=fk(q), shortest=[.055,.105,.16,.22][i%4];
    let end;
    for(let attempt=0;attempt<2000;attempt++){
      const next=q.map(a=>a+(random()-.5)*1.1);
      if(next.some((a,j)=>a<arm.model.jnt_range[2*j]+.03||a>arm.model.jnt_range[2*j+1]-.03))continue;
      const trial=fk(next),len=start.position.distanceTo(trial.position);
      if(len>=shortest&&len<shortest+.05&&trial.position.z>.18&&start.position.z>.15){end=trial;break;}
    }
    if(!end)throw Error('No eligible transition '+i);
    for(const speed of speeds)cases.push({q,start,end,speed,profile:i%3,gap:i%5===2,phase:i%4*10,id:i});
  }
  return cases;
}
function fraction(u,profile){u=Math.min(1,Math.max(0,u));if(profile===0)return u;if(profile===1)return u*u*(3-2*u);return u<.25?-.18*u/.25:-.18+1.18*(u-.25)/.75;}
function trial(arm,mj,c,s){
  arm.reset();arm.data.qpos.set(c.q);mj.mj_forward(arm.model,arm.data);arm.refresh();
  const origin=c.start.position,d=c.end.position.clone().sub(origin),len=d.length();
  const rot=rotationError(c.end.orientation,c.start.orientation),angle=rot.length(),axis=rot.clone().normalize();
  const T=c.speed==='step'?0:1000*len*[1,1.5,1.18/.75][c.profile]/c.speed;
  const dt=1000/s.rate,goal=arm.pose(),v={linear:new Vector3(),angular:new Vector3()},rotBase=c.start.orientation.clone(),base=origin.clone(),scratch=new Vector3();
  const at=t=>T?fraction(t/T,c.profile):1, gain=s.workspaceGain/defaults.workspaceGain;
  let last=0,lastFrame=0,anchor=0,expiry=-1,prev=T?0:len*len,sum=0,entered=-1,entrySum=0,peak=0;
  for(let i=0;i*dt<T+2000;i++){
    const t=i*dt,frame=Math.floor((t+c.phase)/40)*40-c.phase;
    const missing=c.gap&&frame>=T*.30&&frame<T*.30+120;
    if(!T&&i===0){goal.position.copy(origin).addScaledVector(d,gain);goal.orientation.copy(c.end.orientation);}
    if(T&&frame>lastFrame&&!missing){
      const u=at(frame),span=frame-lastFrame;
      if(span>s.timeout){base.copy(arm.pose().position);rotBase.copy(arm.pose().orientation);anchor=u;}
      goal.position.copy(base).addScaledVector(d,gain*(u-anchor));
      goal.orientation.setFromAxisAngle(axis,angle*(u-anchor)).multiply(rotBase);
      v.linear.copy(d).multiplyScalar(gain*(u-last)*1000/span);v.angular.copy(rot).multiplyScalar((u-last)*1000/span);
      expiry=span>s.timeout?-1:t+span;last=u;lastFrame=frame;
    }
    arm.step(T&&t-lastFrame>s.timeout?null:goal,s,dt/1000,t<expiry?v:null);
    const pose=arm.pose(),e=pose.position.distanceToSquared(scratch.copy(origin).addScaledVector(d,at(t+dt)));
    if(!Number.isFinite(e))throw Error('Nonfinite error');
    sum+=(prev+e)*dt/2000;prev=e;peak=Math.max(peak,Math.sqrt(e));
    if(t+dt>=T&&e<=.0025*len*len){
      if(entered<0){entered=t+dt;entrySum=sum;}
      if(t+dt-entered>=200)return {ise:entrySum*1e6,settle:entered-T,peak:peak*1000,angle:pose.orientation.angleTo(c.end.orientation)*180/Math.PI};
    }else entered=-1;
  }
  return {ise:sum*1e6,settle:null,peak:peak*1000,angle:arm.pose().orientation.angleTo(c.end.orientation)*180/Math.PI};
}
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
if(!isMainThread){
  const mj=await load(),arm=new ArmIK(mj,loadPandaModel(mj,gunzipSync(readFileSync(new URL('./panda/panda.mjb.gz',import.meta.url)))));
  const sets={train:buildCases(arm,mj,27091,9),test:buildCases(arm,mj,94061,18)};
  parentPort.on('message',({id,set,s})=>{
    const rows=sets[set].map(c=>({...trial(arm,mj,c,s),speed:c.speed,id:c.id,length:c.start.position.distanceTo(c.end.position)}));
    parentPort.postMessage({id,s,rows,fail:rows.filter(r=>r.settle===null).length,mean:avg(rows.map(r=>r.ise))});
  });
}else{
  const workers=Array.from({length:6},()=>new Worker(new URL(import.meta.url)));
  async function batch(settings,set){
    const results=[];let next=0;
    await Promise.all(workers.map(async w=>{while(next<settings.length){const id=next++;const result=await new Promise((resolve,reject)=>{w.once('message',resolve);w.once('error',reject);w.postMessage({id,s:settings[id],set});});w.removeAllListeners('error');results[id]=result;}}));
    return results;
  }
  const random=rng(751),choices={positionGain:[16,22,27,30],rotationGain:[0,5,15,25],rotationScale:[.01,.08,.25,.5],damping:[.01,.035,.12,.22,.3],posture:[0,.015,.1,.2],speed:[1.6,1.9,2.3,2.6],acceleration:[.65,.85,1],workspaceGain:[1.85,1.9,defaults.workspaceGain,1.96],feedforward:[0,.6,1,1.25,1.5],rate:[50,100,200],timeout:[100,250,500,1000],strict:[true,false]};
  const candidates=[baseline,previous,{...baseline,positionGain:23,feedforward:1}];
  for(let i=0;i<45;i++){const s={...baseline};for(const [k,values] of Object.entries(choices))s[k]=values[Math.floor(random()*values.length)];candidates.push(s);}
  const rank=(a,b)=>a.fail-b.fail||a.mean-b.mean;
  let results=await batch(candidates,'train'),best=[...results].sort(rank)[0];
  const neighbors=[];for(const [k,vs] of Object.entries(choices))for(const value of vs)if(value!==best.s[k])neighbors.push({...best.s,[k]:value});
  results.push(...await batch(neighbors,'train'));best=[...results].sort(rank)[0];
  const test=await batch([baseline,previous,best.s],'test');
  writeFileSync(new URL('./transition-sweep-results.json',import.meta.url),JSON.stringify({training:results.map(({s,fail,mean})=>({s,fail,mean})),winner:best.s,test}));
  console.log('winner',best.s,'training',best.fail,best.mean,'candidates',results.length);
  for(const r of test){console.log('overall',r.fail,r.mean,'angle',avg(r.rows.map(x=>x.angle)));for(const speed of speeds){const xs=r.rows.filter(x=>x.speed===speed);console.log(speed,avg(xs.map(x=>x.ise)),xs.filter(x=>x.settle===null).length,Math.max(...xs.map(x=>x.peak)));}}
  await Promise.all(workers.map(w=>w.terminate()));
}

import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {readFileSync, writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import load from '@mujoco/mujoco';
import {Vector3, Quaternion} from 'three';
import {ArmIK, defaults, parameters, loadPandaModel, rotationError} from './diff-ik.js';

const speeds = [.1,.25,.5,1,2,4,'step'];
const baseline = {...defaults, strict:true};
const previous = {...baseline, positionGain:30, rotationGain:0, rotationScale:.08, damping:.22, speed:1.6, feedforward:0};
function rng(seed) {return () => ((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);}
function buildCases(arm,mj,seed,count,checkContacts=false){
  function clearOfContact(){
    for(let i=0;i<arm.data.ncon;i++){
      const c=arm.data.contact.get(i);
      if(c.dist>=0)continue;
      const robotContact=[c.geom1,c.geom2].some(g=>{
        const name=mj.mj_id2name(arm.model,mj.mjtObj.mjOBJ_BODY.value,arm.model.geom_bodyid[g]);
        return /^(link[0-7]|hand|left_finger|right_finger)$/.test(name);
      });
      if(robotContact)return false;
    }
    return true;
  }
  const random=rng(seed), cases=[];
  function fk(q){arm.data.qpos.set(q);mj.mj_forward(arm.model,arm.data);return arm.pose();}
  for(let i=0;i<count;i++){
    arm.reset();
    const q=Array.from(arm.data.qpos.slice(0,7),(a,j)=>a+(random()-.5)*[1.4,.65,.85,.7,.75,.65,1][j]);
    const start=fk(q), shortest=[.055,.105,.16,.22][i%4];
    if(checkContacts && !clearOfContact()){i--;continue;}
    let end;
    for(let attempt=0;attempt<2000;attempt++){
      const next=q.map(a=>a+(random()-.5)*1.1);
      if(next.some((a,j)=>a<arm.model.jnt_range[2*j]+.03||a>arm.model.jnt_range[2*j+1]-.03))continue;
      const trial=fk(next),len=start.position.distanceTo(trial.position);
      if(len>=shortest&&len<shortest+.05&&trial.position.z>.18&&start.position.z>.15&&(!checkContacts||clearOfContact())){end=trial;break;}
    }
    if(!end)throw Error('No eligible transition '+i);
    const kind=i%6===4?'turn':i%6===5?'translation':'coupled';
    if(kind==='turn')end.position.copy(start.position);
    if(kind==='translation')end.orientation.copy(start.orientation);
    for(const speed of speeds)cases.push({q,start,end,kind,speed,profile:i%3,gap:i%5===2,phase:i%4*10,id:i});
  }
  return cases;
}
function fraction(u,profile){u=Math.min(1,Math.max(0,u));if(profile===0)return u;if(profile===1)return u*u*(3-2*u);return u<.25?-.18*u/.25:-.18+1.18*(u-.25)/.75;}
function trial(arm,mj,c,s){
  arm.reset();arm.data.qpos.set(c.q);mj.mj_forward(arm.model,arm.data);arm.refresh();
  const origin=c.start.position,d=c.end.position.clone().sub(origin),len=d.length();
  const rot=rotationError(c.end.orientation,c.start.orientation),angle=rot.length(),axis=rot.clone().normalize();
  const T=c.speed==='step'?0:1000*(c.kind==='turn'?angle*0.1/(Math.PI/6):len)*[1,1.5,1.18/.75][c.profile]/c.speed;
  const dt=1000/s.rate,goal=arm.pose(),v={linear:new Vector3(),angular:new Vector3()},rotBase=c.start.orientation.clone(),base=origin.clone(),scratch=new Vector3();
  const at=t=>T?fraction(t/T,c.profile):1, gain=s.workspaceGain/defaults.workspaceGain;
  const angularScale=.1/(Math.PI/6), desiredRotation=new Quaternion();
  const positionBand=len>1e-8?.05*len:.002;
  const angularBand=angle>1e-8?.05*angle:Math.PI/180;
  let last=0,lastFrame=0,anchor=0,expiry=-1;
  let prevPos=T?0:len*len,prevRot=T?0:angle*angle,posISE=0,rotISE=0;
  let entered=-1,entryPos=0,entryRot=0,peak=0,peakRot=0;
  function result(settled){
    const p=settled?entryPos:posISE,r=settled?entryRot:rotISE;
    return {ise:(p+angularScale**2*r)*1e6,positionISE:p*1e6,rotationISE:r*(180/Math.PI)**2,
      settle:settled?entered-T:null,peak:peak*1000,peakRot:peakRot*180/Math.PI};
  }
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
    desiredRotation.setFromAxisAngle(axis,angle*at(t+dt)).multiply(c.start.orientation);
    const angularError=pose.orientation.angleTo(desiredRotation);
    if(!Number.isFinite(e+angularError))throw Error('Nonfinite pose error');
    posISE+=(prevPos+e)*dt/2000;
    rotISE+=(prevRot+angularError**2)*dt/2000;
    prevPos=e;prevRot=angularError**2;
    peak=Math.max(peak,Math.sqrt(e));peakRot=Math.max(peakRot,angularError);
    if(t+dt>=T&&e<=positionBand**2&&angularError<=angularBand){
      if(entered<0){entered=t+dt;entryPos=posISE;entryRot=rotISE;}
      if(t+dt-entered>=200)return result(true);
    }else entered=-1;
  }
  return result(false);
}
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const refine=process.argv.includes("--refine");
const pooled=process.argv.includes("--pooled");
if(!isMainThread){
  const mj=await load(),arm=new ArmIK(mj,loadPandaModel(mj,gunzipSync(readFileSync(new URL('./panda/panda.mjb.gz',import.meta.url)))));
  // Cycle the speed assignment independently of motion kind across distinct pose pairs.
  const stratified=(seed,count)=>buildCases(arm,mj,seed,count,true).filter((c,index)=>index%7===c.id%7);
  const sets=pooled?{search:stratified(314109,126),audit:buildCases(arm,mj,80221,72,true)}:refine?{search:buildCases(arm,mj,41791,12),validation:buildCases(arm,mj,18257,30),audit:buildCases(arm,mj,65749,48)}:{train:buildCases(arm,mj,79193,12),test:buildCases(arm,mj,19567,24)};
  parentPort.on('message',({id,set,s})=>{
    const rows=sets[set].map(c=>({...trial(arm,mj,c,s),kind:c.kind,speed:c.speed,id:c.id,turnDegrees:c.start.orientation.angleTo(c.end.orientation)*180/Math.PI,length:c.start.position.distanceTo(c.end.position)}));
    parentPort.postMessage({id,s,rows,fail:rows.filter(r=>r.settle===null).length,mean:avg(rows.map(r=>r.ise))});
  });
}else{
  const workers=Array.from({length:8},()=>new Worker(new URL(import.meta.url),{argv:process.argv.slice(2)}));
  async function batch(settings,set){
    const results=[];let next=0;
    await Promise.all(workers.map(async w=>{while(next<settings.length){const id=next++;const result=await new Promise((resolve,reject)=>{w.once('message',resolve);w.once('error',reject);w.postMessage({id,s:settings[id],set});});w.removeAllListeners('error');results[id]=result;}}));
    return results;
  }
  if(pooled){
    const prior=JSON.parse(readFileSync(new URL('./pose-refinement-results.json',import.meta.url)));
    const initial=[baseline,prior.selected,prior.audit[1].s];
    const rank=(a,b)=>a.fail-b.fail||a.mean-b.mean;
    const evaluated=new Map();
    const compact=({s,fail,mean})=>({s,fail,mean});
    async function assess(items){
      const choices=new Map(items.map(s=>[JSON.stringify(s),s]));
      const fresh=[...choices].filter(([key])=>!evaluated.has(key)).map(([,s])=>s);
      for(const r of await batch(fresh,'search'))evaluated.set(JSON.stringify(r.s),compact(r));
      return [...evaluated.values()].sort(rank)[0];
    }
    let best=await assess(initial);
    const offsets={positionGain:5,rotationGain:5,rotationScale:.12,damping:.04,posture:.012,speed:.35,acceleration:.12,workspaceGain:.035,feedforward:.22,rate:35,timeout:150};
    for(const scale of [1,1,.5,.25,.125]){
      const items=[{...best.s,strict:!best.s.strict}];
      for(const [key,delta] of Object.entries(offsets)){
        const [, ,min,max,step]=parameters[key];
        for(const sign of [-1,1]){
          const index=Math.round((best.s[key]+sign*delta*scale-min)/step);
          items.push({...best.s,[key]:Number(Math.max(min,Math.min(max,min+index*step)).toFixed(6))});
        }
      }
      best=await assess(items);
      console.log('Pooled search',evaluated.size,best.fail,best.mean);
    }
    const audit=await batch([baseline,prior.selected,prior.audit[1].s,best.s],'audit');
    writeFileSync(new URL('./pose-pooled-results.json',import.meta.url),JSON.stringify({history:[...evaluated.values()].sort(rank),selected:best.s,audit}));
    console.log('Pooled winner',best.s,'fresh audit',audit.map(r=>[r.fail,r.mean]));
    await Promise.all(workers.map(w=>w.terminate()));
  }else   if(refine){
    const old=JSON.parse(readFileSync(new URL('./pose-sweep-results.json',import.meta.url))).winner;
    const random=rng(93017);
    const rank=(a,b)=>a.fail-b.fail || a.mean-b.mean;
    const seen=new Set(),history=[];
    function candidate(settings){
      const exact={};
      for(const [key,[, ,min,max,step]] of Object.entries(parameters)){
        const index=Math.round((settings[key]-min)/step);
        exact[key]=Number(Math.max(min,Math.min(max,min+step*index)).toFixed(6));
      }
      exact.strict=settings.strict;
      return exact;
    }
    async function evaluate(items){
      const fresh=items.map(candidate).filter(s=>{
        const key=JSON.stringify(s);
        if(seen.has(key))return false;
        seen.add(key);return true;
      });
      for(const {s,fail,mean} of await batch(fresh,'search'))history.push({s,fail,mean});
      history.sort(rank);
      console.log('Search evaluations',history.length,'best',history[0].fail,history[0].mean);
    }
    const span={positionGain:10,rotationGain:10,rotationScale:.22,damping:.1,posture:.02,speed:.5,acceleration:.15,workspaceGain:.08,feedforward:.36,rate:48,timeout:160};
    await evaluate([baseline,old,{...baseline,posture:0,positionGain:24,rotationGain:24},{...baseline,feedforward:1,positionGain:23}]);
    for(const scale of [1,.7,.4,.18,.08]){
      const pool=history.slice(0,4),items=[];
      for(let i=0;i<36;i++){
        const parent=pool[i%pool.length].s,child={...parent};
        for(const key of Object.keys(span)){
          if(random()<.58)child[key]+=scale*span[key]*(2*random()-1);
        }
        if(random()<.15)child.strict=!child.strict;
        items.push(child);
      }
      await evaluate(items);
    }
    const finalists=[candidate(baseline),candidate(old),...history.slice(0,10).map(r=>r.s)];
    const validation=(await batch([...new Map(finalists.map(s=>[JSON.stringify(s),s])).values()],'validation')).sort(rank);
    const selected=validation[0].s;
    const audit=await batch([baseline,old,selected],'audit');
    writeFileSync(new URL('./pose-refinement-results.json',import.meta.url),JSON.stringify({history,validation,selected,audit}));
    console.log('Selected',selected,'audit',audit.map(r=>[r.fail,r.mean]));
    await Promise.all(workers.map(w=>w.terminate()));
  }else{
  const random=rng(1691),choices={positionGain:[8,16,22,27,30],rotationGain:[0,8,15,22,30],rotationScale:[.01,.08,.2,.35,.6,1],damping:[.001,.015,.035,.08,.16,.3],posture:[0,.015,.08,.2],speed:[1.3,1.9,2.3,2.6],acceleration:[.5,.75,1],workspaceGain:[1.85,1.9,defaults.workspaceGain,1.96,2],feedforward:[0,.35,.6,1,1.25,1.5],rate:[50,100,200],timeout:[50,100,250,500,1000],strict:[true,false]};
  const candidates=[baseline,previous,{...baseline,positionGain:25,rotationGain:25,feedforward:1}];
  for(let i=0;i<120;i++){const s={...baseline};for(const [k,values] of Object.entries(choices))s[k]=values[Math.floor(random()*values.length)];candidates.push(s);}
  const rank=(a,b)=>a.fail-b.fail||a.mean-b.mean;
  let results=await batch(candidates,'train'),best=[...results].sort(rank)[0];
  const seen=new Set(results.map(r=>JSON.stringify(r.s)));
  for(let pass=0;pass<3;pass++){
    const neighbors=[];
    for(const [key,values] of Object.entries(choices))for(const value of values){
      const candidate={...best.s,[key]:value},hash=JSON.stringify(candidate);
      if(!seen.has(hash)){seen.add(hash);neighbors.push(candidate);}
    }
    const old=best;results.push(...await batch(neighbors,'train'));best=[...results].sort(rank)[0];
    console.log('Refinement',pass+1,results.length,best.fail,best.mean);
    if(best===old)break;
  }
  const test=await batch([baseline,previous,best.s],'test');
  writeFileSync(new URL('./pose-sweep-results.json',import.meta.url),JSON.stringify({training:results.map(({s,fail,mean})=>({s,fail,mean})),winner:best.s,test}));
  console.log('winner',best.s,'training',best.fail,best.mean,'candidates',results.length);
  for(const r of test){console.log('overall',r.fail,r.mean);for(const speed of speeds){const xs=r.rows.filter(x=>x.speed===speed);console.log(speed,avg(xs.map(x=>x.ise)),xs.filter(x=>x.settle===null).length,Math.max(...xs.map(x=>x.peak)));}}
  await Promise.all(workers.map(w=>w.terminate()));
}
}

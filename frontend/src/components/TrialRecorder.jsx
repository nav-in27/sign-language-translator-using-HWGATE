import React, {useEffect, useRef, useState} from "react";
import {strToU8, zipSync} from "fflate";

const conditions={
  lighting:["Daylight","Indoor","Dim","Backlit"],
  background:["Plain","Cluttered","Outdoor"],
  speed:["Natural","Slow","Fast"],
  camera_angle:["Front","Side","Above","Below"],
  hands:["Both","Left","Right","Neither"],
  expression:["Neutral","Expressive","Occluded"],
  activity:["Signing","Resting","Walking","Reaching","Talking","Other"]
};

export default function TrialRecorder({catalog,profiles,cameraOn}) {
  const [profile,setProfile]=useState("default");
  const items=catalog[profile] || [];
  const recorder=useRef(null);
  const clips=useRef([]);
  const session=useRef(null);
  const [total,setTotal]=useState(0);
  const [busy,setBusy]=useState(false);
  const [consent,setConsent]=useState(false);
  const [status,setStatus]=useState("");
  const [signer,setSigner]=useState("");
  useEffect(()=>()=>{recorder.current?.discard();},[]);
  useEffect(()=>{if (!cameraOn) recorder.current?.discard();},[cameraOn]);

  const record=e=>{
    e.preventDefault();
    if (!consent || busy || recorder.current) return;
    const track=document.querySelector(".camera-container video")?.srcObject?.getVideoTracks()[0];
    if (!track || track.readyState!=="live") return setStatus("Start the camera and wait for a live image.");
    if (!window.MediaRecorder || !MediaRecorder.isTypeSupported("video/webm")) return setStatus("Use Chrome with WebM recording support.");
    session.current ||= crypto.randomUUID();
    const id=crypto.randomUUID();
    const row={...Object.fromEntries(new FormData(e.currentTarget)),recording:id,
      signer:signer.trim(),session:session.current,consent:true,file:id+".webm"};
    const chunks=[];
    let discarded=false;
    const media=new MediaRecorder(new MediaStream([track]),{mimeType:"video/webm",videoBitsPerSecond:2000000});
    const finish=()=>{if(media.state==="recording")media.stop();};
    const timer=setTimeout(finish,12000);
    const discard=()=>{discarded=true;finish();};
    recorder.current={finish,discard};
    media.ondataavailable=event=>{if(event.data.size)chunks.push(event.data);};
    media.onerror=discard;
    media.onstop=async()=>{
      clearTimeout(timer);
      const data=await new Blob(chunks).arrayBuffer();
      if(!discarded && data.byteLength>1000 && performance.now()-begin>=1000){
        row.duration_s=(performance.now()-begin)/1000;
        clips.current.push({row,data:new Uint8Array(data)});
        setTotal(clips.current.length);
        setStatus("Stored in this tab. Record another trial or download.");
      }else setStatus("Discarded. Record at least one second.");
      recorder.current=null;
      setBusy(false);
    };
    const begin=performance.now();
    try{media.start();setBusy(true);setStatus("Recording · finish after one complete action. Maximum 12 seconds.");}
    catch{clearTimeout(timer);recorder.current=null;setStatus("Unable to record in this browser.");}
  };
  const reset=()=>{
    recorder.current?.discard();clips.current=[];session.current=null;
    setTotal(0);setConsent(false);setSigner("");setStatus("Session cleared.");
  };
  const download=()=>{
    const files={"manifest.json":strToU8(JSON.stringify(clips.current.map(c=>c.row),null,2))};
    clips.current.forEach(c=>{files[c.row.file]=c.data;});
    const url=URL.createObjectURL(new Blob([zipSync(files,{level:0})],{type:"application/zip"}));
    const link=document.createElement("a");
    link.href=url;link.download="isl-trials-"+session.current+".zip";link.click();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  };
  return <details className="trial-panel">
    <summary>Independent webcam trials · {total} saved in this tab</summary>
    <p>Offline evaluation checks both streaming and whole-sign recognition. Pick the expected action before recording. Record once per trial. Video stays in memory until you download or clear it. Leaving this page discards it.</p>
    <form onSubmit={record}>
      <fieldset disabled={busy}>
        <label>Signer code<input required pattern="[A-Za-z0-9_-]{2,32}" value={signer} readOnly={total>0}
          placeholder="e.g. P01" onChange={e=>setSigner(e.target.value)}/></label>
        <label>Evaluation model<select name="profile" value={profile} onChange={e=>setProfile(e.target.value)}>
          {Object.entries(profiles).map(([key,v])=><option key={key} value={key}>
            {key==="default"?"Base":key==="extended"?"INCLUDE lab":"Hands lab"} ({v.count})
          </option>)}
        </select></label>
        <label>Expected action<select key={profile} required name="expected" defaultValue="">
          <option value="">Choose a label</option><option value="idle">Idle</option>
          <option value="unknown">Other movement</option>
          {items.map(x=><option key={x.index} value={x.gloss}>{x.gloss}</option>)}
        </select></label>
        {Object.entries(conditions).map(([k,values])=><label key={k}>{k.replace("_"," ")}
          <select name={k} required defaultValue=""><option value="">Select</option>
            {values.map(v=><option key={v}>{v}</option>)}</select></label>)}
      </fieldset>
      <label><input type="checkbox" checked={consent} onChange={e=>{
        setConsent(e.target.checked); if(!e.target.checked) recorder.current?.discard();
      }}/> Everyone visible agrees to local video recording and evaluation. No audio.</label>
      <div className="trial-actions">
        {!busy && <button key="record" type="submit" disabled={!consent||!cameraOn||total>=30}>Record trial</button>}
        {busy && <button key="finish" type="button" onClick={()=>recorder.current?.finish()}>Finish trial</button>}
        <button type="button" disabled={busy||!total||!consent} onClick={download}>Download ZIP</button>
        <button type="button" onClick={reset}>Clear trials</button>
      </div>
      <output>{status}</output>
    </form>
  </details>;
}

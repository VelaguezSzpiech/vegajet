import {writeFileSync} from "node:fs";
export default function(pi) {
  pi.on("session_start",(_event,ctx)=>{
    const active=pi.getActiveTools().includes("nano_swarm")
    const known=pi.getAllTools().some(t=>t.name==="nano_swarm");
    writeFileSync("pi-loader.json",JSON.stringify({active,known}));
    ctx.shutdown()
  })
}

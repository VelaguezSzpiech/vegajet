// Test only. Pi sends the real prompt through the installed budget and provider hooks.
import {writeFile,readFile,readdir} from "node:fs/promises";
function stopCheck(msg) { process.stderr.write(msg+"\n"); process.exit(65); }
export default function sync(pi) {
  pi.on("before_provider_request",async ({payload:p})=>{
    if(p?.model!=="mistral-5-nano" || p.nano_profile!==process.env.EXPECT_PROFILE ||
       p.nano_weights!=="original" || p.reasoning_effort!=="low" || p.max_completion_tokens!==16384) stopCheck("wrong Nano model or budget");
    // Pi puts the local profile's display name into the system prompt.
    // The test checkpoint predates those variants and binds every prefix ID.
    // Pin exactly that title while checking the actual provider, model, route,
    // message roles, work directory and effort. Never replace a user message.
    const expected=JSON.parse(await readFile("/srv/dev-bulk/builds/m5n/fast/pi-capture/prompt.json","utf8")).messages[0];
    const system=p.messages[0];
    const title="Nano "+p.nano_profile;
    if(system?.role!=="system" || system.content!==expected.content.replace("Nano fast (id:",title+" (id:")) stopCheck("unrecognized system prompt; declining cold read");
    system.content=expected.content;
    const dir=process.env.START_GATE;
    delete p.max_tokens;
    p.max_completion_tokens=256;
    const cohort=Number(process.env.NANO_WORKERS);
    const meta={sourceTitle:title,fixtureTitle:"Nano fast",profile:p.nano_profile,effort:p.reasoning_effort,roles:p.messages.map(m=>m.role),tokens:p.max_completion_tokens};
    await writeFile(dir+"/"+process.pid,JSON.stringify(meta));
    if(process.env.NANO_PREFLIGHT_ONLY==="1") stopCheck("preflight verified before HTTP");
    const start=Date.now();
    while((await readdir(dir)).length<cohort){
      if(Date.now()-start>60000)stopCheck("incomplete Pi cohort");
      await new Promise(resolve=>setTimeout(resolve,10));
    }
    return p;
  });
}

// Test only. Pi sends the real prompt through the installed budget and provider hooks.
import {writeFile,readdir} from "node:fs/promises";
export default function sync(pi) {
  pi.on("before_provider_request",async ({payload:p})=>{
    if(p?.model!=="mistral-5-nano" || p.nano_profile!==process.env.EXPECT_PROFILE ||
       p.nano_weights!=="original" || p.reasoning_effort!=="low" || p.max_completion_tokens!==16384) throw Error("wrong Nano model or budget");
    const dir=process.env.START_GATE;
    delete p.max_tokens;
    p.max_completion_tokens=256;
    const cohort=Number(process.env.NANO_WORKERS);
    const meta={profile:p.nano_profile,effort:p.reasoning_effort,roles:p.messages.map(m=>m.role),tokens:p.max_completion_tokens};
    await writeFile(dir+"/"+process.pid,JSON.stringify(meta));
    const start=Date.now();
    while((await readdir(dir)).length<cohort){
      if(Date.now()-start>60000)throw Error("incomplete Pi cohort");
      await new Promise(resolve=>setTimeout(resolve,10));
    }
    return p;
  });
}

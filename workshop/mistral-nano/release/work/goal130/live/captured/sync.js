import {writeFile,readdir} from 'node:fs/promises';
export default function(pi) {
  pi.on("before_provider_request",async event => {
    const p=event.payload;
    if(p?.model !== "mistral-5-nano")throw Error("wrong test model");
    delete p.max_tokens;
    p.max_completion_tokens=Number(process.env.NANO_OUT);
    p.reasoning_effort="low";
    const dir=process.env.NANO_START_DIR;
    if(dir){
      await writeFile(dir+"/"+process.pid,"");
      const start=Date.now();
      while ((await readdir(dir)).length<Number(process.env.NANO_START_COUNT)){
        if(Date.now()-start>45000)throw Error("incomplete Pi cohort");
        await new Promise(resolve=>setTimeout(resolve,10));
      }
      if(process.env.NANO_DELAY_READ==="1")await new Promise(resolve=>setTimeout(resolve,800));
    }
    return p;
  });
}

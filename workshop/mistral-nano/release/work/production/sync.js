import {writeFile,readdir} from 'node:fs/promises';
// Align only the launch time of the real Pi requests for a concurrency test.
export default function(pi) {
  pi.on("before_provider_request",async () => {
    const dir=process.env.NANO_START_DIR;
    if(!dir)return;
    await writeFile(dir+"/"+process.pid,"");
    const start=Date.now();
    while((await readdir(dir)).length < Number(process.env.NANO_START_COUNT)){
      if(Date.now()-start>20000)throw Error("incomplete Pi cohort");
      await new Promise(resolve=>setTimeout(resolve,10));
    }
  });
}

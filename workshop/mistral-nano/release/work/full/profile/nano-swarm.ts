import { Type } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdir } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

const run = promisify(execFile);
export default function(pi: ExtensionAPI) {
  pi.registerTool({
    name: "nano_swarm",
    label: "Local Nano swarm",
    description: "Run up to ten local prose assistants (eight active, two queued) in parallel. Reuse a lane number for a follow-up in this Pi session. No tools or filesystem access by the assistants.",
    parameters: Type.Object({tasks: Type.Array(Type.Object({
      lane: Type.Integer({ minimum: 1, maximum: 10 }),
      prompt: Type.String({ minLength: 1 })
    }), { minItems: 1, maxItems: 10 })}),
    executionMode: "sequential",
    async execute(_id, {tasks}, signal, _update, ctx) {
      if (new Set(tasks.map(t=>t.lane)).size !== tasks.length) throw Error("Duplicate Nano lane");
      const key = createHash("sha256").update(ctx.sessionManager.getSessionFile() ?? ctx.sessionManager.getSessionId()).digest("hex");
      const dir = join(homedir(), ".pi", "nano-long", "workers", key);
      await mkdir(dir, {recursive:true, mode:0o700});
      const replies = await Promise.all(tasks.map(async ({lane,prompt}) => {
        try {
          const job = run("/srv/dev-bulk/builds/m5n/pi-nano",
            ["--long", "--session", join(dir, lane+".jsonl")],
            {cwd:ctx.cwd,signal,maxBuffer:4<<20});
          // A full context is larger than Linux's argument limit.
          job.child.stdin?.on("error", () => {});
          job.child.stdin?.end(prompt);
          const {stdout} = await job;
          return {lane,text:stdout.trim()};
        } catch(e:any) {
          if(signal?.aborted) throw e;
          return {lane,error:String(e.stderr || e.code || "Nano failed").slice(-500)};
        }
      }));
      return {content:replies.map(r=>({type:"text" as const,text:"Lane "+r.lane+"\n"+(r.text || r.error || "Empty response")})),details:{replies}};
    }
  });
}

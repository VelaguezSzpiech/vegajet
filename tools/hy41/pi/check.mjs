// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. All endpoint responses here are fixtures.
import assert from "node:assert/strict";
import install, { checkBackend, localProfile, requireProfile } from "./hy41.mjs";
const profile = localProfile();
const ts = Number(process.hrtime.bigint());
const row = { id: profile.id, context_length: 1048576, max_model_len: 1048576 };
const models = { data: [row] };
const good = { model: row.id, context: 1048576, status: "ok", weights: "stock",
  active_slots: 1, parked_slots: 0, temperature: [48, 65, 110, 0, ts] };
checkBackend(good, models, ts + 750000000);
let rejected = 0;
const reject = f => { assert.throws(f); rejected++; };
for (const [k,v] of Object.entries({ provider:"wrong", id:"wrong", baseUrl:"https://example.invalid",
  api:"other", contextWindow:262144, maxTokens:8192 })) reject(() => requireProfile({...profile,[k]:v}));
for (const [key,val] of Object.entries({ status:"loading", weights:"uncensored", active_slots:4,
  parked_slots:1, model:"wrong", context:262144, temperature:null }))
  reject(() => checkBackend({ ...good, [key]:val },models,ts));
for (const [i,val] of [[0,75],[1,95],[2,133],[3,1],[4,ts+1],[4,ts-750000001],[2,0],[0,false]])
  reject(() => checkBackend({...good,temperature:good.temperature.with(i,val)},models,ts));
for (const other of [[],[row,row],[{...row,context_length:262144}],[{...row,id:"wrong"}]])
  reject(() => checkBackend(good,{data:other},ts));
let handle, prepare, calls = [], selected = 0;
const pi = {
  registerCommand: (key,cmd) => { assert.equal(key,"hy41"); handle=cmd.handler; },
  on: (key,cb) => { assert.equal(key,"before_provider_request"); prepare=cb; },
  setModel: async m => { assert.equal(m,profile); selected++; return true; }
};
install(pi);
const ctx={isIdle:()=>true, model:profile, modelRegistry:{find:()=>profile},ui:{notify:()=>{}}};
let health=good;
globalThis.fetch=async (url,options)=>{
  assert.equal(options.redirect,"error");
  assert.equal(options.method,undefined);
  assert(["http://127.0.0.1:8100/v1/models","http://127.0.0.1:8100/health"].includes(url));
  calls.push(url);
  return new Response(JSON.stringify(url.endsWith("/health")?health:models));
};
await handle("",ctx);
assert.equal(selected,1);
health={...good,weights:"uncensored"};
await handle("",ctx);
await handle("",{...ctx,isIdle:()=>false});
assert.equal(selected,1);
assert.equal(calls.length,4);
const payload={model:row.id,service_tier:"priority",tools:[{type:"function"}]};
assert.deepEqual(prepare({payload},ctx),{model:row.id,temperature:0,tools:payload.tools});
assert.equal(prepare({payload:{...payload,temperature:0.3}},ctx).temperature,0.3);
assert.equal(prepare({payload},{model:{provider:"other"}}),undefined);
console.log("PASS",rejected,"profile, identity, context and thermal refusals, local selection, provider isolation. No hardware.");

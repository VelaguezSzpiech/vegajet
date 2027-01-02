import { strict as assert } from "node:assert";
import type { ExtensionAPI, ExtensionContext, ProviderConfig } from "$HOME/.bun/install/global/node_modules/@oh-my-pi/pi-coding-agent/dist/types/extensibility/extensions/types.d.ts";
import localSwitch from "$HOME/.omp/agent/extensions/local-switch.ts";

const events = new Map<string, (event: object, ctx: ExtensionContext) => void>();
const registrations: { name: string; config: ProviderConfig }[] = [];
const requests: unknown[] = [];
let tick: () => void = () => {};
const realInterval = globalThis.setInterval;
const realClear = globalThis.clearInterval;
const realFetch = globalThis.fetch;
try {
  // Test doubles implement only the timer and extension surfaces exercised here.
  globalThis.setInterval = ((fn: () => void) => { tick = fn; return { unref() {} }; }) as unknown as typeof setInterval;
  globalThis.clearInterval = (() => {}) as typeof clearInterval;
  globalThis.fetch = (async (_url: string | URL | Request, init?: RequestInit) => {
    requests.push(JSON.parse(String(init?.body)));
    return new Response('{}', { status: 200 });
  }) as typeof fetch;
  let current = { provider: 'Local', id: 'flash-next-ud-iq3xxs' };
  // Context's live model getter is the behavior under test; other SDK fields are unused.
  const ctx = {
    get model() { return current; }, ui: { setStatus() {}, notify() {} },
    modelRegistry: {
      getProviderModels() { return [{ id: 'deepseek-v4.1-flash-coder', baseUrl: 'http://127.0.0.1:8081/v1', compatConfig: { supportsStore: false } }]; },
      find() { return undefined; },
    },
  } as unknown as ExtensionContext;
  const fakeAPI = {
    registerProvider(name: string, config: ProviderConfig) { registrations.push({ name, config }); },
    registerCommand() {},
    on(name: string, handler: (event: object, context: ExtensionContext) => void) { events.set(name, handler); },
  };
  // Minimal in-process factory double: unrelated extension API methods are never called.
  localSwitch(fakeAPI as unknown as ExtensionAPI);
  const config = registrations[0].config;
  assert.equal(registrations[0].name, 'Local');
  assert.equal(config.models, undefined, 'must not replace existing Local models');
  assert.equal(config.apiKey, undefined, 'must not override stored credentials');
  assert.equal(config.baseUrl, 'http://127.0.0.1:8099/v1');
  const [ornith] = await config.fetchDynamicModels!(undefined);
  assert.equal(ornith.id, 'ornith-122b');
  assert.equal(ornith.contextWindow, 262144);
  events.get('session_start')!({}, ctx);
  const routed = registrations[1].config.models![0];
  assert.equal('baseUrl' in routed && routed.baseUrl, 'http://127.0.0.1:8099/v1');
  assert.deepEqual(routed.compat, { supportsStore: false });
  tick();
  await Bun.sleep(0);
  assert.deepEqual(requests, [{ model: 'flash-next-ud-iq3xxs' }]);
  current = { provider: 'Local', id: 'ornith-122b' };
  tick();
  await Bun.sleep(0);
  assert.deepEqual(requests.at(-1), { model: 'ornith-122b' });
  tick();
  assert.equal(requests.length, 2, 'unchanged selection must not restart engines');
  events.get('session_shutdown')!({}, ctx);
  console.log('PASS: native picker eager loading; Local metadata preserved; Ornith 262144');
} finally {
  globalThis.setInterval = realInterval;
  globalThis.clearInterval = realClear;
  globalThis.fetch = realFetch;
}

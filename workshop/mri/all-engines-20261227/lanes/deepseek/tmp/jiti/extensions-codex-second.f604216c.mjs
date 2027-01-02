"use strict";Object.defineProperty(exports, "__esModule", { value: true });exports.default = _default;var _piAi = await jitiImport("@earendil-works/pi-ai");
var _openaiCodex = await jitiImport("$HOME/.local/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/providers/openai-codex.js");
var _openaiCodexResponsesLazy = await jitiImport("$HOME/.local/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/api/openai-codex-responses.lazy.js");

function _default(pi) {
  const codex = (0, _openaiCodex.openaiCodexProvider)();
  const id = "openai-codex-2";
  const name = "OpenAI Codex (Account 2)";
  pi.registerProvider((0, _piAi.createProvider)({
    id, name,
    baseUrl: codex.baseUrl,
    auth: { oauth: { ...codex.auth.oauth, name } },
    models: codex.getModels().map((model) => ({
      ...model, provider: id, label: "Account 2", rank: (model.rank ?? 0) + 1
    })),
    api: (0, _openaiCodexResponsesLazy.openAICodexResponsesApi)()
  }));
} /* v9-8556fb54d2159753 */

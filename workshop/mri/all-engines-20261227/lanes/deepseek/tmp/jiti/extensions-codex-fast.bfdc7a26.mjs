"use strict";Object.defineProperty(exports, "__esModule", { value: true });exports.default = _default; // Enable OpenAI Codex fast/priority service tier for gpt-* / openai-codex models (or when PI_CODEX_FAST=1)
function _default(pi) {
  pi.on("before_provider_request", (event) => {
    if (event.payload && typeof event.payload === "object") {
      const m = String(event.payload.model || "");
      if (process.env.PI_CODEX_FAST === "1" || m.startsWith("gpt-")) {
        event.payload.service_tier = "priority";
        return event.payload;
      }
    }
  });
} /* v9-cbf0c0450ea9f12b */

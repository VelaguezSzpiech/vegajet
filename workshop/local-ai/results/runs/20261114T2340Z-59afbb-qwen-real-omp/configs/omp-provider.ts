export default function (pi) {
  pi.registerProvider("qwen-local-59afbb", {
    baseUrl: "http://127.0.0.1:8092/v1",
    apiKey: "local-no-auth", // Nonsecret placeholder; this loopback server requires no authentication.
    auth: "none",
    api: "openai-completions",
    models: [{
      id: "castagna-qwen38-27b",
      name: "Castagna Qwen3.8 27B local repair validation",
      reasoning: false,
      input: ["text"],
      contextWindow: 65536,
      maxTokens: 4096,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      compat: {
        supportsStore: false,
        supportsDeveloperRole: false,
        maxTokensField: "max_tokens",
        extraBody: { chat_template_kwargs: { enable_thinking: false } },
      },
    }],
  });
}

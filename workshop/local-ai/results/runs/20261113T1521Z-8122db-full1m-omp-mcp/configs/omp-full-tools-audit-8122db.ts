import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  pi.on("before_provider_request", (event) => {
    const payload = event.payload as Record<string, unknown>;
    if (Array.isArray(payload.tools)) {
      process.stderr.write(`OMP_FULL_TOOL_SCHEMA_COUNT=${payload.tools.length}\n`);
    }
    // Observation only: return no replacement payload.
  });
  pi.on("tool_result", (event) => {
    if (event.toolName !== "read" || event.input.path !== "xd://" || event.isError) return;
    const text = event.content.filter(c => c.type === "text").map(c => c.text).join("\n");
    const routes = new Set(text.match(/xd:\/\/mcp__[A-Za-z0-9_]+/g) ?? []);
    if (routes.size) process.stderr.write(`OMP_MOUNTED_MCP_DISCOVERY_PASS count=${routes.size}\n`);
  });
}

/**
 * dsh-plugin-lares — skeleton bridge.
 *
 * This package is intentionally not wired yet. It marks the seam where Lares
 * companion semantics attach to DeepSeek Harness:
 *
 *   ctx.llm            model adapter + routing policy
 *   ctx.systemPrompt   PersonaSpec sections
 *   ctx.tools          relic_search / relic_write / canon_check / hearth_schedule
 *   agent/inject()     retrieved relics
 *   agent/pre-step     safety policy
 *   ctx.jobs           proactive scheduling + memory consolidation
 *
 * See README.md for the contract and the reference implementation in ../../lares.
 */

export const name = "dsh-plugin-lares";

export const inject = ["llm", "systemPrompt", "tools", "sessions"];

export function apply(ctx: any): void {
  ctx?.logger?.info?.(
    "[lares] bridge skeleton loaded; tools and adapters are not registered yet",
  );
}

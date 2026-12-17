# ADR 0015 — no runtime third-party translation in the console or docs

- Status: accepted · 2026-12-10
- Deciders: Lares Lead, security and compliance review
- Related: #66 (reference web app), #70 (documentation site)

## Context

We received an inbound request to embed `translate.js` (`xnx3/translate`, MIT,
~3.1k stars) so the console and documentation could switch languages with a
two-line script. The project is real and active, and its default integration is
simple:

```html
<script src="https://res.zvo.cn/translate/translate.js"></script>
<script>
translate.service.use('client.edge');
translate.listener.start();
translate.execute();
</script>
```

That path loads executable JavaScript from a third-party CDN and rewrites the
DOM after scanning it; the translated text comes back from a remote translation
service. A self-hosted API and a build-time mode exist, but they are not the
default and add their own operator surface.

The console is deliberately a plain static client (#66): no Node or build step,
no external requests, no token in HTML or URLs, and `/v1/*` is bearer-protected.
It also carries age-gate, AI-disclosure, crisis-resource, and invitation copy
(“请家灵入住” / “Invite a Lar”) that is reviewed word by word. The documentation
site (#70) is static and versioned.

## Decision

We will not add a runtime third-party translation script to the console or the
documentation site.

1. **No remote script, no runtime DOM rewriting.** The console keeps its
   hand-authored, locale-aligned dictionary. Copy is reviewed with the code, and
   the product name and invitation voice stay fixed.
2. **No page text leaves the browser through an undeclared service.** The
   console can render user-authored turns, memory text, age state, and crisis
   content. Sending any of that to a translation backend is a new processing
   purpose with no DSAR story, no tenant/region control, and no place in the
   evidence pack.
3. **Safety and legal copy is never machine-translated at runtime.** Crisis
   resources, emergency numbers, age thresholds, consent, and AI disclosure are
   policy artifacts. A translation that changes a digit or a qualifier is a
   safety defect, not a localization bug.
4. **The static-client contract is a security boundary, not a preference.**
   A remote script is a supply-chain dependency with no SRI or version pin in
   the default snippet; it also needs a CSP exception that weakens the console.
5. **Client-side translation is not multilingual SEO.** Crawlers keep seeing the
   original HTML, so nothing is indexed per locale. Localized, crawlable pages
   require per-locale static output and `hreflang`, which is a build concern.

## What this does not reject

- **Build-time translation.** Generating per-locale static pages from the
  English source, with human review and `hreflang`, is compatible with #70 and
  is the preferred path if we add more languages.
- **A self-hosted, pinned, no-external-request translator** used by an offline
  build job, never in the browser and never on safety/legal copy. It would need
  a security review and a stable artifact, not a CDN URL.
- **A star or a thank-you note.** The project is legitimate OSS; declining the
  integration is not a judgement on its quality.

## Consequences

- The console stays offline-capable and CSP-tight, and the existing copy tests
  keep their meaning.
- Adding a language remains a deliberate content change (dictionary, dates,
  voice), not an automatic scan.
- We forgo the “instant 100+ languages” demo. If a deployment genuinely needs a
  long-tail language, it uses build-time output with a human reviewer, and the
  safety package ships the reviewed copy.
- The default snippet in the inbound email must not be pasted into a production
  page, including through DevTools for a quick demo.

## Revisit triggers

Reopen this decision only if all of the following hold:

1. a build-time or self-hosted mode produces static, crawlable pages without a
   browser-side third-party request;
2. the artifact is version-pinned and reviewable, with a security contact;
3. safety, age, consent, and disclosure copy stays hand-reviewed;
4. the change can be expressed as a docs/console i18n pipeline under #66/#70,
   not as a runtime patch.

## Rollback

This ADR changes no code or data; reverting it is a new ADR. Any future
integration must supersede this record rather than silently adding a script to
the static shell.

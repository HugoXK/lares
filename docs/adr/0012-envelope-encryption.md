# ADR 0012: envelope encryption, a cipher port, and local key custody

Status: accepted for the seam, local custody, and the AES-256-GCM adapter
(P46b-1); proposed for the at-rest wiring, rotation, and residency slices

## Context

`#49` (P46) needs encrypted tenant data, per-tenant keys, crypto-shredding, and
residency enforcement. Today no `lares/` module encrypts anything and
`pyproject.toml` keeps `dependencies = []`; a PR cannot add a cipher to the
runtime by assumption.

The expensive mistakes are not the AEAD call. They are:

- letting plaintext-shaped call sites spread before a `Cipher` port exists;
- making key custody an implicit file permission rather than a checked one;
- shipping a dev adapter that looks like encryption and is enabled by default;
- binding ciphertext to a tenant only in application code, so a copied row
  opens under the wrong tenant.

## Decision

1. **One port, two methods.** `lares/crypto.py` defines
   `Cipher.seal(tenant_id, plaintext) -> bytes` and
   `Cipher.open(tenant_id, blob) -> bytes`. Callers never see a key, a nonce,
   or a key id. The adapter owns the envelope.

2. **The production adapter uses AES-256-GCM from an optional extra.**
   The recommended dependency is `cryptography` (a `crypto` extra:
   `lares[crypto]`), not an OS keyring. A keyring protects a key at rest but
   still returns it to the process; the AEAD is the missing primitive. The base
   install stays dependency-free, and a deployment that wants encryption
   installs the extra. The extra is selected by configuration, never by
   `import` fallback: an unavailable extra is a startup error, not a silent
   downgrade.

3. **One data key per tenant, stored as a checked file.** A key file is
   `<tenant>.key` under `LARES_KEY_DIR`, mode `0600`, owned by the process,
   regular (no symlink), containing
   `{"key_id": "...", "key": "<base64 32 bytes>", "created_at": <float>}`.
   `Keyring.load` refuses anything else instead of repairing it. The key id is
   part of the file because a later rotation must decrypt with the id recorded
   on the row, not with whichever key is current.

4. **The blob is self-describing and tenant-bound.** The AEAD format is
   `magic || version || key_id_len || key_id || nonce || ciphertext || tag`,
   and the AAD is `tenant_id \x00 key_id`. A blob moved to another tenant fails
   authentication even when both tenants hold the same key bytes under the same
   key id; the tenant check is cryptographic, not a later comparison. Row-level
   binding (`table`, `row_id`) is **not** implemented: the port is
   `seal(tenant_id, plaintext)`, so row identity cannot reach the AAD and a
   blob sealed for one row of a tenant opens as another row of that tenant.
   Carrying row identity into the AAD belongs to the P46b-2 at-rest wiring,
   which changes the port.

5. **Rotation is new-key-first, old-key-readable.** *Proposed, not implemented
   in P46b-1.* The intent: a tenant gets a new key id, new writes seal under
   it, rows carry their key id so reads keep working, and a background re-wrap
   re-encrypts old rows in batches without falling back to plaintext. Key
   deletion is the shred. Today `AesGcmCipher.open` refuses any key id other
   than the one currently in the key file, so rotation is not old-key-readable
   yet; key history and re-wrap are P46b-3/P46b-4 slices.

6. **The dev adapter cannot be mistaken for encryption.** `DevCipher` is
   identity-plus-framing, refuses construction without
   `LARES_INSECURE_KEYS=1`, logs `security.insecure_cipher` on every `seal` and
   `open`, and increments `lares_insecure_cipher_total{operation=...}`. It is a
   test and local-run adapter; a production deployment that leaves the switch on
   is visible in logs and metrics, not merely in a docstring.

## Consequences

- Every future memory/embedding write goes through `Cipher`, so the storage
  change is a type-checked seam rather than a later audit of every call site.
- `dependencies = []` remains true for the base package; the real AEAD is an
  opt-in extra. CI runs the dev path only until the extra is installed in a
  separate job.
- Key custody is a file-permission contract today. A KMS adapter is a later
  `Keyring` implementation, not a rewrite of `Cipher`.
- Crypto-shredding is provable by key deletion, but the audit event and the
  `lares keys shred` command are a separate slice. This ADR only establishes
  that a key id is stable, recorded, and never logged with its bytes.
- Residency is not decided here. It needs a tenant region source; the current
  schema has no `tenants` table, so that slice must add one or use an explicit
  configuration map and document the choice.

## Rollback

The seam is additive: no table, column, or existing call site changes in this
slice. Reverting `lares/crypto.py` and this ADR removes the port. The real AEAD
adapter is a separate change and can be disabled by configuration without
touching stored data; once rows are encrypted, rollback requires decrypting
them first, which is why the adapter rollout is staged (new writes first,
backfill second, enforce reads last).

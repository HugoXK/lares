# CLI companion

Standard library only, no local state, and it doubles as the smoke test's driver.
```sh
python3 -m lares serve --port 8787
python3 -m examples.cli_companion.main \
    --base-url http://127.0.0.1:8787 --character lar_xxxxxxxxxxxx --stream
```
Commands: `/memory <query>`, `/branch`, `/rollback [turn]`, `/quit`.
Configuration: `LARES_BASE_URL`, `LARES_API_KEY`, `LARES_CHARACTER`.

Build the image with `docker build -f examples/cli_companion/Dockerfile -t lares-companion .`.

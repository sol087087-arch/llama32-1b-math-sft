# GitHub checklist

Before pushing:

1. Run a secret scan:

   ```powershell
   rg -n --hidden -P "sk-(?:or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|(?:ANTHROPIC|OPENROUTER)_API_KEY\s*=\s*['\"][^'\"]{12,}" .
   ```

2. Confirm generated artifacts are ignored:

   ```powershell
   git status --short --ignored
   ```

3. Do not commit:

   - `data/generated/*`
   - `data/intermediate/*`
   - `logs/*`
   - `runs/*`
   - `.env`
   - model checkpoints

4. Commit only code, docs, manifests, `.gitignore`, `.env.example`, and small config files.

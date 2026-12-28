# Apple Silicon macOS Setup Guide (`bybit-btc-unified`)

This guide reproduces the exact 24/7 Apple Silicon (`arm64`) setup used to run the **My JEPA Trader** (`bybit-btc-unified`) suite:

- **`standalone_backtester` (`:8788`)** — 5-minute multi-timeframe (`5m` / `15m` / `30m`) staged backtester (`10,000` combined L+S combos per timeframe)
- **`paper_bot` (`:8787`)** — Always-combined `LONG + SHORT`, zero-BBO paper trader
- **`live_bot` (`:8789`)** — Fail-closed Bybit v5 live runner (**disarmed dry-run by default** unless `--arm-live` is passed)
- **`portal_server` (`:8780`)** — Unified web dashboard & SSE reverse-proxy
- **`jepa-trainer`** — Apple Silicon MPS PyTorch `DeepTemporalTransformerJEPA v2` trainer (every 90 minutes, `StartInterval: 5400`)

---

## 1. Prerequisites

- **Hardware:** Apple Silicon Mac (`M1`, `M2`, `M3`, or `M4`, `uname -m` → `arm64`)
- **Homebrew:** [https://brew.sh](https://brew.sh)
- **Xcode Command Line Tools:**
  ```bash
  xcode-select --install
  ```
- **Rust & Python 3 (native arm64):**
  ```bash
  brew install rust python
  ```
  Verify native `arm64` architecture and toolchains:
  ```bash
  uname -m          # must print: arm64
  rustc --version
  cargo --version
  python3 --version
  ```

---

## 2. Clone & Build Release Binaries

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/ProperProperProper/bybit-btc-unified.git
cd bybit-btc-unified

# Build all 4 production binaries in release mode
cargo build --release \
  --bin standalone_backtester \
  --bin paper_bot \
  --bin live_bot \
  --bin portal_server
```

This emits:
- `target/release/standalone_backtester`
- `target/release/paper_bot`
- `target/release/live_bot`
- `target/release/portal_server`

---

## 3. Set Up the Native arm64 PyTorch MPS Environment

`jepa_trainer/train_neural_jepa.py` only requires **PyTorch** (all other imports are Python stdlib).

```bash
cd ~/Projects/bybit-btc-unified
python3 -m venv jepa_trainer/.venv
jepa_trainer/.venv/bin/pip install --upgrade pip
jepa_trainer/.venv/bin/pip install torch
```

Verify Apple Silicon **MPS GPU acceleration** is active:

```bash
jepa_trainer/.venv/bin/python3 -c "import torch; print('PyTorch:', torch.__version__, '| MPS available:', torch.backends.mps.is_available())"
```

Expected output: `MPS available: True`.

### Run Your First Neural JEPA Training Pass (Optional Smoke Test)

```bash
cd ~/Projects/bybit-btc-unified
jepa_trainer/.venv/bin/python3 jepa_trainer/train_neural_jepa.py
```

This fetches historical Bybit BTCUSDT bars (or reads `~/Library/Application Support/Bybit BTC Strategy Lab/bars.sqlite3`), trains `DeepTemporalTransformerJEPA v2` on MPS, calibrates the blind 30% OOS Fakeout & 2-Layer MLP Fast-Exit heads, and writes `neural_jepa_capability.json` + `neural_jepa.pt` to both `config/` and the runtime data directory.

---

## 4. Create Log & Runtime Directories

```bash
mkdir -p ~/Library/Logs/bybit-btc-unified
mkdir -p "$HOME/Library/Application Support/Bybit BTC Strategy Lab"
```

---

## 5. Install the 5 macOS LaunchAgents (24/7 Auto-Start)

The command below generates all 5 LaunchAgent `.plist` files in `~/Library/LaunchAgents/` using your current `$HOME` and repo path (`$HOME/Projects/bybit-btc-unified`), and loads them with `launchctl`:

```bash
REPO_DIR="$HOME/Projects/bybit-btc-unified"
LOG_DIR="$HOME/Library/Logs/bybit-btc-unified"
LA_DIR="$HOME/Library/LaunchAgents"
mkdir -p "$LA_DIR" "$LOG_DIR"

# 1. Backtester (:8788)
cat > "$LA_DIR/com.bybit.unified.backtester.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bybit.unified.backtester</string>
  <key>ProgramArguments</key>
  <array>
    <string>${REPO_DIR}/target/release/standalone_backtester</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/backtester.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/backtester.err.log</string>
</dict>
</plist>
EOF

# 2. Paper Bot (:8787)
cat > "$LA_DIR/com.bybit.unified.paper.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bybit.unified.paper</string>
  <key>ProgramArguments</key>
  <array>
    <string>${REPO_DIR}/target/release/paper_bot</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/paper.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/paper.err.log</string>
</dict>
</plist>
EOF

# 3. Live Bot (:8789) — starts DISARMED (dry-run) by default
cat > "$LA_DIR/com.bybit.unified.live.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bybit.unified.live</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string>
    <string>-lc</string>
    <string>exec ${REPO_DIR}/target/release/live_bot</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/live.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/live.err.log</string>
</dict>
</plist>
EOF

# 4. Unified Portal (:8780)
cat > "$LA_DIR/com.bybit.unified.portal.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bybit.unified.portal</string>
  <key>ProgramArguments</key>
  <array>
    <string>${REPO_DIR}/target/release/portal_server</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/portal.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/portal.err.log</string>
</dict>
</plist>
EOF

# 5. Neural JEPA MPS Trainer (every 90 minutes)
cat > "$LA_DIR/com.bybit.unified.jepa-trainer.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.bybit.unified.jepa-trainer</string>
  <key>ProgramArguments</key>
  <array>
    <string>${REPO_DIR}/jepa_trainer/.venv/bin/python3</string>
    <string>${REPO_DIR}/jepa_trainer/train_neural_jepa.py</string>
  </array>
  <key>WorkingDirectory</key><string>${REPO_DIR}</string>
  <key>RunAtLoad</key><false/>
  <key>StartInterval</key><integer>5400</integer>
  <key>StandardOutPath</key><string>${LOG_DIR}/jepa-trainer.out.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/jepa-trainer.err.log</string>
</dict>
</plist>
EOF

# Load all 5 LaunchAgents
for svc in backtester paper live portal jepa-trainer; do
  launchctl unload "$LA_DIR/com.bybit.unified.${svc}.plist" 2>/dev/null || true
  launchctl load -w "$LA_DIR/com.bybit.unified.${svc}.plist"
done
```

---

## 6. Verify Everything Is Running

Wait ~3 seconds after loading, then run the health checks:

```bash
curl -fsS http://127.0.0.1:8788/health       # Backtester -> {"ok":true}
curl -fsS http://127.0.0.1:8787/api/status   # Paper Bot
curl -fsS http://127.0.0.1:8789/api/status   # Live Bot (disarmed dry-run)
curl -fsS http://127.0.0.1:8780/api/health   # Aggregated Portal Health
```

Open the unified dashboard in your browser:
- **http://127.0.0.1:8780**

---

## 7. Optional: Configuring Bybit API Keys & Arming `live_bot`

`live_bot` is **fail-closed (disarmed dry-run)** by default. It will never place real orders until you explicitly configure credentials and pass `--arm-live`.

### Option A: macOS Keychain (Recommended)
`live_bot` checks macOS Keychain first (`service: "Bybit BTC Strategy Lab"`):

```bash
security add-generic-password -U -s "Bybit BTC Strategy Lab" -a "BYBIT_API_KEY" -w "<YOUR_BYBIT_API_KEY>"
security add-generic-password -U -s "Bybit BTC Strategy Lab" -a "BYBIT_API_SECRET" -w "<YOUR_BYBIT_API_SECRET>"
```

### Option B: Shell Environment Variables (`~/.zshrc`)
Because `com.bybit.unified.live.plist` launches via `/bin/zsh -lc`, it also inherits `BYBIT_API_KEY` and `BYBIT_API_SECRET` if exported in `~/.zshrc`.

### Arming Live Execution
Only after validating paper trading and running `scripts/stress_test.py`, update `com.bybit.unified.live.plist` to pass `--arm-live` (and optionally `--max-daily-loss-usd <USD>`):

```xml
<string>exec /Users/<you>/Projects/bybit-btc-unified/target/release/live_bot --arm-live</string>
```

Then reload the live agent:
```bash
launchctl unload ~/Library/LaunchAgents/com.bybit.unified.live.plist
launchctl load -w ~/Library/LaunchAgents/com.bybit.unified.live.plist
```

---

## 8. Useful Operations & Troubleshooting

- **Check running agents:**
  ```bash
  launchctl list | grep com.bybit.unified
  ```
- **Tail logs:**
  ```bash
  tail -f ~/Library/Logs/bybit-btc-unified/*.log
  ```
- **Trigger a manual Neural JEPA retrain:**
  ```bash
  launchctl start com.bybit.unified.jepa-trainer
  ```
- **Rebuild & restart after `git pull`:**
  ```bash
  cd ~/Projects/bybit-btc-unified
  cargo build --release --bin standalone_backtester --bin paper_bot --bin live_bot --bin portal_server
  for svc in backtester paper live portal; do
    launchctl unload ~/Library/LaunchAgents/com.bybit.unified.${svc}.plist
    launchctl load -w ~/Library/LaunchAgents/com.bybit.unified.${svc}.plist
  done
  ```

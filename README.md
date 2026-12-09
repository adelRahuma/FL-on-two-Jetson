# pqfl-jetson: step-by-step guide

Hybrid post-quantum (ML-KEM-512 + X25519) secure channels for Flower federated learning, with every
cost logged to CSV. Research prototype for the paper *Hybrid Post-Quantum Secure Channels for
Federated Learning at the Edge*.

Follow the parts in order. Each step says what to type and what you should see.

| Part | What you do | Where |
| --- | --- | --- |
| [1. Set up](#part-1-set-up) | Install Python packages and build liboqs | Your PC and each Jetson |
| [2. Check it works](#part-2-check-it-works) | Run the tests and a handshake probe | Same |
| [3. Run on one machine](#part-3-run-on-one-machine) | Server + two clients on one computer | Your PC or one Jetson |
| [4. Run on two Jetsons](#part-4-run-on-two-jetsons) | The real experiment set-up | Both Jetsons |
| [5. Run the paper experiments](#part-5-run-the-paper-experiments) | The experiment matrix | Both Jetsons |
| [6. Read the results](#part-6-read-the-results) | What each CSV file contains | Anywhere |
| [7. Update the code safely](#part-7-update-the-code-safely) | Replace files without losing your setup | Anywhere |
| [8. Troubleshooting](#part-8-troubleshooting) | Fixes for errors seen so far | Anywhere |
| [9. LoRa radio link](#part-9-lora-radio-link) | Arduino + Dragino shield as a USB LoRa modem; link test | PC or Jetson + 2 Arduinos |
| [10. MNIST: PC server + two Jetson clients](#part-10-mnist-pc-server--two-jetson-clients) | Supervisor's workflow: 5 rounds, GPU check, final model, inference | PC + both Jetsons |
| [11. Post-quantum handshake over LoRa](#part-11-post-quantum-handshake-over-lora) | Experiment E1: the handshake over the two LoRa modems | PC + 2 Arduinos |
| [Reference](#reference) | Modes, design, options, failure handling | — |

Commands are given for **Windows PowerShell** and for **Linux** (Jetson, Ubuntu or WSL). Use the
block for the system you are on: PowerShell uses `python` and `\`; Linux uses `python3` and `/`.

---

## Part 1: Set up

Do this once on every machine. The slowest step is building liboqs (5–15 minutes), and it only
happens the first time.

### Option A: Windows PowerShell

**Step 1. Install the tools** (once per PC)

| Tool | How | Why |
| --- | --- | --- |
| Python 3.11 or newer | python.org installer; tick "Add python.exe to PATH" | Runs the project |
| Git | git-scm.com | liboqs-python downloads the liboqs source with it |
| CMake | `winget install Kitware.CMake` | Organises the C build of liboqs |
| C++ compiler | Visual Studio Installer → Build Tools → tick **Desktop development with C++** | Compiles liboqs |

To check whether the C++ compiler is already installed:

```powershell
& "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
```

A printed path means it is installed. Nothing printed means you need to add it.

**Step 2. Close every PowerShell window and open a new one.** New programs only appear on the PATH
in new windows. Check:

```powershell
cmake --version
```

You should see `cmake version 4.x`. If not, see [cmake is not recognised](#cmake-is-not-recognised).

**Step 3. Create the virtual environment** (an isolated set of Python packages for this project)

```powershell
cd C:\Users\user\Jetson_Project\pqfl-jetson
python -m venv pqfl-venv
.\pqfl-venv\Scripts\Activate.ps1
```

Your prompt now starts with `(pqfl-venv)`. Do the `cd` and `Activate.ps1` lines every time you open
a new window. If PowerShell says scripts are disabled, see [running scripts is disabled](#running-scripts-is-disabled).

**Step 4. Install the packages**

```powershell
pip install -r requirements.txt
```

Ends with `Successfully installed ...`.

**Step 5. Build liboqs** (first time only)

```powershell
python -c "import oqs; print('ML-KEM-512' in oqs.get_enabled_kem_mechanisms())"
```

The first time, you see a countdown, a Git download, then several minutes of CMake and compiler
output. It ends with `True`. liboqs is installed in `C:\Users\user\_oqs` and reused from then on,
even if you recreate the virtual environment.

**Step 6. Turn off Flower's usage reporting** (in each new window)

```powershell
$env:FLWR_TELEMETRY_ENABLED = "0"
```

This stops Flower sending usage data over the network during your measurements.

### Option B: Linux, Jetson or WSL

**Step 1. Install the tools**

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip cmake ninja-build git build-essential unzip
```

**Step 2. Get the project onto the machine.** Copy the zip, not your Windows folder: the Windows
`pqfl-venv` folder does not work on Linux. From Windows PowerShell (replace the user name and IP):

```powershell
scp C:\Users\user\Downloads\pqfl-jetson.zip jetson@192.168.1.10:~/
```

Then on the Jetson:

```bash
cd ~
unzip pqfl-jetson.zip
cd ~/pqfl-jetson
```

**Step 3. Create the virtual environment**

```bash
python3 -m venv ~/pqfl-venv
source ~/pqfl-venv/bin/activate
```

The prompt starts with `(pqfl-venv)`. Repeat the `source` line in every new terminal. The venv lives
in your home folder, outside the project, so updating the project never deletes it.

**Step 4. Install the packages**

```bash
pip install -r requirements.txt
```

**Step 5. Build liboqs** (first time only, 5–15 minutes on a Jetson)

```bash
python3 -c "import oqs; print('ML-KEM-512' in oqs.get_enabled_kem_mechanisms())"
```

Ends with `True`. liboqs is installed in `~/_oqs` and reused from then on.

**Step 6. Turn off Flower's usage reporting** (add it to `~/.bashrc` to make it permanent)

```bash
export FLWR_TELEMETRY_ENABLED=0
echo 'export FLWR_TELEMETRY_ENABLED=0' >> ~/.bashrc
```

**Step 7 (Jetson only). PyTorch, for the realistic workload.** Install the PyTorch and torchvision
wheels NVIDIA publishes for your JetPack release. Skip this if you only use the default numpy workload.

---

## Part 2: Check it works

In an activated window, inside the project folder.

**Step 1. Run the unit tests**

```powershell
python -m pytest -q          # Windows
```
```bash
python3 -m pytest -q         # Linux
```

Expected: `35 passed` and a couple of warnings. The warnings come from libraries Flower uses and are
harmless. If Windows Firewall asks about Python, allow it on private networks.

Useful variations: `-v` shows each test's name, `-x` stops at the first failure, and `-k replay` runs
only tests with "replay" in their name.

| Test file | What it checks |
| --- | --- |
| `tests/test_channel.py` (12 tests) | Encryption both ways in every mode and cipher; hybrid adds exactly 800 B up and 768 B down; tampered, wrong-round and replayed frames rejected; PSK mismatch fails; session stored before the handshake completes |
| `tests/test_server_robustness.py` (6 tests) | Good updates averaged; bad updates dropped; minimum-results rule; failures logged; unresponsive client skipped |
| `tests/test_loralink.py` (5 tests) | LoRa modem protocol, duty-cycle wait, packet limits, error reporting (simulated modem) |
| `tests/test_lora_transport.py` (12 tests) | Fragmentation and reassembly, 30% packet loss, giving up cleanly, full handshake over simulated LoRa (clean and 20% loss), both duty-cycle policies |

**Step 2. Create the pre-shared key** (once; the same file must be on every machine)

```powershell
python scripts\make_psk.py psk.bin          # Windows
```
```bash
python3 scripts/make_psk.py psk.bin         # Linux
```

**Step 3. Start the server on its own** (window 1)

```powershell
python server.py --mode hybrid --rounds 10 --psk-file psk.bin --wait-timeout 3600 --run-id server-only
```

You should see:

```
[server] key service (hybrid/aes128gcm) on 0.0.0.0:9100
[server] round 0: loss=2.3026 acc=0.0940
INFO :      [ROUND 1]
```

The server is now waiting for clients. "Round 0" is the starting model being evaluated: about 10%
accuracy, which is random guessing over 10 classes. `--wait-timeout 3600` makes each round wait up
to an hour for clients. Stop it with **Ctrl+C**.

**Step 4. Probe the handshake** (window 2, activated, same folder, while the server runs)

```powershell
python -c "from pqfl.keyservice import client_handshake; from pqfl.crypto import Kem; r = client_handshake('127.0.0.1', 9100, 'probe', 'hybrid', 'aes128gcm', open('psk.bin','rb').read(), Kem()); print('handshake OK', round(r.handshake_ms, 1), 'ms, sent', r.bytes_sent, 'recv', r.bytes_recv)"
```

(On Linux, use `python3` instead of `python`.)

Expected: `handshake OK ... ms, sent 920 recv 896`. The first handshake is slower because of one-off
start-up; run it a few times.

To check the ports are open: `netstat -ano | findstr ":8080 :9100"` on Windows, or
`ss -ltnp | grep -E ':8080|:9100'` on Linux.

---

## Part 3: Run on one machine

A full run with a server and two clients on one computer. It proves the whole system works before
you involve the network.

### Linux: one command

```bash
scripts/run_local.sh 3 784 2      # rounds, model size (dim), rekey every N rounds
```

It runs all three modes (`none`, `classical`, `hybrid`) one after the other and prints where the CSVs
went. Full logs are in `/tmp/pqfl_server_<mode>.log` and `/tmp/pqfl_client_<mode>_<n>.log`.

### Windows: three windows

In each window: `cd` to the project, run `.\pqfl-venv\Scripts\Activate.ps1`, and set
`$env:FLWR_TELEMETRY_ENABLED = "0"`. Start them in this order.

**Window 1, server:**
```powershell
python server.py --mode hybrid --rounds 3 --psk-file psk.bin --flower-addr 127.0.0.1:8080 --key-host 127.0.0.1 --run-id local-hybrid
```

**Window 2, client 0:**
```powershell
python client.py --mode hybrid --client-id c0 --partition 0 --rekey-every 2 --psk-file psk.bin --run-id local-hybrid
```

**Window 3, client 1:**
```powershell
python client.py --mode hybrid --client-id c1 --partition 1 --rekey-every 2 --psk-file psk.bin --run-id local-hybrid
```

Window 1 shows rounds 1–3 completing, then `[server] logs in results/local-hybrid/`. Repeat with
`--mode none` and `--mode classical` (on all three commands) for the baselines, each with its own
`--run-id`.

---

## Part 4: Run on two Jetsons

Jetson A runs the server and one client; Jetson B runs the other client.

**Step 1. Set up both Jetsons** with [Part 1, Option B](#option-b-linux-jetson-or-wsl), then run
`python3 -m pytest -q` on each. Both must show `35 passed`.

**Step 2. Find Jetson A's IP address** (on Jetson A):

```bash
hostname -I
```

These steps use `192.168.1.10` as an example; replace it with your address.

**Step 3. Copy the same PSK to both boards.** Create it on Jetson A and copy it to B:

```bash
python3 scripts/make_psk.py psk.bin
scp psk.bin jetson@192.168.1.11:~/pqfl-jetson/
```

**Step 4. Open the server ports on Jetson A** (only needed if its firewall is on):

```bash
sudo ufw status                     # "inactive" means nothing to do
sudo ufw allow 8080,9100/tcp        # only if active
```

**Step 5. Test the network path.** Start the server on Jetson A (Part 2, step 3). On Jetson B, run
the handshake probe from Part 2, step 4, with `127.0.0.1` replaced by `192.168.1.10`. You should get
`handshake OK`.

**Step 6. Run the experiment.** Use the same `--run-id` everywhere so all CSVs land in one folder name.

```bash
# Jetson A, terminal 1: server
python3 server.py --mode hybrid --rounds 20 --psk-file psk.bin --run-id exp1-hybrid

# Jetson A, terminal 2: client A
python3 client.py --mode hybrid --server 127.0.0.1 --client-id jetson-a --partition 0 --rekey-every 5 --psk-file psk.bin --run-id exp1-hybrid

# Jetson B: client B
python3 client.py --mode hybrid --server 192.168.1.10 --client-id jetson-b --partition 1 --rekey-every 5 --psk-file psk.bin --run-id exp1-hybrid
```

**Step 7. Log power** (optional, one extra terminal on each board, started before the run):

```bash
scripts/power_log.sh results/exp1-hybrid/tegrastats_a.log      # on B: tegrastats_b.log
```

Stop it with Ctrl+C after the run.

**Step 8. Collect the results.** Jetson A has the server CSVs and client A's; Jetson B has client B's.
Copy B's into A's folder:

```bash
# on Jetson B
scp -r results/exp1-hybrid/* jetson@192.168.1.10:~/pqfl-jetson/results/exp1-hybrid/
```

---

## Part 5: Run the paper experiments

| Factor | Levels | Option |
| --- | --- | --- |
| Security mode | none, classical, hybrid | `--mode` (server and clients) |
| Update size | about 31 KB, 400 KB, 4 MB, plus the CNN | `--dim 784`, `10000`, `100000`, or `--task torch` (server and clients) |
| Rekey policy | every round, every 5 rounds, once | `--rekey-every 1`, `5`, `0` (clients) |
| Repetitions | at least 10 per combination | a different `--run-id` each time |

Name runs so you can group them later, for example `--run-id hybrid_d784_r5_rep03`.

When analysing:

1. Discard the first handshake of each client process: it includes one-off library start-up.
2. Exclude any round whose `event` in `rounds_server.csv` is not `ok`, and report how many you excluded.
3. Report means with 95% confidence intervals.
4. Record the versions used (Python, Flower, liboqs, JetPack) in the paper:
   `pip show flwr liboqs-python cryptography`.

---

## Part 6: Read the results

Everything goes to `results/<run-id>/`.

| File | One row per | Main columns |
| --- | --- | --- |
| `handshake_<client>.csv` | handshake (initial and each rekey) | `handshake_ms`, `bytes_sent`, `bytes_recv`, `round` |
| `rounds_<client>.csv` | round, on that client | `rekeyed`, `handshake_ms`, `open_ms`, `train_ms`, `seal_ms`, `plain_bytes`, `wire_bytes` |
| `rounds_server.csv` | round × client × direction | `direction` (down/up), `event`, `detail`, `session_ms`, `crypto_ms`, `plain_bytes`, `wire_bytes` |
| `handshake_server.csv` | handshake, server side | `client_id`, `session_id`, `handshake_ms` |
| `eval_server.csv` | round | `loss`, `accuracy` |
| `tegrastats_*.log` | power sample (if logged) | raw tegrastats output |

Every row has a `ts` (Unix timestamp) column for lining up files with each other and with the power log.
In encrypted modes, `wire_bytes − plain_bytes` is always 40 (session ID 16 + counter 8 + tag 16).

---

## Part 7: Update the code safely

When you receive a new version:

1. **Extract the zip somewhere else** (for example `Downloads`), **not** over your project folder.
2. **Copy across only the changed files.** Your `pqfl-venv`, `psk.bin` and `results` stay untouched.
3. Run the tests again (Part 2, step 1).

If the virtual environment was deleted by accident, recreate it with Part 1 steps 3–4. liboqs does
not rebuild: it stays in `C:\Users\user\_oqs` (Windows) or `~/_oqs` (Linux).

---

## Part 8: Troubleshooting

### `source` is not recognised
You are in PowerShell; `source` is a Linux command. Use `.\pqfl-venv\Scripts\Activate.ps1`.

### `.\pqfl-venv\Scripts\Activate.ps1` is not recognised
The `pqfl-venv` folder is missing, usually because the project folder was replaced with a fresh
extract. Run `Get-ChildItem` to check, then recreate it with Part 1, steps 3–4.

### Running scripts is disabled
PowerShell blocks `Activate.ps1` by default. Allow it for your user once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### `cmake` is not recognised
The window was opened before CMake was installed. Close all PowerShell windows and open a new one.
If it still fails, add CMake to your user PATH, then open a new window again:
```powershell
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";C:\Program Files\CMake\bin", "User")
```

### `import oqs` fails with `FileNotFoundError: [WinError 2]`
liboqs-python cannot find `cmake`. Fix it as above, then retry in a new window. Clear any half-finished
build first:
```powershell
Remove-Item -Recurse -Force C:\Users\user\_oqs -ErrorAction SilentlyContinue
```

### `import oqs` builds, then says `No oqs shared libraries found`
Python cannot find the built DLL. In that window:
```powershell
$env:OQS_INSTALL_PATH = "C:\Users\user\_oqs"
$env:PATH = "C:\Users\user\_oqs\bin;$env:PATH"
```

### `winget install ... BuildTools` fails with exit code 1
The Build Tools are probably already installed. Check for the compiler with the `vswhere` command in
Part 1, Option A, step 1. If it is missing, add **Desktop development with C++** with Visual Studio
Installer → Modify, and restart Windows if asked.

### `pytest` error: "Config file ... not found"
Two commands were joined on one line (for example `pytest -qpython ...`). Run them one at a time.

### `KeyError: unknown session` in tests
This was a timing bug in older versions: the server confirmed the handshake before saving the session.
Fixed in the current `pqfl/keyservice.py`; update that file.

### `server confirm tag mismatch` / `client confirm tag mismatch`
The PSK files differ. Copy the same `psk.bin` to every machine, or recreate it once and copy it again.

### `Connection refused`
The server is not running, the address is wrong, or a firewall blocks port 9100 or 8080 (Part 4, step 4).

### Ctrl+C does not stop the server or client
Older versions ignored Ctrl+C on Windows because Flower blocks the main thread. Update `server.py`,
`client.py` and add `pqfl/runner.py`; Ctrl+C then stops within about half a second. To stop a stuck
process anyway: press **Ctrl+Break**, close the window, or find and stop it by port:
```powershell
Get-NetTCPConnection -LocalPort 8080,9100 -State Listen | Select-Object LocalPort, OwningProcess
Stop-Process -Id <OwningProcess> -Force
```

### Clients fail with `GrpcBridgeClosed` and accuracy never changes
Usually the server and clients were started with different `--dim` (or `--task`). The client cannot
train the model it receives and exits. Give all three commands the same `--dim`, `--task` and `--run-id`.

### The server waits and nothing happens
It is waiting for `--min-clients` clients (default 2). Start both clients, or lower `--wait-timeout`
to give up sooner.

---

## Part 9: LoRa radio link

Each machine (PC or Jetson) gets an **Arduino Uno + Dragino LoRa Shield v1.4** connected by USB.
The computer does all the cryptography and learning; the Arduino only moves bytes between USB and
the radio.

```
Jetson / PC (Python)  --USB serial-->  Arduino Uno + Dragino shield  --LoRa 868 MHz-->  ...
```

**Before you start**
- Check both shields are the **868 MHz** version (printed on the module or the box). Both must match.
- **Always screw the antenna on before powering the shield.** Transmitting without an antenna can
  damage the radio chip.
- The 868 MHz band has duty-cycle limits (typically 1%). The software waits automatically.

**Step 1. Install the Arduino IDE** from arduino.cc. In the IDE: **Tools → Manage Libraries**, search
**LoRa**, install **"LoRa" by Sandeep Mistry** (tested with version 0.8.0).

**Step 2. Upload the modem sketch** to each Uno: open `arduino/lora_modem/lora_modem.ino`, choose
**Tools → Board → Arduino Uno** and the right **Port**, then click **Upload**. The sketch uses about
24% of the Uno's flash and 39% of its RAM.

**Step 3. Find the serial port**
- Windows: the port shown in the Arduino IDE (e.g. `COM5`), or Device Manager → Ports.
- Jetson / Linux: usually `/dev/ttyACM0`. Give your user access once, then log out and in:
  ```bash
  sudo usermod -aG dialout $USER
  ```
Close the Arduino IDE's Serial Monitor before running Python: only one program can use the port.

**Step 4. Install pyserial** (already in `requirements.txt`): `pip install -r requirements.txt`.

**Step 5. Run the link test.** Responder first, then pinger; same `--sf` on both:
```powershell
python scripts\lora_ping.py --port COM5 --role responder
python scripts\lora_ping.py --port COM6 --role pinger --count 20 --size 32
```
Both can run on one PC with two Arduinos on two USB ports.

Expected: each ping printed with airtime, round-trip time, RSSI and SNR, then a summary. With the
radios a metre apart, expect no loss and a strong signal (RSSI roughly -30 to -70 dBm). The measured
airtime should be close to the formula value; RTT minus twice the airtime is the USB and processing
overhead. Results go to `results/lora-ping/`.

Repeat at `--sf 9` and `--sf 12` (fewer pings: the duty-cycle wait grows with airtime).

**Serial protocol** (documented at the top of the sketch): frames `0xAA 0x55 | type | length |
payload | XOR check`, 115200 baud. Python side: `pqfl/loralink.py` (`LoRaLink`).

| Problem | Fix |
| --- | --- |
| `no reply from modem` | Wrong port, sketch not uploaded, or the Serial Monitor is open |
| `modem error 1: radio init failed` | Shield not seated on the Uno, or not powered |
| `could not open port ... Access is denied` | Another program (Arduino IDE) is using the port |
| `Permission denied: '/dev/ttyACM0'` | Add yourself to `dialout` (step 3) and log in again |
| Pings sent but never echoed | Different `--sf` or `--freq` on the two sides, responder not running, or antenna missing |


---

## Part 10: MNIST: PC server + two Jetson clients

The PC runs the Flower server; each Jetson runs one client and trains on its own half of MNIST on
its GPU. Run the same experiment on the PC alone first, so the two can be compared.

**Fixed settings for both runs** (keep them identical): 5 rounds, 1 local epoch, learning rate 0.01,
batch size 64, `--seed 0`, client A = `--partition 0`, client B = `--partition 1`, `--num-partitions 2`.
The split is deterministic: client k trains on MNIST training images k, k+2, k+4, ... (30,000 each).

### Step 1. Prepare each Jetson

1. Python set-up as in Part 1 (Option B). Create the venv with access to NVIDIA's PyTorch:
   ```bash
   python3 -m venv --system-site-packages ~/pqfl-venv
   ```
2. Install the PyTorch and torchvision builds NVIDIA publishes for your JetPack release (see NVIDIA's
   "Installing PyTorch for Jetson Platform" guide). Then check the GPU is visible:
   ```bash
   python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   It must print `True` and the Orin GPU name. If it prints `False`, training will run on the CPU and
   the client log will say so.
3. MNIST downloads automatically on first use (needs internet). Without internet, copy the `data`
   folder from the PC into `~/pqfl-jetson/data` on each Jetson.
4. Copy the same `psk.bin` from the PC to both Jetsons.

### Step 2. Prepare the PC as the server

1. Install PyTorch on the PC too (the server evaluates the model on the MNIST test set):
   `pip install torch torchvision`.
2. Find the PC's IP address: `ipconfig` (IPv4 address on the network the Jetsons use).
3. Allow the two server ports through Windows Firewall (PowerShell **as Administrator**; the network
   must be set to Private):
   ```powershell
   New-NetFirewallRule -DisplayName "pqfl server" -Direction Inbound -Protocol TCP -LocalPort 8080,9100 -Action Allow -Profile Private
   ```

### Step 3. Baseline run on the PC only (three PowerShell windows)

```powershell
python server.py --task torch --mode hybrid --rounds 5 --seed 0 --psk-file psk.bin --run-id mnist-pc
python client.py --task torch --mode hybrid --client-id pc-a --partition 0 --seed 0 --psk-file psk.bin --run-id mnist-pc
python client.py --task torch --mode hybrid --client-id pc-b --partition 1 --seed 0 --psk-file psk.bin --run-id mnist-pc
```

### Step 4. The Jetson run

PC (server):
```powershell
python server.py --task torch --mode hybrid --rounds 5 --seed 0 --psk-file psk.bin --run-id mnist-jetson
```
Jetson A and Jetson B (replace `192.168.1.20` with the PC's IP):
```bash
python3 client.py --task torch --mode hybrid --server 192.168.1.20 --client-id jetson-a --partition 0 --seed 0 --psk-file psk.bin --run-id mnist-jetson
python3 client.py --task torch --mode hybrid --server 192.168.1.20 --client-id jetson-b --partition 1 --seed 0 --psk-file psk.bin --run-id mnist-jetson
```
Optional GPU evidence: in another terminal on each Jetson, before starting the client,
`scripts/power_log.sh results/mnist-jetson/tegrastats_a.log` (GPU load is the `GR3D_FREQ` value).

**What to check** (supervisor's items 1-2):

| Evidence | Where |
| --- | --- |
| Both Jetsons took part in every round | `server.log` lines "received 2 valid update(s) from jetson-a(30000), jetson-b(30000)"; `rounds_summary.csv` column `clients_ok` |
| Each Jetson used its GPU | first line of `client_<id>.log` (`device=cuda (Orin ...)`); `rounds_<id>.csv` columns `device`, `gpu_mem_peak_mb`; `client_info_<id>.json` |
| Time per round | `rounds_summary.csv` (`fit_duration_s`); `server.log` "round time" |
| Total training time, final accuracy | `run_summary.json` (`total_training_time_s`, `final_accuracy`); last `server.log` lines |

Round time starts when the server has selected the clients, so waiting for clients to connect is not
counted (it is recorded separately as `waited_for_clients_s`).

### Step 5. Inference with the final model (supervisor's item 3)

The server saves `results/mnist-jetson/final_model.npz` (and its SHA-256 in `final_model.json`).
Copy it to both Jetsons, then on each:
```bash
python3 scripts/infer.py --model results/mnist-jetson/final_model.npz --run-id mnist-jetson --tag jetson-a
python3 scripts/infer.py --model results/mnist-jetson/final_model.npz --run-id mnist-jetson --tag jetson-b
```
Run it on the PC as well with `--tag pc` for comparison. Every machine uses the same 10 test images
(chosen by `--seed 0`). Output in `results/mnist-jetson/inference/`: per-image predictions and times
(`inference_<tag>.csv`), a summary with device and model checksum (`inference_<tag>.json`), and an
image strip with true and predicted labels (`samples_<tag>.png`). Identical checksums prove every
machine loaded the same model.

### Step 6. Collect all logs on the PC

From PowerShell on the PC (Windows has `scp` built in):
```powershell
scp -r jetson@JETSON_A_IP:~/pqfl-jetson/results/mnist-jetson/* results\mnist-jetson\
scp -r jetson@JETSON_B_IP:~/pqfl-jetson/results/mnist-jetson/* results\mnist-jetson\
```
The `results\mnist-jetson` folder then holds the server's and both clients' logs for the review.

---

## Part 11: Post-quantum handshake over LoRa

The same handshake as on the network (Part 2), carried over the two Arduino LoRa modems (Part 9).
Messages are split into LoRa packets (up to 251 bytes of data each) and acknowledged with a
selective ACK, so only lost packets are resent (`pqfl/lora_transport.py`).

**Try it without hardware first** (simulated radios, real airtime from the formula):
```powershell
python scripts\lora_handshake.py --simulate --mode hybrid --runs 3 --duty off --psk-file psk.bin
python scripts\lora_handshake.py --simulate --mode hybrid --runs 3 --duty off --loss 0.2 --psk-file psk.bin
```

**On the two modems** (server first; same `--sf`, `--mode`, `--duty` and PSK on both):
```powershell
python scripts\lora_handshake.py --role server --port COM9  --mode hybrid --psk-file psk.bin --duty hourly
python scripts\lora_handshake.py --role client --port COM10 --mode hybrid --psk-file psk.bin --duty hourly --runs 5
```

**Duty-cycle policy** (`--duty`) changes the result a lot, so record which one you used:

| Policy | Rule | Hybrid handshake at SF7 (estimate) |
| --- | --- | --- |
| `hourly` | at most 36 s of airtime per device per hour (the ETSI rule as written) | about 3 s; uses about 1.6 s of the hourly budget |
| `per-packet` | silent 99x the airtime after every packet (LoRaWAN-style) | about 4 minutes |
| `off` | no limit (simulation or shielded lab only) | about 3 s |

At SF12 one hybrid handshake uses about 36 s of airtime per side, the whole hourly budget (classical:
about 7 s). Start with SF7.

Output: `results/lora-handshake/<run-id>_client.csv` and `_server.csv`: handshake time, data packets,
retransmissions, ACKs, airtime, bytes on air and time spent waiting for the duty cycle, per run.

---

## Reference

### Modes (the three baselines)

| `--mode` | Key exchange | Update protection |
| --- | --- | --- |
| `none` | — | plaintext |
| `classical` | X25519 | AEAD |
| `hybrid` | ML-KEM-512 + X25519 | AEAD |

`--aead` chooses `aes128gcm` (default) or `chacha20poly1305`.

### How it works

```
 client Jetson                               server Jetson
 ┌──────────────┐  TCP :9100 (handshake)  ┌────────────────────┐
 │ PQClient     │ ──────────────────────▶ │ KeyService         │
 │  session mgr │ ◀────────────────────── │  SessionStore      │
 │              │  gRPC :8080 (Flower)    │ PQFedAvg strategy  │
 │  AEAD seal ──┼───── sealed update ───▶ │  AEAD open → FedAvg│
 │  AEAD open ◀─┼──── sealed global ───── │  AEAD seal         │
 └──────────────┘                         └────────────────────┘
```

1. **Handshake** (`pqfl/keyservice.py`): ClientHello (X25519 public key + ML-KEM-512 public key) →
   ServerHello (X25519 public key + ML-KEM ciphertext + session ID) → client and server
   key-confirmation tags. The server stores the session before sending its confirmation.
2. **Key schedule** (`pqfl/crypto.py`): `HKDF-Extract(PSK, ss_x25519 ‖ ss_mlkem)`, then separate keys
   for each direction, bound to the SHA-256 hash of the handshake messages.
3. **Each round**: the server asks each client for its current session (the client rekeys at that
   point if its policy says so), encrypts the global model for each client, and decrypts each update
   before FedAvg. The session ID, direction and round are authenticated with every frame, and counters
   reject replays.
4. **Rekey policy** (`--rekey-every N`): `1` = every round, `N` = every N rounds, `0` = once.

**Authentication:** with `--psk-file` the handshake is authenticated by the pre-shared key. Without
it, an active man-in-the-middle is possible, and the server prints a warning. Post-quantum signatures
(ML-DSA) are future work.

**Scope:** this protects updates on the network. The server sees each client's update after decrypting
it (the server is trusted); secure aggregation is complementary and out of scope.

### Server options (`server.py`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--mode` | `hybrid` | `none`, `classical` or `hybrid` |
| `--aead` | `aes128gcm` | or `chacha20poly1305` |
| `--task` | `numpy` | or `torch` (MNIST CNN) |
| `--dim` | `784` | numpy model size (update ≈ dim × 40 bytes) |
| `--rounds` | `10` | number of training rounds |
| `--min-clients` | `2` | clients that must be connected before a round starts |
| `--min-results` | = `--min-clients` | valid updates needed to aggregate a round |
| `--round-timeout` | `120` | seconds to wait for training results |
| `--props-timeout` | `30` | seconds to wait for a client's session ID |
| `--wait-timeout` | `300` | seconds to wait for enough clients before cancelling a round |
| `--flower-addr` | `0.0.0.0:8080` | Flower address and port |
| `--key-host`, `--key-port` | `0.0.0.0`, `9100` | key service address and port |
| `--psk-file` | none | pre-shared key file |
| `--out`, `--run-id` | `results`, date-time | where CSVs are written |

### Client options (`client.py`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--mode`, `--aead`, `--task`, `--dim` | as server | must match the server |
| `--server` | `127.0.0.1` | server's IP address |
| `--flower-port`, `--key-port` | `8080`, `9100` | must match the server |
| `--client-id` | required | name used in CSVs, e.g. `jetson-a` |
| `--partition`, `--num-partitions` | `0`, `2` | which slice of the data this client trains on |
| `--epochs` | `1` | local training epochs per round |
| `--rekey-every` | `0` | rekey policy (see above) |
| `--psk-file` | none | must be the same file as the server's |
| `--out`, `--run-id` | `results`, date-time | use the same run ID as the server |

### When a client fails

One bad or slow client never stops the run. Each case is logged in `rounds_server.csv` (`event` column).

| What happens | Server behaviour | `event` |
| --- | --- | --- |
| No session ID within `--props-timeout` | Client skipped for that round | `skipped_no_session` |
| Client hangs or disconnects during training | Counted as a failure | `client_failed` |
| Update fails decryption (tampered, replayed, wrong round, unknown session) | Dropped; other updates still used | `decrypt_failed` |
| Fewer than `--min-results` valid updates | No aggregation; previous model kept | `round_skipped` |
| Fewer than `--min-clients` connected after `--wait-timeout` | Round cancelled; next round tries again | `round_skipped` |

For the paper, keep the defaults so every aggregated round uses both devices. To let training continue
on one device after the other drops, use `--min-clients 1 --min-results 1`; round 1 may then start
before the second client connects.

### Project files

| File | Purpose |
| --- | --- |
| `server.py` | Flower server, `PQFedAvg` strategy, key service start-up, failure handling |
| `client.py` | Flower client with session management and rekey policy |
| `pqfl/crypto.py` | ML-KEM wrapper, handshake message formats, HKDF key schedule, AEAD `Session` |
| `pqfl/keyservice.py` | TCP handshake (server and client sides), `SessionStore` |
| `pqfl/channel.py` | Wraps and unwraps Flower parameters (encrypt/decrypt) |
| `pqfl/wire.py` | Converts weight arrays to and from bytes safely (no pickle) |
| `pqfl/metrics.py` | Thread-safe CSV logger |
| `pqfl/runner.py` | Runs Flower in a background thread so Ctrl+C works on Windows |
| `pqfl/task_numpy.py` | Lightweight synthetic workload with an adjustable model size |
| `pqfl/task_torch.py` | MNIST CNN workload for the Jetsons |
| `scripts/make_psk.py` | Creates a 32-byte pre-shared key |
| `scripts/run_local.sh` | One-machine run of all three modes (Linux) |
| `scripts/power_log.sh` | Logs Jetson power with tegrastats |
| `scripts/handshake_demo.py` | Prints the handshake step by step (keys, messages, sizes, checks) for learning |
| `pqfl/loralink.py` | `LoRaLink`: talks to the Arduino LoRa modem over USB serial; duty-cycle wait |
| `arduino/lora_modem/lora_modem.ino` | Arduino Uno + Dragino shield sketch: USB ↔ LoRa modem |
| `scripts/lora_ping.py` | LoRa link test: airtime, round-trip time, RSSI, SNR, loss |
| `pqfl/lora_transport.py` | `LoRaMessenger`: fragmentation, selective ACK with poll bit, retransmission over LoRa |
| `pqfl/sim_radio.py` | Simulated LoRa radios (airtime, half-duplex, loss) for tests and `--simulate` |
| `scripts/lora_handshake.py` | Post-quantum handshake over LoRa (hardware or simulated) with measurements |
| `scripts/infer.py` | Loads `final_model.npz`, predicts fixed test images, times inference |
| `scripts/model_size.py` | Exact update sizes per workload, compression estimates, and LoRa packets and airtime |
| `tests/` | 35 unit tests (17 use simulated LoRa radios) |

### Known limitations

- Tested on Linux x86-64 (all tests and the one-machine run pass) and Windows with Python 3.12
  (the 18 non-LoRa tests pass).
- LoRa modem: tested on real hardware (Arduino Uno WiFi Rev2 and UNO R4 WiFi with Dragino LoRa Shield
  v1.4): airtime matches the formula at SF7 and SF12, ping test 10/10 with 25.8 ms testbed overhead.
- LoRa handshake (`lora_handshake.py`) and transport: tested on simulated radios, including 20-30%
  packet loss. **Not yet run on the real modems.**
- MNIST (`--task torch`, `infer.py`): tested end to end on CPU with a small synthetic MNIST-format
  dataset. **Not yet run on real MNIST or on the Jetson GPUs.**
  **Not yet run on Jetson hardware**, and `pqfl/task_torch.py` is untested.
- The numpy workload is deliberately easy (accuracy reaches 1.0 quickly); it exists to vary the update
  size. Use `--task torch` to show accuracy is unchanged by the security layer.
- Uses Flower's older `start_server` / `start_client` API, which works in Flower 1.45 with deprecation
  warnings. Pin the Flower version you benchmark with and report it in the paper.
- Authentication relies on one shared PSK, so a client's `--client-id` is self-declared. Per-device PSKs
  or ML-DSA signatures would remove this limitation.

# Kubernetes demo runbook (Windows 11, PowerShell, Docker Desktop + Kind)

## How the Kubernetes part works (30-second explanation)
1. `kind create cluster --config kind-config.yaml` builds a 10-node cluster **inside Docker**: 1 control-plane + 9 workers.
   Each worker carries labels: `node-id`, `topology.kubernetes.io/region` (DC_EU / DC_US / DC_ASIA) and `mips`.
2. **Kepler** (DaemonSet) exposes energy metrics. (Per-pod energy needs `kube.enabled: true` in `kepler-manifest.yaml`.)
3. `pod_submission` creates Pods with `schedulerName: sustainability-scheduler`. The default kube-scheduler ignores them,
   so they stay **Pending**. Annotations carry the workload features (CPU, memory, duration, deadline, nominal node).
4. `custom_scheduler` (our code) polls the Pending pods, runs the ASO planner (runtime model v3 + Monte-Carlo digital twin,
   NSG, SLA-risk gate, load awareness) and then **binds** the pod to the chosen node with the Kubernetes Binding API
   (or holds it back = DELAY, to run in a greener hour).
5. Every step is appended to `results/live/events.jsonl`; the dashboard's **Live cluster** page shows decisions,
   per-node pods and the carbon tally.
Note: Kind has no live migration (CRIU). "MIGRATE" means "start on a different node than the nominal one".

## A. One-time setup
```powershell
docker version                                   # Docker Desktop must be running (whale icon steady)
kind create cluster --name aso --config kind-config.yaml
kubectl config use-context kind-aso
kubectl get nodes -L node-id,topology.kubernetes.io/region     # expect 10 nodes, 9 with node-id + region
docker pull busybox:latest                       # pods use busybox; preload it so the demo never waits on a download
kind load docker-image busybox:latest --name aso
kubectl apply -f kepler-manifest.yaml            # optional (energy telemetry)
kubectl -n kepler get pods
python -m src.evaluation.audit --csv-path data/borg_traces_data.csv
```

## B. Demo script (about 8 minutes) - four terminals + browser
| Step | Where | Command | What to say |
|---|---|---|---|
| 1 | Docker Desktop -> Containers | (look) | "The cluster is 10 Docker containers: `aso-control-plane`, `aso-worker` ... `aso-worker9`." |
| 2 | Terminal 1 | `kubectl get nodes -L node-id,topology.kubernetes.io/region` | "Three regions x three nodes, labelled with hardware capacity." |
| 3 | Terminal 2 | `python -m src.layer7_execution.custom_scheduler --engine aso --reset-log --time-scale 600` | "This is our scheduler. It trains the runtime model, then watches for Pending pods." |
| 4 | Terminal 3 | `kubectl get pods -n sustainability-sim -o wide -w` | "Live view of pods and the node each one lands on." |
| 5 | Browser | `streamlit run ui/app.py` (separate terminal) -> page **Live cluster** | "Same data, visualised: grid intensity per region, pods per node, decision feed, carbon tally." |
| 6 | Terminal 5 | `python -m src.layer7_execution.pod_submission --from-trace data/borg_traces_data.csv --count 20 --interval-sec 4 --balance-regions` | "Pods arrive from the Borg trace. Default Kubernetes would leave them where they are; ours decides." |
| 7 | Terminal 1 | `kubectl describe pod <pod-name> -n sustainability-sim` | "Annotations show the nominal node; `Node:` shows where we actually placed it." |
| 8 | Docker Desktop | Containers -> click an `aso-worker` -> Stats; or `docker stats --no-stream` | "CPU/memory of the node containers move as pods start." |
| 9 | Browser | pages **Policy comparison**, **Ablation**, **Break-even** | "Benchmark results versus the baselines." |

Time compression: `--time-scale 600` means 1 real second = 10 simulated minutes, so the carbon-intensity curves move during the demo
and "DELAY" decisions (hold until a greener hour) resolve within a minute.

## C. What Docker Desktop will and will not show
* **Shows:** 10 containers named `aso-*` (the Kubernetes nodes), their CPU/memory/logs/terminal, and the images
  (`kindest/node`, `busybox`). `docker ps --format "table {{.Names}}\t{{.Status}}"` prints the same list.
* **Does not show:** each Kubernetes pod as its own Docker container - pods run *inside* the node containers (containerd).
  To show them from Docker's side: `docker exec aso-worker crictl ps` (swap in any worker name).
* The cluster will not appear under Docker Desktop's built-in "Kubernetes" setting (that is a separate cluster); use `kubectl`.
* For a richer picture of the cluster: **k9s** (terminal UI), **Headlamp** or **Lens/Freelens** (desktop apps) can connect to the
  `kind-aso` context. They are optional; install only if you rehearse with them.

## D. Pre-demo checklist (30 minutes before)
1. Docker Desktop running; give it enough memory (10 nodes are heavy). If it is slow, create `%UserProfile%\.wslconfig` with
   `[wsl2]` / `memory=10GB`, then `wsl --shutdown` and restart Docker Desktop.
2. `kubectl get nodes` shows 10 nodes `Ready`; busybox preloaded.
3. `kubectl delete pods --all -n sustainability-sim` (clean slate) and run the scheduler with `--reset-log`.
4. Do one full rehearsal. Record a 2-minute screen capture as a fallback.
5. Fallback without Docker: `python -m src.layer7_execution.live_simulator --jobs 200 --rate 2 --time-scale 600` feeds the same dashboard page.

## E. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `Kubernetes API not reachable` | Docker not running, or wrong context: `kubectl config use-context kind-aso`; `kubectl get nodes` |
| Pods stay `Pending` | scheduler not running or erroring (read its terminal); `kubectl describe pod ...` -> Events |
| `ImagePullBackOff` | preload: `kind load docker-image busybox:latest --name aso` |
| Nodes `NotReady` after reboot | `docker start $(docker ps -aq --filter name=aso)` or recreate the cluster |
| `No host specified` | old scheduler file - use the latest `custom_scheduler.py` |
| Want a clean restart | `kubectl delete pods --all -n sustainability-sim`; restart scheduler with `--reset-log` |
| Remove everything | `kind delete cluster --name aso` |
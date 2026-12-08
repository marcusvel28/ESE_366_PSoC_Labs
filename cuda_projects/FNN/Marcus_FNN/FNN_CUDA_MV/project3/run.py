
#!/usr/bin/env python3
"""Project 3: measured CPU/GPU partitioning of the 31-operation FNN.

Quick test:
    python3 project3/run.py --quick --synthetic

Full MNIST:
    python3 project3/run.py --data data --nsight

Requires nvcc and a CUDA device.
FP16 uses half storage and FP32 arithmetic.
Accuracy is measured after training, not constrained in annealing.
Sensitivity covers transfer cost and launch geometry.
GPU reference is reconstructed, not the original Project 2 executable.
"""

import argparse
import os
import csv
import json
import math
import random
import subprocess
import time
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs/project3"
BUILD = OUT / ".build"
BIN = BUILD / "fnn_p3"


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def graph(h1, h2, batch, width):
    nodes, edges, shapes = [], [], {}
    B, dims = batch, [784, h1, h2, 10]

    def external(name, size):
        shapes[name] = size
        return name

    def add(name, op, m, n, k, inputs, output, flops, mem, special=0):
        shapes[name] = output

        nodes.append(dict(
            node=name,
            operation=op,
            M=m, N=n, K=k,
            elements=output,
            flops=flops,
            logical_bytes=mem * width,
            special_ops=special
        ))

        for src in inputs:
            edges.append(dict(
                source=src,
                destination=name,
                bytes=shapes[src] * width,
                exchanges=1
            ))

        return name

    def mm(name, m, n, k, a, b):
        return add(
            name, "matmul", m, n, k, [a, b],
            m*n, 2*m*n*k, m*k+k*n+m*n
        )

    def tr(name, m, n, a):
        return add(
            name, "transpose", m, n, 0,
            [a], m*n, 0, 2*m*n
        )

    a = {0: external("input", B*784)}
    target = external("targets", B*10)

    w = {
        i: external(f"weights_{i}", dims[i-1]*dims[i])
        for i in range(1, 4)
    }

    b = {
        i: external(f"biases_{i}", dims[i])
        for i in range(1, 4)
    }

    # Forward propagation
    for i in range(1, 4):
        k, n = dims[i-1:i+1]

        z = mm(
            f"forward_matmul_{i}", B, n, k,
            a[i-1], w[i]
        )

        a[i] = add(
            f"forward_bias_{i}", "bias", B, n, 0,
            [z, b[i]], B*n, B*n, 2*B*n+n
        )

        if i < 3:
            a[i] = add(
                f"forward_relu_{i}", "relu", B, n, 0,
                [a[i]], B*n, B*n, 2*B*n
            )

    p = add(
        "softmax", "softmax", B, 10, 0,
        [a[3]], B*10, 30*B, 30*B, 20*B
    )

    d = {
        3: add(
            "output_delta", "delta", B, 10, 0,
            [p, target], B*10, B*10, 30*B
        )
    }

    dw, db = {}, {}

    # Backward propagation
    for i in (3, 2, 1):
        k, n = dims[i-1:i+1]

        if i < 3:
            q = dims[i+1]

            tw = tr(
                f"transpose_weights_{i+1}",
                n, q, w[i+1]
            )

            raw = mm(
                f"delta_matmul_{i}",
                B, n, q, d[i+1], tw
            )

            d[i] = add(
                f"relu_backward_{i}", "relu_backward",
                B, n, 0, [raw, a[i]],
                B*n, B*n, 3*B*n
            )

        ta = tr(
            f"transpose_activation_{i-1}",
            B, k, a[i-1]
        )

        dw[i] = mm(
            f"weight_gradient_{i}",
            k, n, B, ta, d[i]
        )

        db[i] = add(
            f"bias_gradient_{i}", "bias_gradient",
            B, n, 0, [d[i]], n, B*n, B*n+n
        )

    # Parameter updates
    for i in range(1, 4):
        for label, source, grad in [
            ("weights", w[i], dw[i]),
            ("biases", b[i], db[i])
        ]:
            size = shapes[source]

            add(
                f"sgd_{label}_{i}", "sgd",
                1, size, 0, [source, grad],
                size, 2*size, 3*size
            )

    return nodes, edges


def command(args, log=None):
    cmd = [str(x) for x in args]

    if log:
        with log.open("w") as f:
            subprocess.run(
                cmd, cwd=HERE, stdout=f,
                stderr=subprocess.STDOUT, check=True
            )
    else:
        return subprocess.check_output(
            cmd, cwd=HERE, text=True
        )


def build():
    BUILD.mkdir(parents=True, exist_ok=True)

    nvcc = os.environ.get("NVCC", "nvcc")

    if not shutil.which(nvcc):
        raise RuntimeError("nvcc not found; load CUDA or set NVCC")

    probe = BUILD / "device_arch.cu"
    executable = BUILD / "device_arch"

    probe.write_text("""#include <cuda_runtime.h>
#include <cstdio>
int main() {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return 1;
    printf("%d%d", p.major, p.minor);
}
""")

    subprocess.run(
        [nvcc, str(probe), "-o", str(executable)],
        check=True
    )

    arch = subprocess.check_output(
        [str(executable)], text=True
    ).strip()

    log = BUILD / "compiler_resources.log"

    with log.open("w") as f:
        result = subprocess.run([
            nvcc, "-O3", "-std=c++14",
            "-arch=sm_" + arch,
            "--ptxas-options=-v",
            str(HERE / "engine.cu"),
            "-o", str(BIN)
        ], stderr=f)

    if result.returncode:
        raise RuntimeError("CUDA compilation failed; see " + str(log))

    print("Built for sm_" + arch, flush=True)


def geometry(node, cfg, hw, width, resource_table=None):
    tile, threads, unroll = cfg
    m, n, k = node["M"], node["N"], node["K"]
    op = node["operation"]

    if op in ("matmul", "bias", "transpose"):
        t = tile*tile
        blocks = math.ceil(m/tile)*math.ceil(n/tile)
        valid = m*n/(blocks*t)
    else:
        t = threads

        items = (
            m if op == "softmax"
            else n if op == "bias_gradient"
            else node["elements"]
        )

        blocks = math.ceil(items/t)
        valid = items/(blocks*t)

    shared = (
        2*tile*tile*width
        if op == "matmul" and unroll
        else 0
    )

    barriers = (
        2*math.ceil(k/tile)
        if op == "matmul" and unroll
        else 0
    )

    warps = math.ceil(t/hw["warp_size"])
    maxwarps = hw["max_threads_per_sm"] // hw["warp_size"]
    resident = maxwarps // warps

    if shared:
        resident = min(
            resident,
            hw["shared_memory_per_sm"] // shared
        )

    occ = min(
        1,
        resident*warps/maxwarps,
        blocks*warps/(hw["sm_count"]*maxwarps)
    )

    feasible = (
        t <= hw["max_threads_per_block"]
        and shared <= hw["shared_memory_per_block"]
        and resident > 0
    )

    registers = None

    if resource_table:
        precision = "FP32" if width == 4 else "FP16"

        if op == "matmul" and unroll:
            key = (precision, "tiled", tile, unroll, t)
        elif op in ("matmul", "bias", "transpose"):
            key = (precision, "two_d", tile, 0, t)
        else:
            key = (precision, "linear", 0, 0, t)

        r = resource_table.get(key)

        if r:
            registers = int(r["registers_per_thread"])
            shared = int(r["shared_bytes"])
            resident = int(r["resident_blocks_per_sm"])

            feasible = (
                feasible
                and t <= int(r["max_threads_per_block"])
                and resident > 0
            )

            occ = min(
                1,
                resident*warps/maxwarps,
                blocks*warps/(hw["sm_count"]*maxwarps)
            )

    return dict(
        threads=t,
        blocks=blocks,
        valid_fraction=valid,
        shared_bytes=shared,
        registers_per_thread=registers,
        registers_per_block=(
            None if registers is None else registers*t
        ),
        barriers=barriers,
        occupancy_upper_bound=occ,
        feasible=feasible,
        l2_logical_ratio=(
            node["logical_bytes"] / max(hw["l2_cache_bytes"], 1)
        )
    )


def profile(case, args, hw, nodes, edges, path, resources):
    h1, h2, precision = case
    width = 4 if precision == "FP32" else 2

    path.mkdir(parents=True, exist_ok=True)

    common = [
        BIN, "--synthetic",
        "--h1", h1, "--h2", h2,
        "--batch", args.batch,
        "--precision", precision,
        "--epochs", 1,
        "--limit", args.batch*4
    ]

    # Measure CPU execution of every process graph node.
    cpu_file = path / "cpu.csv"

    command(
        common + ["--device", "CPU", "--profile", cpu_file],
        path / "cpu.log"
    )

    cpu = {
        r["node"]: float(r["ms"])
        for r in read_csv(cpu_file)
    }

    timings = {}
    records = []

    # Search space for GPU launch configurations.
    configs = [
        (t, 256, u)
        for t in (8, 16, 32)
        for u in (0, 1, 4)
    ] + [
        (16, t, 4)
        for t in (32, 64, 128, 192, 320)
    ]

    for cfg in configs:
        tile, threads, unroll = cfg

        if not all(
            geometry(n, cfg, hw, width, resources)["feasible"]
            for n in nodes
        ):
            continue

        tag = f"{tile}_{threads}_{unroll}"
        file = path / f"gpu_{tag}.csv"

        try:
            command(common + [
                "--tile", tile,
                "--threads", threads,
                "--unroll", unroll,
                "--profile", file
            ], path / f"gpu_{tag}.log")

        except subprocess.CalledProcessError:
            print("Skipping failed GPU configuration:", tag, flush=True)
            continue

        timings[cfg] = {
            r["node"]: float(r["ms"])
            for r in read_csv(file)
        }

        if set(timings[cfg]) != set(cpu):
            raise RuntimeError("Missing profiled operations")

        for n in nodes:
            name = n["node"]
            g = geometry(n, cfg, hw, width, resources)

            # W1N: weighted computational load.
            load = (
                n["flops"]
                + n["logical_bytes"]/width
                + 4*n["special_ops"]
            )

            intensity = n["flops"]/max(n["logical_bytes"], 1)

            # W2N: measured GPU speed advantage with
            # additional architectural suitability terms.
            speed = cpu[name]/max(timings[cfg][name], 1e-9)

            score = math.log(max(speed, 1e-9)) + .1*(
                intensity/(1+intensity)
                + g["valid_fraction"]
                + g["occupancy_upper_bound"]
            )

            records.append(dict(
                node=name,
                tile=tile,
                threads_1d=threads,
                unroll=unroll,
                cpu_ms=cpu[name],
                gpu_ms=timings[cfg][name],
                W1N=load,
                W2N=score,
                **g
            ))

    if not timings or (16, 256, 4) not in timings:
        raise RuntimeError(
            "Default GPU configuration failed; inspect profiling logs"
        )

    csv_write(path / "node_weights.csv", records)
    csv_write(path / "nodes.csv", nodes)

    # W1E and W2E represent communication volume and intensity.
    csv_write(path / "edge_weights.csv", [
        dict(**e, W1E=e["bytes"], W2E=e["exchanges"])
        for e in edges
    ])

    return cpu, timings, records


def transfer_fn(rows):
    points = sorted(
        (
            int(r["bytes"]),
            float(r["htod_ms"]),
            float(r["dtoh_ms"])
        )
        for r in rows
    )

    def estimate(size, direction):
        col = 1 if direction == "HtoD" else 2

        if size <= points[0][0]:
            return points[0][col]

        for a, b in zip(points, points[1:]):
            if size <= b[0]:
                return (
                    a[col]
                    + (b[col]-a[col])
                    * (size-a[0])/(b[0]-a[0])
                )

        a, b = points[-2:]

        return max(
            b[col],
            b[col] + max(
                0,
                (b[col]-a[col])/(b[0]-a[0])
            )*(size-b[0])
        )

    return estimate


def optimizer(
    nodes, edges, cpu, timings, records,
    transfer, scale, seed=42, steps=2500
):
    names = [n["node"] for n in nodes]
    byname = {n["node"]: n for n in nodes}
    cfgs = list(timings)
    baseline = (16, 256, 4)

    metrics = {
        (
            r["node"],
            (r["tile"], r["threads_1d"], r["unroll"])
        ): r
        for r in records
    }

    incoming = {n: [] for n in names}

    for e in edges:
        incoming[e["destination"]].append(e)

    norm = max(sum(cpu.values()), 1e-9)

    weight_load = sum(
        r["W1N"]
        for r in records
        if (r["tile"], r["threads_1d"], r["unroll"]) == baseline
    )

    def cost(state):
        # Estimate execution with one CPU and one GPU queue.
        end = {}
        ready = {"CPU": 0., "GPU": 0.}
        copies = {}

        crossing = 0.
        interactions = 0
        suitability = 0.
        execution = 0.

        for n, (dev, cfg) in zip(names, state):
            start = ready[dev]

            for e in incoming[n]:
                src = e["source"]
                size = e["bytes"]

                if src in end:
                    srcdev, done = end[src]
                else:
                    srcdev = "CPU"
                    done = 0.

                    # Parameters persist where SGD updates them.
                    if src.startswith(("weights_", "biases_")):
                        srcdev = state[names.index("sgd_" + src)][0]

                start = max(start, done)

                if srcdev != dev:
                    key = (src, dev)

                    if key not in copies:
                        dt = scale * transfer(
                            size,
                            "HtoD" if dev == "GPU" else "DtoH"
                        )

                        crossing += dt
                        interactions += 1

                        t = max(
                            start, ready["CPU"], ready["GPU"]
                        ) + dt

                        ready["CPU"] = ready["GPU"] = t
                        copies[key] = t

                    start = max(start, copies[key])

            # All gradients are calculated before SGD.
            if n.startswith("sgd_"):
                start = max(
                    start,
                    max(
                        (
                            end[x][1]
                            for x in names
                            if x in end and not x.startswith("sgd_")
                        ),
                        default=0.
                    )
                )

            r = metrics[n, cfg]

            duration = (
                cpu[n] if dev == "CPU"
                else timings[cfg][n]
            )

            execution += duration

            if dev == "GPU":
                suitability += (
                    r["W2N"]*r["W1N"]/max(weight_load, 1)
                )

            ready[dev] = start + duration
            end[n] = (dev, ready[dev])

        makespan = max(ready.values())

        # Cost function adapted from the reference paper.
        score = (
            makespan/norm
            + .10*crossing/norm
            + .002*interactions/max(len(edges), 1)
            - .002*suitability
        )

        return score, dict(
            estimated_ms=makespan,
            transfer_ms=crossing,
            crossings=interactions,
            serial_compute_ms=execution,
            suitability=suitability
        )

    # Simulated annealing.
    rng = random.Random(seed)

    def initial(dev, cfg):
        return [(dev, cfg) for n in names]

    candidates = [initial("CPU", baseline)] + [
        initial("GPU", c) for c in cfgs
    ]

    current = min(candidates, key=lambda s: cost(s)[0])
    cur = cost(current)[0]

    best = current[:]
    bestval = cur
    trace = []

    for i in range(steps):
        temp = .08*(.0001/.08)**(i/max(steps-1, 1))

        trial = current[:]
        j = rng.randrange(len(names))
        dev, cfg = trial[j]

        # Either change device assignment or GPU parameters.
        if rng.random() < .35:
            trial[j] = (
                "CPU" if dev == "GPU" else "GPU",
                cfg
            )
        else:
            trial[j] = (dev, rng.choice(cfgs))

        val = cost(trial)[0]

        if val < cur or rng.random() < math.exp(
            min(0, (cur-val)/temp)
        ):
            current, cur = trial, val

        if cur < bestval:
            best, bestval = current[:], cur

        if i % 25 == 0 or i == steps-1:
            trace.append(dict(
                iteration=i,
                current=cur,
                best=bestval,
                temperature=temp
            ))

    return names, best, bestval, cost(best)[1], trace


def benchmark(case, args, path, name, extra):
    h1, h2, precision = case
    result = path / f"{name}.csv"

    cmd = [
        BIN,
        "--data", args.data,
        "--h1", h1,
        "--h2", h2,
        "--batch", args.batch,
        "--precision", precision,
        "--epochs", args.epochs,
        "--out", result
    ]

    if args.synthetic:
        cmd += ["--synthetic"]

    if args.limit:
        cmd += ["--limit", args.limit]

    command(cmd + extra, path / f"{name}.log")

    row = read_csv(result)[0]
    print(name, row, flush=True)

    return dict(
        h1=h1,
        h2=h2,
        precision=precision,
        experiment=name,
        **row
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--data", type=Path, default=ROOT/"data")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)

    p.add_argument(
        "--limit", type=int, default=0,
        help="Limit training images; 0 uses 48000"
    )

    p.add_argument(
        "--quick", action="store_true",
        help="One size/precision, 1 epoch, 128 training examples"
    )

    p.add_argument(
        "--synthetic", action="store_true",
        help="Smoke test only, not MNIST evidence"
    )

    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--steps", type=int, default=2500)

    p.add_argument(
        "--output", type=Path,
        default=OUT/time.strftime("%Y%m%d_%H%M%S")
    )

    p.add_argument(
        "--nsight", action="store_true",
        help="Attempt additional Nsight reports if tools are installed"
    )

    args = p.parse_args()
    args.data = args.data.resolve()
    out = args.output.resolve()

    if args.quick:
        args.epochs = 1
        args.limit = args.batch*4

    if min(args.epochs, args.batch, args.steps) < 1:
        p.error("positive epochs, batch and steps required")

    if not args.no_build:
        build()

    out.mkdir(parents=True, exist_ok=True)

    # Query actual hardware specifications.
    hw = json.loads(command([BIN, "--device-query"]))

    (out/"architecture.json").write_text(
        json.dumps(hw, indent=2)
    )

    (out/"run_settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )

    # Query compiled kernel resource requirements.
    (out/"kernel_resources.csv").write_text(
        command([BIN, "--kernel-resources"])
    )

    resources = {
        (
            r["precision"],
            r["kind"],
            int(r["tile"]),
            int(r["unroll"]),
            int(r["threads"])
        ): r
        for r in read_csv(out/"kernel_resources.csv")
    }

    # Measure actual communication costs.
    (out/"communication.csv").write_text(
        command([BIN, "--copy-bench"])
    )

    transfer = transfer_fn(
        read_csv(out/"communication.csv")
    )

    # Optional Nsight profiling.
    if args.nsight:
        extra = [
            str(BIN), "--synthetic",
            "--epochs", "1", "--limit", "128"
        ]

        for tool, opts in [
            (
                "nsys",
                [
                    "profile", "--stats=true",
                    "--force-overwrite=true",
                    "-o", str(out/"nsys")
                ]
            ),
            (
                "ncu",
                ["--set", "basic", "--launch-count", "31", "--csv"]
            )
        ]:
            if shutil.which(tool):
                try:
                    command(
                        [tool]+opts+extra,
                        out/f"{tool}.log"
                    )
                except subprocess.CalledProcessError:
                    print(
                        f"{tool} failed; see log "
                        "(permissions/tool support may be required)",
                        flush=True
                    )
            else:
                print(f"{tool} not installed", flush=True)

    # Matrix size and precision experiments.
    cases = (
        [(128, 64, "FP32")]
        if args.quick
        else [
            (a, b, p)
            for a, b in [(64,32), (128,64), (256,128)]
            for p in ("FP32", "FP16")
        ]
    )

    summary = []

    for case in cases:
        h1, h2, precision = case
        print("\nCase:", case, flush=True)

        path = out/f"{h1}_{h2}_{precision}"

        nodes, edges = graph(
            h1, h2, args.batch,
            4 if precision == "FP32" else 2
        )

        assert len(nodes) == 31

        cpu, timings, records = profile(
            case, args, hw, nodes, edges, path, resources
        )

        # CPU and original-style GPU reference configurations.
        if not args.profile_only:
            for name, extra in [
                ("cpu", ["--device", "CPU"]),
                (
                    "gpu_reference",
                    ["--tile", "16", "--threads", "256", "--unroll", "4"]
                )
            ]:
                summary.append(
                    benchmark(case, args, path, name, extra)
                )

                csv_write(out/"summary.csv", summary)

        # Simulated annealing and communication sensitivity.
        for scale in ([1.] if args.quick else [.75, 1., 1.25]):
            names, best, score, parts, trace = optimizer(
                nodes, edges, cpu, timings, records,
                transfer, scale, steps=args.steps
            )

            tag = f"sa_{scale:.2f}"
            plan = path/f"{tag}.txt"

            plan.write_text("".join(
                f"{n} {d} {c[0]} {c[1]} {c[2]}\n"
                for n, (d, c) in zip(names, best)
            ))

            (path/f"{tag}.json").write_text(
                json.dumps(dict(
                    cost=score,
                    transfer_scale=scale,
                    **parts,
                    operations={
                        n: dict(
                            device=d,
                            tile=c[0],
                            threads=c[1],
                            unroll=c[2]
                        )
                        for n, (d, c) in zip(names, best)
                    }
                ), indent=2)
            )

            csv_write(
                path/f"{tag}_convergence.csv",
                trace
            )

            if not args.profile_only:
                summary.append(
                    benchmark(
                        case, args, path, tag,
                        ["--plan", plan]
                    )
                )

                csv_write(out/"summary.csv", summary)

        # Launch geometry sensitivity: -25% and +25%.
        if not args.quick and not args.profile_only:
            base = json.loads(
                (path/"sa_1.00.json").read_text()
            )["operations"]

            for factor in (.75, 1.25):
                tag = f"launch_{factor:.2f}"
                options = {}

                for name, v in base.items():
                    node = next(
                        n for n in nodes if n["node"] == name
                    )

                    tiles = [
                        t for t in (6,8,10,12,16,20,24,32)
                        if t*t <= hw["max_threads_per_block"]
                    ]

                    tile = min(
                        tiles,
                        key=lambda t: abs(t-v["tile"]*factor)
                    )

                    threads = max(
                        1,
                        min(
                            hw["max_threads_per_block"],
                            round(v["threads"]*factor)
                        )
                    )

                    if node["operation"] not in (
                        "matmul", "bias", "transpose"
                    ):
                        tile = v["tile"]
                    else:
                        threads = v["threads"]

                    if v["device"] == "CPU":
                        tile, threads = v["tile"], v["threads"]

                    cfg = (tile, threads, v["unroll"])

                    if (
                        v["device"] == "GPU"
                        and not geometry(
                            node, cfg, hw,
                            4 if precision == "FP32" else 2,
                            resources
                        )["feasible"]
                    ):
                        tile, threads = v["tile"], v["threads"]

                    options[name] = dict(
                        device=v["device"],
                        tile=tile,
                        threads=threads,
                        unroll=v["unroll"]
                    )

                plan = path/f"{tag}.txt"

                plan.write_text("".join(
                    f"{n} {v['device']} {v['tile']} "
                    f"{v['threads']} {v['unroll']}\n"
                    for n, v in options.items()
                ))

                (path/f"{tag}.json").write_text(
                    json.dumps(options, indent=2)
                )

                try:
                    summary.append(
                        benchmark(
                            case, args, path, tag,
                            ["--plan", plan]
                        )
                    )

                    csv_write(out/"summary.csv", summary)

                except subprocess.CalledProcessError:
                    print(
                        f"{tag} failed on target; see log",
                        flush=True
                    )

    print("Results:", out)


if __name__ == "__main__":
    main()
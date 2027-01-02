"""Tier 2's parts that need no GPU: the benchmark client against a fake streaming server,
its arithmetic, the layouts' flags, reading the server's log, and splitting a traced decode
step into dispatch, combine, other communication and compute, on made-up kernels and on a
tiny made-up Nsight Systems export."""

import asyncio
import json
import sqlite3

import pytest

pytestmark = pytest.mark.cpu


# The layouts and the commands


def test_layouts_are_tensor_then_expert_parallel(parallel):
    assert parallel.layouts(8) == {
        "tp8": ["--tensor-parallel-size", "8"],
        "tp8-ep": ["--tensor-parallel-size", "8", "--enable-expert-parallel"],
        "dp8-ep": ["--data-parallel-size", "8", "--enable-expert-parallel"],
        "tp4": ["--tensor-parallel-size", "4"],
        "tp4-ep": ["--tensor-parallel-size", "4", "--enable-expert-parallel"],
    }


def test_minimax_fits_the_node_with_room_for_the_kv_cache(parallel):
    # 230.1 GB of safetensors on the Hub at this commit; an H100 has 79.6 GiB.
    weights_per_gpu = 230_144_474_078 / 8 / 2**30
    assert weights_per_gpu < 0.9 * 79.6 / 2
    m = parallel.MINIMAX
    assert (m.layers, m.experts, m.top_k, m.hidden) == (62, 256, 8, 3072)
    assert m.token_range[1] <= 200_000  # MiniMax's special tokens start at 200,000


def test_server_command_pins_the_model_and_turns_on_cuda_profiling(parallel):
    cmd = parallel.server_command(parallel.MINIMAX, ["--tensor-parallel-size", "8"], 8123)
    assert cmd[:3] == ["vllm", "serve", "MiniMaxAI/MiniMax-M2.7"]
    assert cmd[cmd.index("--revision") + 1] == parallel.MINIMAX.revision
    assert json.loads(cmd[cmd.index("--profiler-config") + 1]) == {"profiler": "cuda"}
    assert "--no-enable-prefix-caching" in cmd and cmd[-2:] == ["--tensor-parallel-size", "8"]


def test_nsys_waits_for_the_profiler_and_follows_the_workers(parallel):
    cmd = parallel.nsys_command("nsys", "out/tp8")
    opts = dict(zip(cmd[2::2], cmd[3::2], strict=False))
    assert opts["--capture-range"] == "cudaProfilerApi"
    assert opts["--trace-fork-before-exec"] == "true"
    assert opts["--cuda-graph-trace"] == "node"


def test_request_asks_for_exactly_the_tokens_greedy_and_counted(parallel):
    body = parallel.completion_body(parallel.MINIMAX, [1, 2, 3], 256)
    assert body["max_tokens"] == body["min_tokens"] == 256
    assert body["ignore_eos"] and body["temperature"] == 0.0
    assert body["stream"] and body["stream_options"] == {"include_usage": True}


def test_random_prompts_repeat_with_the_seed_and_avoid_special_tokens(parallel):
    a = parallel.random_prompts(4, 128, (100, 150_000), seed=3)
    assert a == parallel.random_prompts(4, 128, (100, 150_000), seed=3)
    assert all(len(p) == 128 and 100 <= min(p) and max(p) < 150_000 for p in a)


# The benchmark client, against a fake vLLM server on localhost


async def fake_server(tokens: int, delay: float, split_events: bool):
    """A server that answers /v1/completions like vLLM's: a chunked stream of server-sent
    events, one per token `delay` seconds apart, then the usage and [DONE]. With
    split_events, each event is cut across two chunks, which a client must put back
    together."""
    seen = []

    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = int(
            next(
                line.split(b":")[1]
                for line in head.split(b"\r\n")
                if line.lower().startswith(b"content-length")
            )
        )
        body = json.loads(await reader.readexactly(length)) if length else None
        path = head.split(b" ")[1].decode()
        seen.append((path, body))
        if path != "/v1/completions":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n")
        writer.write(b"Transfer-Encoding: chunked\r\n\r\n")

        def chunk(data: bytes):
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

        for i in range(tokens):
            await asyncio.sleep(delay)
            event = b"data: " + json.dumps({"choices": [{"text": f"t{i}"}]}).encode() + b"\n\n"
            if split_events:
                chunk(event[:9])
                await writer.drain()
                chunk(event[9:])
            else:
                chunk(event)
            await writer.drain()
        usage = {"choices": [], "usage": {"completion_tokens": tokens, "prompt_tokens": 3}}
        chunk(b"data: " + json.dumps(usage).encode() + b"\n\n")
        chunk(b"data: [DONE]\n\n")
        chunk(b"")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], seen


@pytest.mark.parametrize("split_events", [False, True])
def test_client_times_a_stream_and_reads_the_token_count(parallel, split_events):
    async def go():
        server, port, seen = await fake_server(tokens=6, delay=0.02, split_events=split_events)
        async with server:
            body = parallel.completion_body(parallel.OLMOE, [5, 6, 7], 6)
            return await parallel.stream_completion("127.0.0.1", port, body), seen

    r, seen = asyncio.run(go())
    assert seen[0][0] == "/v1/completions" and seen[0][1]["prompt"] == [5, 6, 7]
    assert r["tokens"] == 6 and r["pieces"] == 6
    assert r["t_sent"] <= r["t_first"] <= r["t_last"]
    # five gaps of about 20 ms between the first and the last token
    assert 0.08 < r["t_last"] - r["t_first"] < 0.5


def test_a_batch_goes_in_at_once_and_the_hook_runs_when_all_are_decoding(parallel):
    async def go():
        server, port, seen = await fake_server(tokens=10, delay=0.02, split_events=False)
        called = []

        async def hook():
            called.append(len(seen))
            status, data = await parallel.request("127.0.0.1", port, "POST", "/start_profile", {})
            assert (status, data) == (200, b"ok")

        async with server:
            bodies = [parallel.completion_body(parallel.OLMOE, [i], 10) for i in range(8)]
            records, wall = await parallel.run_batch("127.0.0.1", port, bodies, hook)
        return records, wall, called, seen

    records, wall, called, seen = asyncio.run(go())
    assert len(records) == 8 and all(r["tokens"] == 10 for r in records)
    assert called == [8]  # after all 8 requests arrived, before any finished
    assert seen[-1][0] == "/start_profile"
    # concurrent: the batch takes about as long as one request, not eight
    assert wall < 8 * 10 * 0.02
    s = parallel.summarize_batch(records, wall)
    assert s["tokens_per_s"] == pytest.approx(80 / wall)
    assert 0.015 < s["tpot_s"] < 0.06


def test_summarize_batch_arithmetic(parallel):
    records = [
        {"t_sent": 0.0, "t_first": 0.1, "t_last": 0.1 + 9 * 0.02, "tokens": 10, "pieces": 10},
        {"t_sent": 0.0, "t_first": 0.2, "t_last": 0.2 + 9 * 0.03, "tokens": 10, "pieces": 10},
        {"t_sent": 0.0, "t_first": 0.3, "t_last": 0.3 + 9 * 0.04, "tokens": 10, "pieces": 5},
    ]
    s = parallel.summarize_batch(records, wall_s=1.5)
    assert s["tokens_per_s"] == pytest.approx(20)
    assert s["tpot_s"] == pytest.approx(0.03)
    assert s["tpot_max_s"] == pytest.approx(0.04)
    assert s["ttft_s"] == pytest.approx(0.2) and s["ttft_max_s"] == pytest.approx(0.3)


def test_cost_per_million(parallel):
    # 1,000 tokens/s for an hour is 3.6 M tokens; $52.70 / 3.6 = $14.64 per million
    assert parallel.cost_per_million(1000, 52.70) == pytest.approx(14.639, abs=1e-3)


# The server's log

LOG = "\n".join(
    [
        "(EngineCore_DP0 pid=101) INFO 01-01 10:00:00 [kv_cache_utils.py:1234] "
        "GPU KV cache size: 1,234,567 tokens",
        "(EngineCore_DP1 pid=102) INFO 01-01 10:00:00 [kv_cache_utils.py:1234] "
        "GPU KV cache size: 180,224 tokens",
        "(Worker pid=7) INFO 01-01 10:00:00 [fp8.py:12] Using TRITON Fp8 MoE backend out of "
        "potential backends: ['DEEPGEMM', 'TRITON']",
        "(Worker pid=7) INFO 01-01 10:00:01 [weight_utils.py:9] Loading weights from "
        "/home/someone/.cache/huggingface/hub/models--x",
        "(Worker pid=7) INFO 01-01 10:00:02 [parallel.py:9] Using all2all backend "
        "allgather_reducescatter",
        "(APIServer pid=5) INFO 01-01 10:00:03 [utils.py:1] non-default args: "
        "{'enable_expert_parallel': True}",
        "DeepGEMM warmup:   1%|          | 8/1524 [00:12<34:36,  1.37s/it]",
        "(Worker_TP0_EP0 pid=3) INFO 01-02 04:14:00 [utils.py:486]   moe       |    62 | "
        "FlashInferExperts [w=float8_e4m3fn, a=float8_e4m3fn] | model.layers.[0-61].experts",
    ]
)


def test_kv_cache_sizes_are_read_from_every_engine(parallel):
    assert parallel.kv_cache_tokens(LOG) == [1_234_567, 180_224]


def test_startup_lines_keep_the_first_ranks_memory_lines_without_paths(parallel):
    log = "\n".join(
        [
            "(Worker_TP0 pid=1) INFO 01-02 04:02:16 [default_loader.py:581] Loading weights "
            "took 17.35 seconds",
            "(Worker_TP1 pid=2) INFO 01-02 04:02:16 [default_loader.py:581] Loading weights "
            "took 17.40 seconds",
            "(Worker_DP0_EP0 pid=3) INFO 01-02 04:36:32 [gpu_worker.py:905] Available KV "
            "cache memory: 39.07 GiB",
            "Capturing CUDA graphs:  96%|##| 49/51 [00:21<00:01](Worker_TP0 pid=1) INFO "
            "[model_runner.py:1295] Graph capturing finished in 20 secs, took 0.78 GiB",
            "(EngineCore pid=4) INFO [core.py:433] init engine took 506.58 s, cache in "
            "/home/someone/.cache/vllm",
        ]
    )
    lines = parallel.startup_lines(log)
    assert len(lines) == 4 and not any("TP1" in x or "/home/" in x for x in lines)
    assert lines[2].startswith("(Worker_TP0 pid=1)")


def test_notable_log_lines_keep_the_moe_choices_without_paths(parallel):
    lines = parallel.notable_lines(LOG)
    assert any("TRITON Fp8 MoE backend" in x for x in lines)
    assert any("allgather_reducescatter" in x for x in lines)
    assert any("FlashInferExperts" in x for x in lines)
    assert not any("/home/" in x for x in lines)
    assert not any("non-default args" in x or "warmup:" in x for x in lines)


# Which kernels are communication, and their roles

ATTN = "flash::FlashAttnFwdSm90<...>"
OPROJ = "nvjet_sm90_tst_64x8_64x12_2x1_v_bz_TNT"
TOPK = "topkGating<float, 8>"
EXPERT = "fused_moe_kernel"
MOESUM = "moe_sum_vec_kernel<__nv_bfloat16, 8>"
ALLREDUCE = "void vllm::cross_device_reduce_1stage<__nv_bfloat16, 8>(...)"
GATHER = "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
BCAST = "ncclDevKernel_Broadcast_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
RS = "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
REDUCE = "ncclDevKernel_Reduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
GENERIC = "ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)"
NORM = "triton_red_fused_add_rms_norm_0"


def test_comm_kind_from_names(parallel):
    assert parallel.comm_kind(ALLREDUCE) == "all_reduce"
    assert parallel.comm_kind("ncclDevKernel_AllReduce_Sum_bf16_RING_LL") == "all_reduce"
    assert parallel.comm_kind("allreduce_fusion_kernel_oneshot_lamport<bf16>") == "all_reduce"
    assert parallel.comm_kind(GATHER) == parallel.comm_kind(BCAST) == "gather"
    assert parallel.comm_kind(RS) == parallel.comm_kind(REDUCE) == "reduce_scatter"
    assert parallel.comm_kind(GENERIC) == "other_comm"
    for compute in (ATTN, OPROJ, TOPK, EXPERT, MOESUM, NORM, "moe_combine_kernel"):
        assert parallel.comm_kind(compute) is None


def test_roles_under_tensor_parallelism(parallel):
    # one layer: attention, o_proj, its all-reduce; router, experts, the experts' all-reduce
    layer = [ATTN, OPROJ, ALLREDUCE, NORM, OPROJ, TOPK, EXPERT, EXPERT, MOESUM, ALLREDUCE, NORM]
    got = parallel.roles(layer * 2, all2all=False)
    comm = [(n, r) for n, r in zip(layer * 2, got, strict=True) if r != "compute"]
    assert [r for _, r in comm] == ["other_comm", "combine"] * 2


def test_minimax_qk_norm_all_reduce_belongs_to_attention(parallel):
    qk = "void vllm::tensorrt_llm::minimax_reduce_qk_rms_kernel_lamport_float4<bf16, 8>"
    fused = "void flashinfer::trtllm_mnnvl_allreduce::twoshotAllreduceKernel<8, bf16>"
    layer = [OPROJ, qk, ATTN, OPROJ, fused, TOPK, EXPERT, MOESUM, fused]
    got = parallel.roles(layer * 2, all2all=False)
    assert [r for r in got if r != "compute"] == ["other_comm", "other_comm", "combine"] * 2


def test_roles_under_data_parallel_expert_parallelism(parallel):
    layer = [ATTN, OPROJ, NORM, OPROJ, TOPK, GATHER, EXPERT, EXPERT, MOESUM, RS, NORM]
    got = parallel.roles(layer, all2all=True)
    assert got[5] == "dispatch" and got[9] == "combine"
    assert got.count("compute") == len(layer) - 2
    # vLLM's all_gatherv and reduce_scatterv with uneven sizes run NCCL broadcasts and
    # reduces; a kernel whose name gives no collective is placed by position
    assert parallel.roles([ATTN, BCAST, EXPERT, REDUCE], all2all=True)[1::2] == [
        "dispatch",
        "combine",
    ]
    assert parallel.roles([ATTN, GENERIC, EXPERT, GENERIC], all2all=True)[1::2] == [
        "dispatch",
        "combine",
    ]
    # an all-reduce under dp-ep is bookkeeping, not the MoE's
    assert parallel.roles([EXPERT, ALLREDUCE], all2all=True)[1] == "other_comm"


def test_stream_order_charges_each_kernel_from_the_end_of_the_one_before(parallel):
    assert parallel.stream_order([(0, 10), (10, 15)]) == [10, 5]
    # a gap stays uncharged
    assert parallel.stream_order([(0, 10), (12, 15)]) == [10, 3]
    # launched early (PDL) at 4, waits for the kernel before it to end at 10: charged 10-15
    assert parallel.stream_order([(0, 10), (4, 15)]) == [10, 5]
    # an all-reduce that starts at 10 and lingers to 30 while the next kernel (PDL) starts
    # at 12 and ends at 35: the all-reduce is charged 20, the next kernel only 5
    assert parallel.stream_order([(0, 10), (10, 30), (12, 35)]) == [10, 20, 5]
    # the charges never overlap: with the gaps they add up to the span
    spans = [(0, 10), (4, 15), (15, 18), (20, 30), (22, 24)]
    assert parallel.stream_order(spans) == [10, 5, 3, 8, 2]
    assert sum(parallel.stream_order(spans)) == 28  # 0-18 and 20-30
    assert parallel.stream_order([]) == []


def test_a_steps_first_all_reduce_is_not_the_last_steps_combine(parallel):
    # tensor parallelism: the embedding's all-reduce opens each step, right after the last
    # layer's experts of the step before
    step = [ALLREDUCE, ATTN, OPROJ, ALLREDUCE, EXPERT, ALLREDUCE]
    kernels = [(10 * i, 10 * i + 5, n) for i, n in enumerate(step * 3)]
    g = parallel.gpu_steps(kernels, [0, 60, 120, 180], all2all=False)
    assert g["kernels"][(ALLREDUCE, "combine")]["calls"] == pytest.approx(1)
    assert g["kernels"][(ALLREDUCE, "other_comm")]["calls"] == pytest.approx(2)


def test_gpu_steps_split_a_step_into_roles_and_idle_time(parallel):
    # Two identical steps of 100 ns each: attention 0-20, all-gather 20-30, experts 30-60,
    # reduce-scatter 60-75, idle 75-100.
    def step(t0):
        return [
            (t0, t0 + 20, ATTN),
            (t0 + 20, t0 + 30, GATHER),
            (t0 + 30, t0 + 60, EXPERT),
            (t0 + 60, t0 + 75, RS),
        ]

    kernels = step(0) + step(100) + step(200)
    g = parallel.gpu_steps(kernels, [0, 100, 200], all2all=True)
    assert g["steps"] == 2
    assert g["span_us"] == pytest.approx(0.1)
    assert g["us"]["dispatch"] == pytest.approx(0.010)
    assert g["us"]["combine"] == pytest.approx(0.015)
    assert g["us"]["compute"] == pytest.approx(0.050)
    assert g["idle_us"] == pytest.approx(0.025)
    assert g["stream_us"] == pytest.approx(g["us"])  # nothing overlaps here
    s = parallel.shares(g)
    assert s["communication"] == s["stream_communication"] == pytest.approx(0.25)
    assert s["dispatch"] + s["combine"] + s["other_comm"] + s["compute"] + s["idle"] == (
        pytest.approx(1.0)
    )
    assert g["kernels"][(GATHER, "dispatch")] == {"us": pytest.approx(0.01), "calls": 1}


def test_an_early_launched_kernel_waiting_for_a_combine_is_not_compute(parallel):
    # tensor parallelism, one stream: the combine runs 40-70; the next kernel is launched
    # early (PDL) at 45 and can only finish after it, at 80
    kernels = [(0, 20, ATTN), (20, 40, EXPERT), (40, 70, ALLREDUCE), (45, 80, OPROJ)]
    kernels += [(100 + s, 100 + e, n) for s, e, n in kernels]
    g = parallel.gpu_steps(kernels, [0, 100, 200], all2all=False)
    assert g["us"]["combine"] == pytest.approx(0.030)
    assert g["stream_us"]["combine"] == pytest.approx(0.030)
    assert g["stream_us"]["compute"] == pytest.approx(0.050)  # 0-40, then 70-80
    assert g["us"]["compute"] == pytest.approx(0.075)  # start to end counts 45-70 too
    assert g["idle_us"] == pytest.approx(0.020)
    assert sum(g["stream_us"].values()) + g["idle_us"] == pytest.approx(g["span_us"])


KERNEL_INSERT = (
    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
    "(start, end, deviceId, correlationId, globalPid, shortName, demangledName) VALUES "
)


def make_export(path):
    """A tiny SQLite file with the tables and columns of an nsys export that read_trace
    uses: two GPUs, each with its own worker thread, three NVTX step ranges per thread, and
    kernels launched one per step directly and one through a CUDA graph."""
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT,
            correlationId INT, globalPid INT, shortName INT, demangledName INT,
            streamId INT DEFAULT 7);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, globalTid INT,
            correlationId INT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, globalTid INT, text TEXT, textId INT,
            eventType INT);
        """
    )
    names = {1: "fused_moe_kernel", 2: GATHER, 3: "cudaGraphLaunch"}
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", names.items())
    # Each GPU has its own worker process (nsys ids: globalPid = pid << 24, and a thread's
    # globalTid = globalPid + its thread id), and each process counts its correlation ids
    # from 1, so the same id appears on both GPUs.
    for device, pid in ((0, 1000), (1, 2000)):
        gpid = pid << 24
        tid = gpid + 7
        for i in range(3):
            t0 = 1_000_000 * i + device * 10
            con.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, NULL, 59)",
                (t0, t0 + 50_000, tid, "execute_context_0(0)_generation_4(4)"),
            )
            cid = i + 1
            con.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)",
                (t0 + 100, t0 + 200, tid, cid),
            )
            # a CUDA graph: two kernels with the graph launch's correlation id
            con.execute(
                KERNEL_INSERT + "(?,?,?,?,?,1,1)",
                (t0 + 5_000, t0 + 400_000, device, cid, gpid),
            )
            con.execute(
                KERNEL_INSERT + "(?,?,?,?,?,2,2)",
                (t0 + 400_000, t0 + 500_000, device, cid, gpid),
            )
    # a kernel launched outside any step range (sampling, say) belongs to no step
    tid0 = (1000 << 24) + 7
    con.execute(f"INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (60000, 60100, {tid0}, 99)")
    con.execute(KERNEL_INSERT + f"(600000, 610000, 0, 99, {1000 << 24}, 1, 1)")
    con.commit()
    con.close()


def test_read_trace_finds_each_gpus_steps_through_the_launch_calls(parallel, tmp_path):
    path = tmp_path / "trace.sqlite"
    make_export(path)
    trace = parallel.read_trace(path)
    assert sorted(trace) == [0, 1]
    assert trace[0]["step_starts"] == [5_000, 1_005_000, 2_005_000]
    assert trace[1]["step_starts"] == [5_010, 1_005_010, 2_005_010]
    assert trace[0]["step_names"] == [(0, 0, 4, 4)] * 3
    assert trace[0]["streams"] == trace[1]["streams"] == 1
    # every kernel once, though each correlation id exists in both processes
    assert len(trace[0]["kernels"]) == 7 and len(trace[1]["kernels"]) == 6
    g = parallel.gpu_steps(trace[0]["kernels"], trace[0]["step_starts"], all2all=True)
    assert g["steps"] == 2 and g["span_us"] == pytest.approx(1000)
    assert g["us"]["dispatch"] == pytest.approx(100)
    assert g["us"]["compute"] == pytest.approx(395 + 5)  # the sampling kernel counts once


def test_a_re_analysis_keeps_the_environment_the_numbers_were_measured_in(tmp_path):
    import importlib

    from conftest import CODE

    tier2 = importlib.import_module(f"{CODE}.tier2")
    path = tmp_path / "layout.json"
    measured = {
        "result": {"x": 1},
        "environment": {"date": "then", "hardware": "8 H100s"},
        "analysis_environment": {"date": "an older analysis"},
        "environment_note": "a note",
    }
    path.write_text(json.dumps(measured))
    tier2.write_keeping_environment(path, {"x": 2}, json.loads(path.read_text()))
    record = json.loads(path.read_text())
    assert record["result"] == {"x": 2}
    assert record["environment"] == measured["environment"]
    assert record["analysis_environment"]["date"] not in ("then", "an older analysis")
    assert record["environment_note"] == "a note"

# Same as solution/playbook_figures.py: nothing to write in this file.
"""Numbers from the Ultra-Scale Playbook's memory charts, to check step 1 against.

The playbook (https://huggingface.co/spaces/nanotron/ultrascale-playbook) draws its
memory charts with Plotly, and each chart's HTML file holds the numbers it plots. I
copied the bar heights from four of them at Space commit c93890d. Their unit is GiB
(2^30 bytes), though the charts label it "GB".

All four charts assume a micro-batch of one sequence and selective recomputation, and
their "optimizer states" bar is 8 bytes per parameter: the two FP32 AdamW moments, but
no FP32 master copy of the weights. So their static memory is 12 bytes per parameter,
while the playbook's text, and the course, count 16. Step 1 compares like with like.
"""

SOURCE = (
    "https://huggingface.co/spaces/nanotron/ultrascale-playbook/tree/"
    "c93890dd4b22356ee18ed9b863e6f2d0909729bc/src/fragments"
)
SEQS_5 = (1024, 2048, 4096, 8192, 16384)
SEQS_3 = (1024, 4096, 16384)

# Each case: chart file, panel title, model, layout settings, sequence lengths, and the
# bar heights in GiB for weights ("parameters"), gradients, optimizer and activations.
CASES = [
    # "Memory Usage vs Sequence Length for Different Model Sizes", plain DP
    (
        "dp_ourjourney_memoryusage.html",
        "1B model",
        "Llama-3.2-1B",
        {},
        SEQS_5,
        {
            "weights": 2.3017578125,
            "gradients": 2.3017578125,
            "optimizer": 9.20703125,
            "activations": (1.0625, 2.125, 4.25, 8.5, 17.0),
        },
    ),
    (
        "dp_ourjourney_memoryusage.html",
        "8B model",
        "Llama-3.1-8B",
        {},
        SEQS_5,
        {
            "weights": 14.95703125,
            "gradients": 14.95703125,
            "optimizer": 59.828125,
            "activations": (4.25, 8.5, 17.0, 34.0, 68.0),
        },
    ),
    (
        "dp_ourjourney_memoryusage.html",
        "70B model",
        "Llama-3.1-70B",
        {},
        SEQS_5,
        {
            "weights": 131.4140625,
            "gradients": 131.4140625,
            "optimizer": 525.65625,
            "activations": (21.25, 42.5, 85.0, 170.0, 340.0),
        },
    ),
    # "Memory Usage for 8B Model", DP=8 with each ZeRO stage
    (
        "zero3_memoryusage.html",
        "DP=8",
        "Llama-3.1-8B",
        {"dp": 8},
        SEQS_3,
        {"weights": 15.0, "gradients": 15.0, "optimizer": 60.0, "activations": (4.25, 17.0, 68.0)},
    ),
    (
        "zero3_memoryusage.html",
        "DP=8 Zero-1",
        "Llama-3.1-8B",
        {"dp": 8, "zero": 1},
        SEQS_3,
        {"weights": 15.0, "gradients": 15.0, "optimizer": 7.5, "activations": (4.25, 17.0, 68.0)},
    ),
    (
        "zero3_memoryusage.html",
        "DP=8 Zero-2",
        "Llama-3.1-8B",
        {"dp": 8, "zero": 2},
        SEQS_3,
        {"weights": 15.0, "gradients": 1.875, "optimizer": 7.5, "activations": (4.25, 17.0, 68.0)},
    ),
    (
        "zero3_memoryusage.html",
        "DP=8 Zero-3",
        "Llama-3.1-8B",
        {"dp": 8, "zero": 3},
        SEQS_3,
        {"weights": 1.875, "gradients": 1.875, "optimizer": 7.5, "activations": (4.25, 17.0, 68.0)},
    ),
    # "Memory Usage for 70B Model", tensor parallelism without and with SP
    (
        "tp_memoryusage.html",
        "TP=8",
        "Llama-3.1-70B",
        {"tp": 8},
        SEQS_3,
        {
            "weights": 16.4375,
            "gradients": 16.4375,
            "optimizer": 65.75,
            "activations": (8.125, 32.5, 130.0),
        },
    ),
    (
        "tp_memoryusage.html",
        "TP=16",
        "Llama-3.1-70B",
        {"tp": 16},
        SEQS_3,
        {
            "weights": 8.21875,
            "gradients": 8.21875,
            "optimizer": 32.875,
            "activations": (7.1875, 28.75, 115.0),
        },
    ),
    (
        "tp_sp_memoryusage.html",
        "TP=8 (with SP)",
        "Llama-3.1-70B",
        {"tp": 8, "sp": True},
        SEQS_3,
        {
            "weights": 16.4375,
            "gradients": 16.4375,
            "optimizer": 65.75,
            "activations": (2.65625, 10.625, 42.5),
        },
    ),
    (
        "tp_sp_memoryusage.html",
        "TP=16 (with SP)",
        "Llama-3.1-70B",
        {"tp": 16, "sp": True},
        SEQS_3,
        {
            "weights": 8.21875,
            "gradients": 8.21875,
            "optimizer": 32.875,
            "activations": (1.328125, 5.3125, 21.25),
        },
    ),
]

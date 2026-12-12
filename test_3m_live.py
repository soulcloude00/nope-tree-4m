"""Live 3,000,000-token end-to-end query test against the deployed Modal L40S server."""
import json
import time
import urllib.request

URL = "https://huginc--hssa-4m-server-hssaserver-web.us-east.modal.run/v1/chat/completions"
OUT_FILE = "test_3m_context.txt"

FILLER = (
    "The regional telemetry archive recorded nominal throughput across cluster nodes during scheduled maintenance windows. "
    "Quarterly supply audits confirmed balanced inventory across eastern and western depots with minor seasonal variance. "
    "Infrastructure logs indicated stable network latency and routine checkpoint verification across all storage shards. "
    "Environmental monitoring stations reported steady barometric readings and normal precipitation levels throughout the week. "
)

# 3-file cross-repo calculation buried at 18%, 52%, and 84% of a 3,000,000-token archive
FACT_1 = "\n# file: config_billing.py\nBASE_RATE_BILLING = 37\n"
FACT_2 = "\n# file: calc_billing.py\ndef compute_billing(x):\n    return x * 4 + 19\n"
FACT_3 = "\n# file: endpoint_billing.py\ndef run_billing():\n    return compute_billing(BASE_RATE_BILLING)\n"

QUESTION = "\n\nAcross the files above, what integer value does run_billing() return?"

# ~63 tokens per FILLER block -> 47,600 blocks ≈ 3,000,000 tokens
N = 47600
p1 = int(N * 0.18)
p2 = int(N * 0.52)
p3 = int(N * 0.84)


def main():
    doc = (
        FILLER * p1
        + FACT_1
        + FILLER * (p2 - p1)
        + FACT_2
        + FILLER * (p3 - p2)
        + FACT_3
        + FILLER * (N - p3)
    )

    with open(OUT_FILE, "w") as f:
        f.write(doc)
    print(f"Wrote 3M-token test file to {OUT_FILE} ({len(doc) / 1e6:.2f} MB)", flush=True)

    payload = json.dumps(
        {
            "model": "qwen35-4b-hssa-4m",
            "messages": [{"role": "user", "content": doc + QUESTION}],
            "max_tokens": 96,
        }
    ).encode("utf-8")

    print(f"Sending {len(payload) / 1e6:.2f} MB (~3M tokens) to {URL} ...", flush=True)
    t0 = time.perf_counter()
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0

    print(f"\n=== LIVE 3M-TOKEN L40S RESPONSE (wall={dt:.1f}s) ===")
    print(f"Prompt tokens: {data['usage']['prompt_tokens']:,}")
    print(f"Output tokens: {data['usage']['completion_tokens']}")
    print(f"Server metrics: {data.get('hssa_metrics')}")
    print("\nAnswer:")
    print(data["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()

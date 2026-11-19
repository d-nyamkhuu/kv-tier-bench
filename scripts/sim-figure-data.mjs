// Prints the numbers behind the two simulator figures as JSON, computed with the simulator's own catalog and math
// (web/js/catalog.js, web/js/physics.js). scripts/sim-figures.py runs it and draws the charts.
//
//   node scripts/sim-figure-data.mjs

import { MODELS } from "../web/js/catalog.js";
import { kvBytesPerToken, resolveModelPrecision, theoreticalReadTimeS, theoreticalRecomputeS } from "../web/js/physics.js";

const CONTEXT = 131072;

// KV cache of one 128K-token request, per model. BF16 where the model supports it, otherwise its native precision.
const models = Object.values(MODELS)
  .filter((m) => m.maxContext >= CONTEXT)
  .map((m) => {
    const precision = resolveModelPrecision(m, "bf16");
    const perToken = kvBytesPerToken(m, precision);
    return {
      id: m.id,
      name: m.shortName,
      paradigm: m.paradigm,
      precision,
      kibPerToken: perToken / 1024,
      fixedBytes: m.fixedStateBytes ?? 0,
      bytes: perToken * CONTEXT + (m.fixedStateBytes ?? 0),
    };
  });

// Time to bring one Llama-3.1-70B request's KV cache back into GPU memory, on one node with 4× H100.
const model = MODELS["llama-3.1-70b"];
const node = { gpuId: "h100", gpuCount: 4, nvme: { tierId: "nvme-gen5" } };
const lengths = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
const tiers = [
  { key: "ram", label: "Host RAM", topology: { fabricId: "ib-xdr-800g" } },
  { key: "nvme", label: "Local NVMe Gen5", topology: { fabricId: "ib-xdr-800g" } },
  { key: "shared", label: "S3 Express", topology: { fabricId: "ib-xdr-800g", shared: { tierId: "s3-express" } } },
  { key: "peer", label: "Another node over 100GbE", topology: { fabricId: "eth-100g" } },
  { key: "peer", label: "Another node over 10GbE", topology: { fabricId: "eth-10g" } },
];
const bytesAt = (n) => kvBytesPerToken(model, "bf16") * n;
const fetch = {
  model: model.shortName,
  kibPerToken: kvBytesPerToken(model, "bf16") / 1024,
  lengths,
  recompute: lengths.map((n) => theoreticalRecomputeS(n, n, model, "bf16", node)),
  tiers: tiers.map((t) => ({
    label: t.label,
    seconds: lengths.map((n) => theoreticalReadTimeS(t.key, bytesAt(n), node, t.topology).totalS),
  })),
};

console.log(JSON.stringify({ models, fetch }, null, 1));

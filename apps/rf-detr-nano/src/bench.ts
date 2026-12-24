/** Bench: 10 warm-up detect() calls, then 100 timed ones on a fixed GPUTexture. */
import { createRfDetr } from './detector.ts';
import { gpuName, imageTexture, quantile } from './ui.ts';

const WARMUP = 10;
const RUNS = 100;
const out = document.getElementById('out')!;
const say = (s: string) => {
  out.textContent += s + '\n';
};

async function main() {
  say('loading model...');
  const t0 = performance.now();
  const profiling = location.search.includes('profile');
  // ?plaindevice: a device the page made itself, with no optional features,
  // passed in as the shared demo does.
  let device: GPUDevice | undefined;
  if (location.search.includes('plaindevice')) {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    device = await adapter!.requestDevice({
      requiredFeatures: profiling ? ['timestamp-query'] : [],
    });
  }
  const detector = await createRfDetr({
    device,
    profile: profiling,
    precision: location.search.includes('f16') ? 'f16' : 'f32',
    // ?resid32 / ?nowino: the slower, more exact f16 builds.
    half: {
      residualF32: location.search.includes('resid32') ? true : undefined,
      winograd: location.search.includes('nowino') ? false : undefined,
    },
  });
  const loadMs = performance.now() - t0;
  const { texture, width, height } = await imageTexture(detector.device, '/media/cats.jpg');
  say(
    `model load: ${loadMs.toFixed(0)} ms (weights ${detector.loadTimings.weightsMs.toFixed(0)} ms, pipelines ${detector.loadTimings.compileMs.toFixed(0)} ms)`,
  );

  let detections = await detector.detect(texture, width, height);
  for (let i = 1; i < WARMUP; i++) await detector.detect(texture, width, height);
  const times: number[] = [];
  for (let i = 0; i < RUNS; i++) {
    const t = performance.now();
    detections = await detector.detect(texture, width, height);
    times.push(performance.now() - t);
  }
  const sorted = [...times].sort((a, b) => a - b);
  const result = {
    runtime: 'runntime',
    precision: detector.precision,
    medianMs: quantile(sorted, 0.5),
    p90Ms: quantile(sorted, 0.9),
    minMs: sorted[0]!,
    meanMs: times.reduce((a, b) => a + b, 0) / times.length,
    loadMs,
    weightsMs: detector.loadTimings.weightsMs,
    pipelinesMs: detector.loadTimings.compileMs,
    warmup: WARMUP,
    runs: RUNS,
    input: `GPUTexture rgba8unorm ${width}x${height} (cats.jpg)`,
    dispatchesPerFrame: detector.dispatchesPerFrame,
    detections: detections.length,
    gpu: await gpuName(detector.device),
    features: [...detector.device.features].filter((f) => f === 'subgroups' || f === 'shader-f16'),
    userAgent: navigator.userAgent,
  };
  say(
    `detect(): median ${result.medianMs.toFixed(2)} ms, p90 ${result.p90Ms.toFixed(2)} ms, min ${result.minMs.toFixed(2)} ms (${RUNS} runs after ${WARMUP} warm-up)`,
  );
  say(`dispatches per frame: ${result.dispatchesPerFrame}`);
  say(`GPU: ${result.gpu}`);
  say(
    `detections on cats.jpg: ${detections.map((d) => `${d.label} ${(d.score * 100).toFixed(0)}%`).join(', ')}`,
  );
  if (profiling) {
    const prof = await detector.profile();
    (result as Record<string, unknown>).profile = prof;
    say(
      '\nper-kernel GPU ms (one frame, one pass per dispatch):\n' +
        (prof ?? []).map((k) => `  ${k.ms.toFixed(3)}  x${k.count}  ${k.name}`).join('\n'),
    );
  }
  say('\nwindow.__bench = ' + JSON.stringify(result, null, 2));
  (window as unknown as { __bench: unknown }).__bench = result;
}

main().catch((err) => {
  say(`ERROR: ${err?.stack ?? err}`);
  (window as unknown as { __bench: unknown }).__bench = { error: String(err) };
});

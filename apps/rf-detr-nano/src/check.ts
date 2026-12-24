/** Correctness check against the ONNX reference made by py/reference.py. */
import { createRfDetr, postprocess, type Detection } from './detector.ts';
import { imageTexture } from './ui.ts';

const log = document.getElementById('log')!;
const say = (s: string) => {
  log.textContent += s + '\n';
};
const f32 = async (url: string) => new Float32Array(await (await fetch(url)).arrayBuffer());
const maxAbsDiff = (a: Float32Array, b: Float32Array) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
};

/** Queries (of 300) whose logits differ from the reference by more than
 *  `tol` anywhere, and the worst difference over the rest. A proposal that
 *  trades places with a near-tied one in the top-300 selection lands in
 *  another query slot, which shows up here as a couple of queries that are
 *  off while every other one agrees. */
function perQuery(a: Float32Array, b: Float32Array, tol = 0.02) {
  let off = 0;
  let rest = 0;
  for (let q = 0; q < 300; q++) {
    let m = 0;
    for (let c = 0; c < 91; c++) m = Math.max(m, Math.abs(a[q * 91 + c]! - b[q * 91 + c]!));
    if (m > tol) off++;
    else rest = Math.max(rest, m);
  }
  return { queriesOff: off, maxAbsLogitDiffOtherQueries: rest };
}

/** Pairs each reference detection with the best unused one of ours of the
 *  same class and returns the worst box-edge distance in pixels. */
function compare(ours: Detection[], ref: Detection[]) {
  const used = new Set<number>();
  let maxPx = 0;
  let maxScore = 0;
  let matched = 0;
  for (const r of ref) {
    let best = -1;
    let bestD = Infinity;
    ours.forEach((o, i) => {
      if (used.has(i) || o.classId !== r.classId) return;
      const d = Math.max(
        Math.abs(o.x - r.x),
        Math.abs(o.y - r.y),
        Math.abs(o.x + o.width - r.x - r.width),
        Math.abs(o.y + o.height - r.y - r.height),
      );
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    if (best < 0) continue;
    used.add(best);
    matched++;
    maxPx = Math.max(maxPx, bestD);
    maxScore = Math.max(maxScore, Math.abs(ours[best]!.score - r.score));
  }
  return {
    ours: ours.length,
    ref: ref.length,
    matched,
    maxBoxDiffPx: maxPx,
    maxScoreDiff: maxScore,
    pass: ours.length === ref.length && matched === ref.length && maxPx <= 2,
  };
}

async function main() {
  const detector = await createRfDetr({
    precision: location.search.includes('f16') ? 'f16' : 'f32',
    half: {
      residualF32: location.search.includes('resid32') ? true : undefined,
      winograd: location.search.includes('nowino') ? false : undefined,
    },
  });
  const refs = (await (await fetch('/ref/detections.json')).json()) as Record<string, Detection[]>;
  const result: Record<string, unknown> = {};

  // 1) Same pixels in: a lossless 384x384 image, so the resize is the identity.
  const small = await imageTexture(detector.device, '/ref/cats384.png');
  const raw = await detector.detectRaw(small.texture);
  const logitsDiff = maxAbsDiff(raw.logits, await f32('/ref/cats384.logits.f32'));
  const boxesDiff = maxAbsDiff(raw.boxes, await f32('/ref/cats384.boxes.f32'));
  result.precision = detector.precision;
  result.raw = {
    maxAbsLogitDiff: logitsDiff,
    maxAbsBoxDiff: boxesDiff,
    ...perQuery(raw.logits, await f32('/ref/cats384.logits.f32')),
  };
  say(
    `cats384 raw: max |logit diff| = ${logitsDiff.toExponential(3)}, max |box diff| = ${boxesDiff.toExponential(3)} (normalized cxcywh)`,
  );
  result.cats384 = compare(postprocess(raw, 384, 384), refs.cats384!);
  say(`cats384 detections: ${JSON.stringify(result.cats384)}`);

  // 2) Full pipeline on the original files, GPU resize included.
  for (const name of ['cats', 'street']) {
    const img = await imageTexture(detector.device, `/media/${name}.jpg`);
    const out = await detector.detectRaw(img.texture);
    const refLogits = await f32(`/ref/${name}.logits.f32`);
    const dl = maxAbsDiff(out.logits, refLogits);
    const db = maxAbsDiff(out.boxes, await f32(`/ref/${name}.boxes.f32`));
    const cmp = compare(postprocess(out, img.width, img.height), refs[name]!);
    result[name] = {
      maxAbsLogitDiff: dl,
      maxAbsBoxDiff: db,
      ...perQuery(out.logits, refLogits),
      ...cmp,
    };
    say(
      `${name}.jpg: max |logit diff| = ${dl.toExponential(3)}, max |box diff| = ${db.toExponential(3)}; ${JSON.stringify(cmp)}`,
    );
    say(
      postprocess(out, img.width, img.height)
        .map(
          (d) =>
            `   ${d.label} ${d.score.toFixed(3)} [${[d.x, d.y, d.width, d.height].map((v) => v.toFixed(1)).join(', ')}]`,
        )
        .join('\n'),
    );
  }
  const pass =
    (result.cats384 as { pass: boolean }).pass && (result.cats as { pass: boolean }).pass;
  result.pass = pass;
  say(pass ? 'PASS' : 'FAIL');
  (window as unknown as { __check: unknown }).__check = result;
}

main().catch((err) => {
  say(`ERROR: ${err?.stack ?? err}`);
  (window as unknown as { __check: unknown }).__check = { error: String(err) };
});

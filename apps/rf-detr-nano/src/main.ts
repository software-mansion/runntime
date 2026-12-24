/** Demo page: two still images, then video or webcam with detection on
 *  every frame straight from the GPUExternalTexture. */
import { createRfDetr, type Detection, type RfDetrDetector } from './detector.ts';
import { drawDetections, gpuName, imageTexture } from './ui.ts';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $('status');
const video = $<HTMLVideoElement>('video');
const overlay = $<HTMLCanvasElement>('overlay');
const precision = location.search.includes('f16') ? 'f16' : 'f32';

interface DemoState {
  ready: boolean;
  loadMs?: number;
  images: Record<string, { ms: number; detections: Detection[] }>;
  video: {
    frames: number;
    fps: number;
    latencyMs: number;
    detections: Detection[];
    width: number;
    height: number;
  };
  error?: string;
}
const state: DemoState = {
  ready: false,
  images: {},
  video: { frames: 0, fps: 0, latencyMs: 0, detections: [], width: 0, height: 0 },
};
(window as unknown as { __demo: DemoState }).__demo = state;

async function runImage(detector: RfDetrDetector, name: string) {
  const canvas = $<HTMLCanvasElement>(`img-${name}`);
  const { texture, width, height, bitmap } = await imageTexture(
    detector.device,
    `/media/${name}.jpg`,
  );
  const t = performance.now();
  const detections = await detector.detect(texture, width, height);
  const ms = performance.now() - t;
  texture.destroy();
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bitmap, 0, 0);
  drawDetections(ctx, detections);
  $(`cap-${name}`).textContent =
    `${name}.jpg ${width}x${height}: ${detections.length} objects, detect() ${ms.toFixed(1)} ms`;
  state.images[name] = { ms, detections };
}

/** Runs detect() on each new video frame. The frame is imported and handed
 *  to detect() in the same task, as an external texture's lifetime needs. */
function startVideoLoop(detector: RfDetrDetector): () => void {
  const ctx = overlay.getContext('2d')!;
  let running = true;
  let busy = false;
  let last = 0;
  let fps = 0;
  let latency = 0;

  const onFrame = () => {
    if (!running) return;
    schedule();
    if (busy || video.readyState < 2 || video.videoWidth === 0) return;
    busy = true;
    const w = video.videoWidth;
    const h = video.videoHeight;
    const t = performance.now();
    let pending: Promise<Detection[]>;
    try {
      const frame = detector.device.importExternalTexture({ source: video });
      pending = detector.detect(frame, w, h);
    } catch (err) {
      busy = false;
      console.warn('frame skipped:', err);
      return;
    }
    pending.then(
      (detections) => {
        busy = false;
        if (!running) return;
        const now = performance.now();
        const ms = now - t;
        latency = latency === 0 ? ms : latency * 0.9 + ms * 0.1;
        if (last > 0) {
          const inst = 1000 / (now - last);
          fps = fps === 0 ? inst : fps * 0.9 + inst * 0.1;
        }
        last = now;
        if (overlay.width !== w || overlay.height !== h) {
          overlay.width = w;
          overlay.height = h;
        }
        ctx.clearRect(0, 0, w, h);
        drawDetections(ctx, detections);
        $('fps').textContent = fps ? fps.toFixed(1) : '-';
        $('latency').textContent = latency.toFixed(1);
        $('count').textContent = String(detections.length);
        $('vinfo').textContent = `${w}x${h}`;
        state.video = {
          frames: state.video.frames + 1,
          fps,
          latencyMs: latency,
          detections,
          width: w,
          height: h,
        };
      },
      (err) => {
        busy = false;
        console.error(err);
      },
    );
  };
  const schedule = () => {
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(onFrame);
    else requestAnimationFrame(onFrame);
  };
  schedule();
  return () => {
    running = false;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  };
}

async function main() {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
  const t0 = performance.now();
  const detector = await createRfDetr({ precision });
  state.loadMs = performance.now() - t0;
  status.textContent = `model ready in ${state.loadMs.toFixed(0)} ms · ${await gpuName(detector.device)} · ${detector.precision} · ${detector.dispatchesPerFrame} dispatches per frame`;

  await runImage(detector, 'cats');
  await runImage(detector, 'street');

  let stopLoop: (() => void) | undefined;
  let stream: MediaStream | undefined;
  const stop = () => {
    stopLoop?.();
    stopLoop = undefined;
    stream?.getTracks().forEach((t) => t.stop());
    stream = undefined;
    video.pause();
    video.removeAttribute('src');
    video.srcObject = null;
    $<HTMLButtonElement>('stop').disabled = true;
  };
  const play = async () => {
    await video.play();
    state.video.frames = 0;
    stopLoop = startVideoLoop(detector);
    $<HTMLButtonElement>('stop').disabled = false;
  };
  $<HTMLInputElement>('file').addEventListener('change', async (e) => {
    const file = (e.target as HTMLInputElement).files?.[0];
    if (!file) return;
    stop();
    video.src = URL.createObjectURL(file);
    await play();
  });
  const webcam = $<HTMLButtonElement>('webcam');
  webcam.disabled = false;
  webcam.addEventListener('click', async () => {
    stop();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720 },
      audio: false,
    });
    video.srcObject = stream;
    await play();
  });
  $('stop').addEventListener('click', stop);

  // ?video=<url> plays a clip right away; ?webcam starts the camera.
  const params = new URLSearchParams(location.search);
  const clip = params.get('video');
  if (clip) {
    video.src = clip;
    await play();
  } else if (params.has('webcam')) {
    webcam.click();
  }
  state.ready = true;
}

main().catch((err) => {
  console.error(err);
  status.className = 'error';
  status.textContent = `Error: ${err?.message ?? err}`;
  state.error = String(err?.stack ?? err);
});

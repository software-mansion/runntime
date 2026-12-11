import { createHandTracker, type Hand, type HandTracker, type LoadOptions } from 'runntime/zoo';
import { useCallback } from 'react';
import { CameraDemo } from './CameraDemo.tsx';
import { useModel } from './useModel.ts';
import { WeightsGate } from './WeightsGate.tsx';

/** The MediaPipe Hands checkpoint on the Hugging Face Hub, f16 weights. */
const HAND_WEIGHTS =
  'https://huggingface.co/software-mansion/runntime-hands/resolve/main/full/f16/model.safetensors';

/** Two open hands, MediaPipe's `left_hands.jpg` test photo (Apache-2.0).
 *  `BASE_URL` is what the site is served under. */
const SAMPLE_IMAGE = `${import.meta.env.BASE_URL}demos/hands.jpg`;

/** Module scope on purpose: a stable identity, so the loader hook does not
 *  see a new factory on every render. */
const loadTracker = (opts: LoadOptions) => createHandTracker({ modelPath: HAND_WEIGHTS }, opts);

function Skeletons({ tracker }: { tracker: HandTracker }) {
  const track = useCallback((frame: GPUExternalTexture) => tracker.trackHands(frame), [tracker]);

  const reset = useCallback(() => tracker.reset(), [tracker]);

  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, hands: Hand[]) => {
      const scale = Math.max(1, ctx.canvas.width / 640);
      ctx.lineWidth = 2 * scale;
      ctx.lineCap = 'round';
      hands.forEach((hand, i) => {
        const hue = (i * 67) % 360;
        ctx.strokeStyle = `hsl(${hue} 80% 55%)`;
        ctx.fillStyle = `hsl(${hue} 80% 55%)`;
        ctx.beginPath();
        for (const [a, b] of tracker.skeleton) {
          ctx.moveTo(hand.landmarks[a].x, hand.landmarks[a].y);
          ctx.lineTo(hand.landmarks[b].x, hand.landmarks[b].y);
        }
        ctx.stroke();
        for (const mark of Object.values(hand.landmarks)) {
          ctx.beginPath();
          ctx.arc(mark.x, mark.y, 3 * scale, 0, 2 * Math.PI);
          ctx.fill();
        }
      });
    },
    [tracker],
  );

  const stats = useCallback(
    (hands: Hand[]) => `${hands.length} ${hands.length === 1 ? 'hand' : 'hands'} · mediapipe hands`,
    [],
  );

  return <CameraDemo track={track} reset={reset} sample={SAMPLE_IMAGE} draw={draw} stats={stats} />;
}

export function Hands() {
  const { state, start } = useModel(loadTracker);
  return (
    <WeightsGate state={state} onStart={start} note="Fetches MediaPipe Hands, 8 MB.">
      {(tracker) => <Skeletons tracker={tracker} />}
    </WeightsGate>
  );
}

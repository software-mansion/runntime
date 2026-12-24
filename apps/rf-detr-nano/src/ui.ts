/** Page helpers shared by index, bench and check. */
import type { Detection } from './detector.ts';

/** Decodes an image and uploads it as an rgba8unorm texture, pixels as stored
 *  in the file (no color conversion, no premultiply). */
export async function imageTexture(
  device: GPUDevice,
  url: string,
): Promise<{ texture: GPUTexture; width: number; height: number; bitmap: ImageBitmap }> {
  const blob = await (await fetch(url)).blob();
  const bitmap = await createImageBitmap(blob, {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  });
  const texture = device.createTexture({
    size: [bitmap.width, bitmap.height],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [
    bitmap.width,
    bitmap.height,
  ]);
  return { texture, width: bitmap.width, height: bitmap.height, bitmap };
}

const hue = (classId: number) => (classId * 47) % 360;

/** Draws boxes and labels in source pixel coordinates. */
export function drawDetections(ctx: CanvasRenderingContext2D, detections: Detection[]): void {
  // Constant on-screen size, whatever the canvas is scaled to by CSS.
  const shown = ctx.canvas.clientWidth || ctx.canvas.width;
  const scale = ctx.canvas.width / Math.max(shown, 1);
  ctx.lineWidth = 2 * scale;
  ctx.font = `${Math.round(13 * scale)}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = 'top';
  for (const d of detections) {
    const color = `hsl(${hue(d.classId)} 90% 55%)`;
    ctx.strokeStyle = color;
    ctx.strokeRect(d.x, d.y, d.width, d.height);
    const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(text).width + 6 * scale;
    const th = 16 * scale;
    const ty = d.y - th < 0 ? d.y : d.y - th;
    ctx.fillStyle = color;
    ctx.fillRect(d.x, ty, tw, th);
    ctx.fillStyle = '#000';
    ctx.fillText(text, d.x + 3 * scale, ty + 2 * scale);
  }
}

export function quantile(sorted: number[], q: number): number {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

export async function gpuName(device: GPUDevice): Promise<string> {
  const info = (device as GPUDevice & { adapterInfo?: GPUAdapterInfo }).adapterInfo;
  return info
    ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ')
    : 'unknown';
}

"""Offline reference: ONNX (and HF torch) outputs for the test images.
Writes public/ref/*: a 384x384 PNG of cats (lossless, so the browser sees the exact
same pixels), raw ONNX logits/boxes for it, and reference detections for the
original-size images using plain bilinear resize (what the HF processor does)."""
import json, sys
import numpy as np, torch, onnxruntime as ort
from PIL import Image
from huggingface_hub import hf_hub_download, snapshot_download

HF = snapshot_download('Roboflow/rf-detr-nano')
ONNX = hf_hub_download('onnx-community/rfdetr_nano-ONNX', 'onnx/model.onnx')
MEDIA = '../public/media/'
OUT = '../public/ref/'
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
cfg = json.load(open(HF + '/config.json'))
id2label = cfg['id2label']
sess = ort.InferenceSession(ONNX)

def normalize(u8hwc):
    x = u8hwc.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].copy()

def gpu_bilinear(img, size=384):
    """Bilinear, half-pixel centers, clamp to edge, no antialias, on float pixels:
    what a WebGPU linear sampler does and what torch interpolate(antialias=False) does."""
    t = torch.from_numpy(np.asarray(img).astype(np.float32)).permute(2, 0, 1)[None]
    r = torch.nn.functional.interpolate(t, size=(size, size), mode='bilinear', align_corners=False, antialias=False)
    return r[0].permute(1, 2, 0).numpy()

def run(x):
    boxes, logits = sess.run(['pred_boxes', 'logits'], {'pixel_values': x})
    return logits[0], boxes[0]

def detections(logits, boxes, w, h, thr=0.5):
    prob = 1 / (1 + np.exp(-logits.astype(np.float64)))
    flat = prob.reshape(-1)
    top = np.argsort(-flat)[:300]
    out = []
    for i in top:
        if flat[i] < thr: break
        q, c = divmod(int(i), logits.shape[1])
        cx, cy, bw, bh = boxes[q]
        out.append(dict(x=float((cx - bw / 2) * w), y=float((cy - bh / 2) * h), width=float(bw * w), height=float(bh * h),
                        classId=c, label=id2label[str(c)], score=float(flat[i])))
    return out

# 1) exact-input reference: cats resized to 384x384 and stored lossless
cats = Image.open(MEDIA + 'cats.jpg').convert('RGB')
small = cats.resize((384, 384), Image.BILINEAR)
small.save(OUT + 'cats384.png')
x = normalize(np.asarray(small))
logits, boxes = run(x)
logits.astype(np.float32).tofile(OUT + 'cats384.logits.f32')
boxes.astype(np.float32).tofile(OUT + 'cats384.boxes.f32')
x.astype(np.float32).tofile(OUT + 'cats384.input.f32')
ref = {'cats384': detections(logits, boxes, 384, 384)}

# 2) full-size images with bilinear resize
for name in ['cats', 'street']:
    im = Image.open(MEDIA + f'{name}.jpg').convert('RGB')
    r = gpu_bilinear(im)
    xx = ((r / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None].copy()
    lg, bx = run(xx)
    ref[name] = detections(lg, bx, im.width, im.height)
    lg.astype(np.float32).tofile(OUT + f'{name}.logits.f32')
    bx.astype(np.float32).tofile(OUT + f'{name}.boxes.f32')
json.dump(ref, open(OUT + 'detections.json', 'w'), indent=1)
for k, v in ref.items():
    print(k, [(d['label'], round(d['score'], 3), [round(d[a], 1) for a in ('x', 'y', 'width', 'height')]) for d in v])

if '--hf' in sys.argv:
    from transformers import RfDetrForObjectDetection
    m = RfDetrForObjectDetection.from_pretrained(HF).eval()
    with torch.no_grad():
        o = m(pixel_values=torch.from_numpy(x))
    print('HF vs ONNX logits', np.abs(o.logits[0].numpy() - logits).max(), 'boxes', np.abs(o.pred_boxes[0].numpy() - boxes).max())

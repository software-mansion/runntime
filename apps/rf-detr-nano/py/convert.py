"""Converts the official RF-DETR Nano safetensors into the layout src/model.ts loads.
Everything stays f32. Offline folds: layer scale into the following Linear, q/k/v
stacked, the two 1x1 projector convs split per concat input, window order baked in."""
import numpy as np, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

S = hf_hub_download('Roboflow/rf-detr-nano', 'model.safetensors')
sd = load_file(S)
out = {}
BB = 'backbone.0.encoder.encoder.'
G, NW, D = 24, 2, 384          # patch grid, windows per side, backbone width
WS = G // NW                   # 12
T = NW * NW * (WS * WS + 1)    # 580 tokens: 4 x (cls + 144)

# --- patch embedding as a Linear over [c, ky, kx] patches, and the additive table
pw = sd[BB + 'embeddings.patch_embeddings.projection.weight']  # [384,3,16,16]
pb = sd[BB + 'embeddings.patch_embeddings.projection.bias']
out['patch.weight'] = pw.reshape(D, -1)
out['patch.bias'] = pb
pos = sd[BB + 'embeddings.position_embeddings'][0]             # [577,384]
cls = sd[BB + 'embeddings.cls_token'][0, 0]
add = torch.zeros(T, D)
raster_of = np.zeros(T, np.int64) - 1   # token row -> raster patch index, -1 for cls
r = 0
for wy in range(NW):
    for wx in range(NW):
        add[r] = cls + pos[0] - pb      # the patch row is all zeros there, so matmul gives the bias
        r += 1
        for i in range(WS):
            for j in range(WS):
                p = (wy * WS + i) * G + (wx * WS + j)
                add[r] = pos[1 + p]
                raster_of[r] = p
                r += 1
out['embed_add'] = add
token_of = np.zeros(G * G, np.float32)
for t, p in enumerate(raster_of):
    if p >= 0: token_of[p] = t
out['token_of_raster'] = torch.from_numpy(token_of)   # [576] row of the token table per raster patch

# --- backbone layers
for i in range(12):
    L = BB + f'encoder.layer.{i}.'
    A = L + 'attention.attention.'
    o = f'layers.{i}.'
    out[o + 'norm1.weight'] = sd[L + 'norm1.weight']; out[o + 'norm1.bias'] = sd[L + 'norm1.bias']
    out[o + 'qkv.weight'] = torch.cat([sd[A + 'query.weight'], sd[A + 'key.weight'], sd[A + 'value.weight']], 0)
    out[o + 'qkv.bias'] = torch.cat([sd[A + 'query.bias'], sd[A + 'key.bias'], sd[A + 'value.bias']], 0)
    ls1 = sd[L + 'layer_scale1.lambda1']; ls2 = sd[L + 'layer_scale2.lambda1']
    out[o + 'proj.weight'] = sd[L + 'attention.output.dense.weight'] * ls1[:, None]
    out[o + 'proj.bias'] = sd[L + 'attention.output.dense.bias'] * ls1
    out[o + 'norm2.weight'] = sd[L + 'norm2.weight']; out[o + 'norm2.bias'] = sd[L + 'norm2.bias']
    out[o + 'fc1.weight'] = sd[L + 'mlp.fc1.weight']; out[o + 'fc1.bias'] = sd[L + 'mlp.fc1.bias']
    out[o + 'fc2.weight'] = sd[L + 'mlp.fc2.weight'] * ls2[:, None]
    out[o + 'fc2.bias'] = sd[L + 'mlp.fc2.bias'] * ls2
out['backbone_norm.weight'] = sd[BB + 'layernorm.weight']; out['backbone_norm.bias'] = sd[BB + 'layernorm.bias']

# --- projector (C2f). "bn" in the checkpoint is a LayerNorm over channels.
P = 'backbone.0.projector.stages.0.0.'
w1 = sd[P + 'cv1.conv.weight'][:, :, 0, 0]   # [256,1536]
for k in range(4):
    out[f'proj.cv1.{k}.weight'] = w1[:, k * D:(k + 1) * D].contiguous()
out['proj.cv1_norm.weight'] = sd[P + 'cv1.bn.weight']; out['proj.cv1_norm.bias'] = sd[P + 'cv1.bn.bias']
for j in range(3):
    for c in ('cv1', 'cv2'):
        out[f'proj.m.{j}.{c}.conv.weight'] = sd[P + f'm.{j}.{c}.conv.weight']
        out[f'proj.m.{j}.{c}.norm.weight'] = sd[P + f'm.{j}.{c}.bn.weight']
        out[f'proj.m.{j}.{c}.norm.bias'] = sd[P + f'm.{j}.{c}.bn.bias']
w2 = sd[P + 'cv2.conv.weight'][:, :, 0, 0]   # [256,640] over cat(h0|h1, b1, b2, b3)
off = 0
for k, wdt in enumerate([256, 128, 128, 128]):
    out[f'proj.cv2.{k}.weight'] = w2[:, off:off + wdt].contiguous(); off += wdt
out['proj.cv2_norm.weight'] = sd[P + 'cv2.bn.weight']; out['proj.cv2_norm.bias'] = sd[P + 'cv2.bn.bias']
out['proj.norm.weight'] = sd['backbone.0.projector.stages.0.1.weight']
out['proj.norm.bias'] = sd['backbone.0.projector.stages.0.1.bias']

# --- two-stage heads (group 0 only at inference)
Tn = 'transformer.'
out['enc_output.weight'] = sd[Tn + 'enc_output.0.weight']; out['enc_output.bias'] = sd[Tn + 'enc_output.0.bias']
out['enc_norm.weight'] = sd[Tn + 'enc_output_norm.0.weight']; out['enc_norm.bias'] = sd[Tn + 'enc_output_norm.0.bias']
out['enc_class.weight'] = sd[Tn + 'enc_out_class_embed.0.weight']; out['enc_class.bias'] = sd[Tn + 'enc_out_class_embed.0.bias']
for k in range(3):
    out[f'enc_bbox.{k}.weight'] = sd[Tn + f'enc_out_bbox_embed.0.layers.{k}.weight']
    out[f'enc_bbox.{k}.bias'] = sd[Tn + f'enc_out_bbox_embed.0.layers.{k}.bias']
out['query_feat'] = sd['query_feat.weight'][:300].contiguous()
out['refpoint'] = sd['refpoint_embed.weight'][:300].contiguous()
for k in range(2):
    out[f'ref_point_head.{k}.weight'] = sd[Tn + f'decoder.ref_point_head.layers.{k}.weight']
    out[f'ref_point_head.{k}.bias'] = sd[Tn + f'decoder.ref_point_head.layers.{k}.bias']

# --- decoder
vw, vb = [], []
for l in range(2):
    L = Tn + f'decoder.layers.{l}.'
    o = f'dec.{l}.'
    W = sd[L + 'self_attn.in_proj_weight']; B = sd[L + 'self_attn.in_proj_bias']   # [768,256] q|k|v
    out[o + 'sa_qkv.weight'] = W; out[o + 'sa_qkv.bias'] = B
    Wp = W.clone(); Wp[512:] = 0                                                     # pos only feeds q and k
    out[o + 'sa_pos.weight'] = Wp
    out[o + 'sa_out.weight'] = sd[L + 'self_attn.out_proj.weight']; out[o + 'sa_out.bias'] = sd[L + 'self_attn.out_proj.bias']
    C = L + 'cross_attn.'
    out[o + 'ca_so.weight'] = torch.cat([sd[C + 'sampling_offsets.weight'], sd[C + 'attention_weights.weight']], 0)  # [96,256]
    out[o + 'ca_so.bias'] = torch.cat([sd[C + 'sampling_offsets.bias'], sd[C + 'attention_weights.bias']], 0)
    out[o + 'ca_out.weight'] = sd[C + 'output_proj.weight']; out[o + 'ca_out.bias'] = sd[C + 'output_proj.bias']
    vw.append(sd[C + 'value_proj.weight']); vb.append(sd[C + 'value_proj.bias'])
    out[o + 'fc1.weight'] = sd[L + 'linear1.weight']; out[o + 'fc1.bias'] = sd[L + 'linear1.bias']
    out[o + 'fc2.weight'] = sd[L + 'linear2.weight']; out[o + 'fc2.bias'] = sd[L + 'linear2.bias']
    for n in (1, 2, 3):
        out[o + f'norm{n}.weight'] = sd[L + f'norm{n}.weight']; out[o + f'norm{n}.bias'] = sd[L + f'norm{n}.bias']
out['value_proj.weight'] = torch.cat(vw, 0)   # [512,256]: layer 0 | layer 1
out['value_proj.bias'] = torch.cat(vb, 0)
out['dec_norm.weight'] = sd[Tn + 'decoder.norm.weight']; out['dec_norm.bias'] = sd[Tn + 'decoder.norm.bias']
out['class_embed.weight'] = sd['class_embed.weight']; out['class_embed.bias'] = sd['class_embed.bias']
for k in range(3):
    out[f'bbox_embed.{k}.weight'] = sd[f'bbox_embed.layers.{k}.weight']
    out[f'bbox_embed.{k}.bias'] = sd[f'bbox_embed.layers.{k}.bias']

out = {k: v.float().contiguous() for k, v in out.items()}
import os
os.makedirs('../weights', exist_ok=True)
save_file(out, '../weights/rfdetr-nano.safetensors')
print(len(out), 'tensors,', sum(v.numel() for v in out.values()) * 4 / 1e6, 'MB')

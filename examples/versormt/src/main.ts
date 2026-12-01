/** versorMT demo: loads the f16 model from public/model, then translates
 *  what the user types with a beam search on the GPU. */

import { Tokenizer } from '@huggingface/tokenizers';
import tgpu from 'typegpu';
import { initRunntime, supportsF16 } from '../../../packages/runntime/src/core/index.ts';
import { parseConfig } from '../../../packages/runntime/src/zoo/versormt/config.ts';
import { VersorMT } from '../../../packages/runntime/src/zoo/versormt/model.ts';
import {
  createTranslator,
  type Translator,
} from '../../../packages/runntime/src/zoo/versormt/translator.ts';

/** Each language's own name, in the order of config.json's languages. */
const NAMES: Record<string, string> = {
  de: 'Deutsch',
  el: 'Ελληνικά',
  en: 'English',
  es: 'Español',
  fr: 'Français',
  it: 'Italiano',
  nl: 'Nederlands',
  pl: 'Polski',
  pt: 'Português',
  ro: 'Română',
};

const EXAMPLES = [
  { src: 'en', tgt: 'pl', text: 'Where is the train station?' },
  {
    src: 'en',
    tgt: 'de',
    text: 'The weather is nice today, so we are going for a walk in the park.',
  },
  { src: 'pl', tgt: 'en', text: 'Wczoraj wieczorem czytałem książkę o historii Krakowa.' },
  { src: 'fr', tgt: 'es', text: 'Le chat dort sur le canapé depuis ce matin.' },
  { src: 'de', tgt: 'it', text: 'Können Sie mir bitte sagen, wie spät es ist?' },
  {
    src: 'nl',
    tgt: 'ro',
    text: 'De bibliotheek is op zondag gesloten, maar je kunt boeken online reserveren.',
  },
  {
    src: 'en',
    tgt: 'el',
    text:
      'The European Union is a political and economic union of member states that are located ' +
      'primarily in Europe. Its members have a combined area of over four million square kilometres.',
  },
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const source = $<HTMLTextAreaElement>('source');
const target = $<HTMLOutputElement>('target');
const sourceLanguage = $<HTMLSelectElement>('source-language');
const targetLanguage = $<HTMLSelectElement>('target-language');
const translateButton = $<HTMLButtonElement>('translate');
const tokenCount = $<HTMLParagraphElement>('token-count');
const stats = $<HTMLParagraphElement>('stats');
const progress = $<HTMLDivElement>('progress');
const progressFill = $<HTMLDivElement>('progress-fill');
const progressText = $<HTMLParagraphElement>('progress-text');

let translator: Translator | undefined;
let tokenizer: Tokenizer | undefined;
let maxLength = 512;
let busy = false;

function showError(message: string) {
  target.dataset['state'] = 'error';
  target.textContent = message;
}

function encode(text: string): number[] {
  return tokenizer ? tokenizer.encode(text, { add_special_tokens: false }).ids : [];
}

function updateTokenCount() {
  if (!tokenizer) return;
  const n = encode(source.value).length;
  tokenCount.innerHTML =
    n > maxLength
      ? `<strong>${n}</strong> tokens: only the first ${maxLength} get translated`
      : `${n} of ${maxLength} tokens`;
}

function setReady() {
  translateButton.disabled = busy || !translator;
  translateButton.textContent = busy ? 'Translating…' : 'Translate';
}

async function translate() {
  if (!translator || !tokenizer || busy) return;
  const ids = encode(source.value.trim());
  if (ids.length === 0) {
    target.textContent = '';
    stats.textContent = 'Type something to translate.';
    return;
  }
  busy = true;
  setReady();
  target.dataset['state'] = 'busy';
  const t0 = performance.now();
  try {
    const out = await translator.translate(ids, sourceLanguage.value, targetLanguage.value);
    const ms = performance.now() - t0;
    delete target.dataset['state'];
    target.textContent = tokenizer.decode(out.ids, { skip_special_tokens: true });
    const tokens = out.timings.steps;
    stats.innerHTML =
      `<strong>${Math.round(ms)} ms</strong> for ${tokens} tokens, ` +
      `${(ms / Math.max(1, tokens)).toFixed(1)} ms per token`;
  } catch (err) {
    showError(`The translation failed: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    busy = false;
    setReady();
  }
}

/** Keeps the pair valid: picking the other side's language swaps them. */
function onLanguageChange(changed: HTMLSelectElement, other: HTMLSelectElement, previous: string) {
  if (changed.value === other.value) other.value = previous;
}

function fillLanguages(languages: readonly string[]) {
  for (const select of [sourceLanguage, targetLanguage]) {
    for (const code of languages) select.add(new Option(NAMES[code] ?? code, code));
  }
  sourceLanguage.value = 'en';
  targetLanguage.value = 'pl';
  for (const [changed, other] of [
    [sourceLanguage, targetLanguage],
    [targetLanguage, sourceLanguage],
  ] as const) {
    let previous = changed.value;
    changed.addEventListener('focus', () => (previous = changed.value));
    changed.addEventListener('change', () => {
      onLanguageChange(changed, other, previous);
      previous = changed.value;
    });
  }
}

function fillExamples() {
  const list = $<HTMLUListElement>('examples');
  for (const example of EXAMPLES) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    const pair = document.createElement('span');
    pair.className = 'pair-code';
    pair.textContent = `${NAMES[example.src]} to ${NAMES[example.tgt]}`;
    button.append(pair, example.text);
    button.addEventListener('click', () => {
      sourceLanguage.value = example.src;
      targetLanguage.value = example.tgt;
      source.value = example.text;
      updateTokenCount();
      void translate();
    });
    item.append(button);
    list.append(item);
  }
}

async function load() {
  if (!navigator.gpu) {
    showError('This page needs WebGPU. Open it in a recent Chrome or Edge.');
    translateButton.textContent = 'WebGPU is not available';
    return;
  }
  const root = await tgpu.init({ device: { optionalFeatures: ['shader-f16', 'subgroups'] } });
  initRunntime(root);
  const [configJson, tokenizerJson] = await Promise.all([
    fetch('/model/config.json').then((r) => r.json()),
    fetch('/model/tokenizer.json').then((r) => r.json()),
  ]);
  const cfg = parseConfig(configJson);
  maxLength = cfg.maxLength;
  tokenizer = new Tokenizer(tokenizerJson, {});
  fillLanguages(cfg.languages);
  updateTokenCount();

  const half = supportsF16(root);
  const model = new VersorMT(cfg);
  if (half) model.half(root);
  progress.hidden = false;
  await model.loadStateDict('/model/model.f16.safetensors', {
    root,
    onProgress: (_name, done, total) => {
      progressFill.style.width = `${(100 * done) / total}%`;
      progressText.textContent = `Loading the model: ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`;
    },
  });
  progressText.textContent = 'Compiling the GPU kernels…';
  const ready = createTranslator(model, root);
  // A first run compiles every pipeline, so the first real translation is fast.
  await ready.translate(encode('Hello.'), 'en', 'de');
  progress.hidden = true;
  translator = ready;
  stats.textContent = half ? 'Running in f16.' : 'This GPU has no f16 support: running in f32.';
  setReady();
}

source.addEventListener('input', updateTokenCount);
source.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    void translate();
  }
});
translateButton.addEventListener('click', () => void translate());
$<HTMLButtonElement>('swap').addEventListener('click', () => {
  [sourceLanguage.value, targetLanguage.value] = [targetLanguage.value, sourceLanguage.value];
  if (target.textContent && !target.dataset['state']) {
    [source.value, target.textContent] = [target.textContent, ''];
    stats.textContent = '';
    updateTokenCount();
  }
});
fillExamples();
source.value = EXAMPLES[0]!.text;

load().catch((err: unknown) => {
  progress.hidden = true;
  showError(`The model did not load: ${err instanceof Error ? err.message : String(err)}`);
  translateButton.textContent = 'Not loaded';
});

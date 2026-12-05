import dotenv from 'dotenv';
import dnsSync from 'node:dns';
import dns from 'node:dns/promises';
import net from 'node:net';

// Prefer IPv4 first on dual-stack Windows/Node networks so outbound HTTPS fetches connect reliably
dnsSync.setDefaultResultOrder('ipv4first');
import express, {
  type NextFunction,
  type Request,
  type Response,
} from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import {
  CATALOG,
  analyzeBioTimeline,
  buildCorrectedScheduleFallback,
  predictCurrentHealthStatus,
  timeToMinutes,
  type BioLogEntry,
  type CorrectedScheduleItem,
  type LanguageMode,
  type OrganId,
  type PredictedHealthLevel,
  type PredictedHealthStatus,
  type StomachState,
} from './src/shared/bioEngine.ts';
import {
  sanitizeAiName,
  sanitizeAppActions,
  sanitizeUserProfile,
  type AppRuntimeSnapshot,
  type UserProfile,
} from './src/shared/aiActions.ts';
import {
  detectApiServiceHint,
  detectServiceFromHost,
  type CustomApiProvider,
  type CustomApiRequestPayload,
  type DiscoveredModel,
  type VerifyCustomApiResponse,
} from './src/shared/customApi.ts';

dotenv.config({ override: true });

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DEFAULT_CHEAPLLM_BASE_URL = 'https://cheapllm.shop/v1';
const DEFAULT_CHEAPLLM_MODEL = 'deepseek-v4.1-flash-1017';

function sanitizeEnvBaseUrl(raw: string | undefined): string {
  const cleaned = (raw || '').trim().replace(/^["']|["']$/g, '');
  if (cleaned.startsWith('https://') && !/\s/.test(cleaned)) {
    return cleaned.replace(/\/+$/, '');
  }
  return DEFAULT_CHEAPLLM_BASE_URL;
}

function sanitizeEnvModel(raw: string | undefined): string {
  const cleaned = (raw || '').trim().replace(/^["']|["']$/g, '');
  if (
    cleaned &&
    cleaned.length <= 100 &&
    /^[a-zA-Z0-9._:/-]+$/.test(cleaned) &&
    !/^sk-/i.test(cleaned)
  ) {
    return cleaned;
  }
  return DEFAULT_CHEAPLLM_MODEL;
}

const PORT = Number(process.env.PORT) || 3000;
const CHEAPLLM_BASE_URL = sanitizeEnvBaseUrl(process.env.CHEAPLLM_BASE_URL);
const CHEAPLLM_MODEL = sanitizeEnvModel(process.env.CHEAPLLM_MODEL);

const ALLOWED_IMAGE_MIMES = new Set([
  'image/jpeg',
  'image/png',
  'image/webp',
  'image/gif',
]);

type ChatMessageContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } };

interface ChatCompletionMessage {
  role: 'system' | 'user' | 'assistant';
  content: string | ChatMessageContentPart[];
}

class AIServiceError extends Error {
  status: number;
  code:
    | 'SERVER_NOT_CONFIGURED'
    | 'AUTH_ERROR'
    | 'RATE_LIMIT'
    | 'VISION_UNSUPPORTED'
    | 'INVALID_CUSTOM_API'
    | 'MODEL_NOT_FOUND'
    | 'TRANSIENT'
    | 'UPSTREAM_ERROR';

  constructor(
    status: number,
    code: AIServiceError['code'],
    message: string
  ) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function getCheapLLMApiKey(language: LanguageMode): string {
  const key = (process.env.CHEAPLLM_API_KEY || '')
    .trim()
    .replace(/^["']|["']$/g, '')
    .replace(/^Bearer\s+/i, '')
    .trim();
  if (!key) {
    throw new AIServiceError(
      503,
      'SERVER_NOT_CONFIGURED',
      language === 'hindi'
        ? 'AI सेवा अभी सर्वर पर कॉन्फ़िगर नहीं है। कृपया थोड़ी देर बाद प्रयास करें।'
        : language === 'hinglish'
          ? 'AI service abhi server par configured nahi hai. Kripya thodi der baad try karein.'
          : 'AI service is not configured on the server yet. Please try again later.'
    );
  }
  return key;
}

function getCompactCatalogPrompt(): string {
  return Object.values(CATALOG)
    .map((item) => `${item.key} (${item.shortName})`)
    .join(', ');
}

function sanitizeTime24h(raw: unknown): string {
  if (typeof raw !== 'string') return '09:00';
  const match = raw.trim().match(/^(\d{1,2}):(\d{2})$/);
  if (!match) return '09:00';
  const h = Math.max(0, Math.min(23, Number(match[1])));
  const m = Math.max(0, Math.min(59, Number(match[2])));
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

function sanitizeStomachState(raw: unknown): StomachState {
  if (raw === 'empty' || raw === 'e') return 'empty';
  if (raw === 'with_food' || raw === 'w') return 'with_food';
  if (raw === 'after_food' || raw === 'a') return 'after_food';
  return 'after_food';
}

function sanitizeImageMimeType(raw: unknown): string {
  if (typeof raw === 'string' && ALLOWED_IMAGE_MIMES.has(raw.toLowerCase())) {
    return raw.toLowerCase();
  }
  return 'image/jpeg';
}

function sanitizeLanguage(raw: unknown): LanguageMode {
  if (raw === 'hindi' || raw === 'english' || raw === 'hinglish') {
    return raw;
  }
  return 'hinglish';
}

function isHtmlPayload(text: string): boolean {
  const trimmed = text.trimStart().toLowerCase();
  return (
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<head') ||
    trimmed.startsWith('<body')
  );
}

function isFastRetryableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return (
    msg.includes('UPSTREAM_HTML') ||
    msg.includes('503') ||
    msg.includes('502') ||
    msg.includes('504') ||
    msg.includes('500') ||
    msg.includes('429') ||
    msg.includes('ECONNRESET') ||
    msg.includes('fetch failed')
  );
}

function isTimeoutOrTransientError(err: unknown): boolean {
  const name = err instanceof Error ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err);
  return (
    name === 'TimeoutError' ||
    name === 'AbortError' ||
    msg.includes('STREAM_IDLE_TIMEOUT') ||
    msg.includes('TOTAL_TIMEOUT') ||
    isFastRetryableError(err)
  );
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseJsonSafely<T>(rawText: string | undefined, fallback: T): T {
  const cleaned = (rawText ?? '')
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!cleaned) return fallback;
  try {
    return JSON.parse(cleaned) as T;
  } catch {
    const start = cleaned.indexOf('{');
    const end = cleaned.lastIndexOf('}');
    if (start !== -1 && end > start) {
      try {
        return JSON.parse(cleaned.slice(start, end + 1)) as T;
      } catch {
        return fallback;
      }
    }
    return fallback;
  }
}

function createClientAbortController(
  req: Request,
  res: Response
): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const onResClose = () => {
    if (!res.writableEnded) {
      controller.abort();
    }
  };
  const onReqAborted = () => {
    controller.abort();
  };
  req.on('aborted', onReqAborted);
  res.on('close', onResClose);
  return {
    signal: controller.signal,
    cleanup: () => {
      req.off('aborted', onReqAborted);
      res.off('close', onResClose);
    },
  };
}

function isClientAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  if (err instanceof Error) {
    return err.message === 'CLIENT_ABORTED' || err.name === 'AbortError';
  }
  return false;
}

// CheapLLM free-tier allows 1 concurrent request per account; serialize built-in
// calls with an abort-aware queue so parallel requests never collide with 429 concurrency_limit.
let cheapLlmQueueTail: Promise<void> = Promise.resolve();

async function withCheapLlmSlot<T>(
  signal: AbortSignal | undefined,
  task: () => Promise<T>
): Promise<T> {
  if (signal?.aborted) {
    throw new Error('CLIENT_ABORTED');
  }

  let releaseSlot!: () => void;
  const mySlotDone = new Promise<void>((resolve) => {
    releaseSlot = resolve;
  });
  const previousTail = cheapLlmQueueTail;
  cheapLlmQueueTail = previousTail.then(() => mySlotDone, () => mySlotDone);

  try {
    await new Promise<void>((resolve, reject) => {
      if (signal?.aborted) {
        reject(new Error('CLIENT_ABORTED'));
        return;
      }
      const onAbort = () => reject(new Error('CLIENT_ABORTED'));
      signal?.addEventListener('abort', onAbort, { once: true });
      previousTail.then(
        () => {
          signal?.removeEventListener('abort', onAbort);
          resolve();
        },
        () => {
          signal?.removeEventListener('abort', onAbort);
          resolve();
        }
      );
    });

    if (signal?.aborted) {
      throw new Error('CLIENT_ABORTED');
    }
    return await task();
  } finally {
    releaseSlot();
  }
}

/**
 * Streams responses from CheapLLM via SSE with an idle-chunk watchdog and
 * full client-abort propagation so cancelling from the UI terminates the
 * upstream AI stream immediately at the system API level.
 */
async function callCheapLLM(
  messages: ChatCompletionMessage[],
  language: LanguageMode,
  options?: {
    jsonMode?: boolean;
    maxTokens?: number;
    idleTimeoutMs?: number;
    totalTimeoutMs?: number;
    signal?: AbortSignal;
  }
): Promise<string> {
  const apiKey = getCheapLLMApiKey(language);
  const endpoint = CHEAPLLM_BASE_URL.endsWith('/chat/completions')
    ? CHEAPLLM_BASE_URL
    : `${CHEAPLLM_BASE_URL}/chat/completions`;

  const idleTimeoutMs = options?.idleTimeoutMs ?? 18000;
  const totalTimeoutMs = options?.totalTimeoutMs ?? 40000;
  const externalSignal = options?.signal;

  if (externalSignal?.aborted) {
    throw new Error('CLIENT_ABORTED');
  }

  return withCheapLlmSlot(externalSignal, async () => {

  const runOnce = async (useJsonFormat: boolean): Promise<string> => {
    if (externalSignal?.aborted) {
      throw new Error('CLIENT_ABORTED');
    }

    const controller = new AbortController();
    let abortReason: 'idle' | 'total' | 'client' | null = null;

    const onExternalAbort = () => {
      abortReason = 'client';
      controller.abort();
    };
    if (externalSignal) {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }

    let idleTimer: ReturnType<typeof setTimeout> | null = null;
    const resetIdleTimer = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = setTimeout(() => {
        abortReason = 'idle';
        controller.abort();
      }, idleTimeoutMs);
    };

    const totalTimer = setTimeout(() => {
      abortReason = 'total';
      controller.abort();
    }, totalTimeoutMs);

    resetIdleTimer();

    try {
      const payload: Record<string, unknown> = {
        model: CHEAPLLM_MODEL,
        messages,
        stream: true,
      };
      if (useJsonFormat) {
        payload.response_format = { type: 'json_object' };
      }
      if (options?.maxTokens) {
        payload.max_tokens = options.maxTokens;
      }

      const res = await fetch(endpoint, {
        method: 'POST',
        redirect: 'follow',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream, application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(payload),
      });

      resetIdleTimer();

      const contentType = (res.headers.get('content-type') || '').toLowerCase();

      if (!res.ok) {
        const errBody = await res.text().catch(() => '');
        if (isHtmlPayload(errBody)) {
          throw new Error(`UPSTREAM_HTML HTTP ${res.status}`);
        }
        throw new Error(`HTTP ${res.status}: ${errBody.slice(0, 300)}`);
      }

      // Non-streaming JSON fallback if provider responds with application/json
      if (!contentType.includes('text/event-stream') || !res.body) {
        const rawBody = await res.text();
        if (isHtmlPayload(rawBody)) {
          throw new Error('UPSTREAM_HTML HTTP 200');
        }
        const data = JSON.parse(rawBody) as {
          choices?: Array<{
            message?: {
              content?: string | Array<{ type?: string; text?: string }>;
            };
          }>;
        };
        const content = data.choices?.[0]?.message?.content;
        if (typeof content === 'string') return content.trim();
        if (Array.isArray(content)) {
          return content
            .map((part) => (typeof part.text === 'string' ? part.text : ''))
            .join('')
            .trim();
        }
        return '';
      }

      // Stream SSE chunks and accumulate assistant content
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = '';
      let accumulated = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        resetIdleTimer();
        sseBuffer += decoder.decode(value, { stream: true });

        const lines = sseBuffer.split(/\r?\n/);
        sseBuffer = lines.pop() ?? '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line || !line.startsWith('data:')) continue;
          const dataStr = line.slice(5).trim();
          if (dataStr === '[DONE]') {
            return accumulated.trim();
          }
          try {
            const parsed = JSON.parse(dataStr) as {
              choices?: Array<{
                delta?: { content?: string };
                message?: { content?: string };
              }>;
            };
            const piece =
              parsed.choices?.[0]?.delta?.content ??
              parsed.choices?.[0]?.message?.content ??
              '';
            if (piece) {
              accumulated += piece;
            }
          } catch {
            // Ignore partial or heartbeat SSE comments
          }
        }
      }

      return accumulated.trim();
    } catch (err) {
      if (abortReason === 'client' || externalSignal?.aborted) {
        throw new Error('CLIENT_ABORTED');
      }
      if (abortReason === 'idle') {
        throw new Error('STREAM_IDLE_TIMEOUT');
      }
      if (abortReason === 'total') {
        throw new Error('TOTAL_TIMEOUT');
      }
      throw err;
    } finally {
      if (idleTimer) clearTimeout(idleTimer);
      clearTimeout(totalTimer);
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    }
  };

  let lastError: unknown;
  const maxAttempts = 2;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (externalSignal?.aborted) {
      throw new Error('CLIENT_ABORTED');
    }
    try {
      return await runOnce(Boolean(options?.jsonMode));
    } catch (err) {
      lastError = err;
      if (isClientAbortError(err, externalSignal)) {
        throw new Error('CLIENT_ABORTED');
      }
      const msg = err instanceof Error ? err.message : String(err);

      // Retry without json_object if model rejects response_format
      if (
        options?.jsonMode &&
        msg.includes('HTTP 400') &&
        /response_format|json_object|not supported/i.test(msg)
      ) {
        return await runOnce(false);
      }

      // Only retry fast transient HTTP/network failures, not long timeouts
      if (!isFastRetryableError(err) || attempt >= maxAttempts) {
        throw err;
      }
      await sleep(700 * attempt);
    }
  }

  throw lastError;
  });
}

// ============================================================================
// UNIVERSAL CUSTOM API ENGINE (SSRF Guard + Auto-Detect + Live Models + Fast Run)
// ============================================================================

function isPrivateOrReservedIpv4(ip: string): boolean {
  const parts = ip.split('.').map(Number);
  if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
    return true;
  }
  const [a, b] = parts;
  if (a === 0 || a === 10 || a === 127) return true;
  if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
  if (a === 169 && b === 254) return true; // link-local / cloud metadata
  if (a === 172 && b >= 16 && b <= 31) return true; // RFC1918
  if (a === 192 && b === 0 && parts[2] === 0) return true;
  if (a === 192 && b === 168) return true; // RFC1918
  if (a === 198 && (b === 18 || b === 19)) return true; // benchmark
  if (a >= 224) return true; // multicast / reserved
  return false;
}

function isPrivateOrReservedIp(ip: string): boolean {
  const normalized = ip.trim().toLowerCase();
  if (!normalized) return true;
  if (net.isIPv4(normalized)) {
    return isPrivateOrReservedIpv4(normalized);
  }
  if (net.isIPv6(normalized)) {
    if (normalized === '::' || normalized === '::1') return true;
    if (normalized.startsWith('::ffff:')) {
      const mapped = normalized.slice(7);
      if (net.isIPv4(mapped)) return isPrivateOrReservedIpv4(mapped);
    }
    if (
      normalized.startsWith('fc') ||
      normalized.startsWith('fd') ||
      normalized.startsWith('fe8') ||
      normalized.startsWith('fe9') ||
      normalized.startsWith('fea') ||
      normalized.startsWith('feb') ||
      normalized.startsWith('ff')
    ) {
      return true;
    }
    return false;
  }
  return true;
}

const BLOCKED_HOSTNAMES = new Set([
  'localhost',
  'metadata',
  'metadata.google.internal',
  'metadata.goog',
  'instance-data',
]);

async function validateSafeHttpsUrl(rawUrl: string): Promise<URL> {
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.length > 400 || /\s/.test(trimmed)) {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Invalid API Base URL format.'
    );
  }

  let parsed: URL;
  try {
    const candidate = /^https?:\/\//i.test(trimmed)
      ? trimmed
      : `https://${trimmed}`;
    parsed = new URL(candidate);
  } catch {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Please enter a valid HTTPS Base URL.'
    );
  }

  if (parsed.protocol !== 'https:') {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Only secure HTTPS endpoints are allowed for custom APIs.'
    );
  }

  if (parsed.username || parsed.password) {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Base URL cannot include embedded credentials.'
    );
  }

  if (parsed.port && parsed.port !== '443' && parsed.port !== '8443') {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Custom API endpoint must use standard HTTPS port (443 or 8443).'
    );
  }

  const hostname = parsed.hostname.toLowerCase();
  if (
    !hostname ||
    BLOCKED_HOSTNAMES.has(hostname) ||
    hostname.endsWith('.localhost') ||
    hostname.endsWith('.local') ||
    hostname.endsWith('.internal')
  ) {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'Local or internal network addresses are not permitted.'
    );
  }

  if (net.isIP(hostname)) {
    if (isPrivateOrReservedIp(hostname)) {
      throw new AIServiceError(
        400,
        'INVALID_CUSTOM_API',
        'Private or reserved IP addresses are not permitted.'
      );
    }
    return parsed;
  }

  let addresses: Array<{ address: string }>;
  try {
    addresses = await dns.lookup(hostname, { all: true });
  } catch {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      `Could not resolve API host "${hostname}". Check the Base URL.`
    );
  }

  if (!addresses.length || addresses.some((a) => isPrivateOrReservedIp(a.address))) {
    throw new AIServiceError(
      400,
      'INVALID_CUSTOM_API',
      'API endpoint resolves to a private or restricted network address.'
    );
  }

  return parsed;
}

function normalizeCustomBaseUrl(
  rawUrl: string,
  provider: CustomApiProvider
): string {
  let clean = rawUrl.trim().replace(/\/+$/, '');
  if (provider === 'openai_compat') {
    clean = clean
      .replace(/\/chat\/completions$/i, '')
      .replace(/\/models$/i, '')
      .replace(/\/+$/, '');
  } else if (provider === 'anthropic') {
    clean = clean
      .replace(/\/messages$/i, '')
      .replace(/\/models$/i, '')
      .replace(/\/+$/, '');
    if (!/\/v\d+$/i.test(clean)) {
      clean = `${clean}/v1`;
    }
  } else if (provider === 'gemini') {
    clean = clean.replace(/\/models$/i, '').replace(/\/+$/, '');
  }
  return clean;
}

function sanitizeApiKeyInput(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  return raw
    .trim()
    .replace(/^["']|["']$/g, '')
    .replace(/^Bearer\s+/i, '')
    .trim()
    .slice(0, 512);
}

function sanitizeCustomApiPayload(
  raw: unknown
): CustomApiRequestPayload | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const obj = raw as Record<string, unknown>;
  const apiKey = sanitizeApiKeyInput(obj.apiKey);
  const model =
    typeof obj.model === 'string' ? obj.model.trim().slice(0, 180) : '';
  if (!apiKey || !model) return undefined;

  const rawBaseUrl =
    typeof obj.baseUrl === 'string' ? obj.baseUrl.trim().slice(0, 400) : '';
  const hint = detectApiServiceHint(apiKey, rawBaseUrl);
  const provider: CustomApiProvider =
    obj.provider === 'gemini' ||
    obj.provider === 'anthropic' ||
    obj.provider === 'openai_compat'
      ? obj.provider
      : hint?.provider ?? 'openai_compat';

  const baseUrl = normalizeCustomBaseUrl(
    rawBaseUrl || hint?.defaultBaseUrl || '',
    provider
  );
  if (!baseUrl) return undefined;

  return {
    apiKey,
    baseUrl,
    provider,
    model,
    serviceName:
      typeof obj.serviceName === 'string' && obj.serviceName.trim()
        ? obj.serviceName.trim().slice(0, 80)
        : hint?.serviceName,
  };
}

function scoreModelForSpeedAndChat(id: string): number {
  const lower = id.toLowerCase();
  let score = 0;

  // Prefer fast, modern chat models at the top
  if (/gemini-2\.5-flash(?!-image|-tts)|gemini-2\.0-flash(?!-lite|-exp)/i.test(lower)) score += 120;
  if (/gemini-2\.5-flash-lite|gemini-2\.0-flash-lite/i.test(lower)) score += 110;
  if (/gemini-2\.5-pro|gemini-1\.5-flash/i.test(lower)) score += 95;
  if (/gpt-4\.1-mini|gpt-4o-mini|gpt-4\.1-nano/i.test(lower)) score += 120;
  if (/gpt-4\.1\b|gpt-4o\b|gpt-5-mini/i.test(lower)) score += 105;
  if (/claude-(3-5|3\.5|sonnet-4|haiku-4|3-7).*haiku|claude-haiku/i.test(lower)) score += 120;
  if (/claude-(3-5|3\.5|sonnet-4|3-7).*sonnet|claude-sonnet/i.test(lower)) score += 110;
  if (/llama-3\.3-70b-versatile|llama-3\.1-8b-instant|llama-4-scout/i.test(lower)) score += 120;
  if (/deepseek-v4\.1-flash|deepseek-chat|deepseek-v3/i.test(lower)) score += 115;
  if (/mistral-small-latest|ministral|mistral-large-latest/i.test(lower)) score += 110;
  if (/grok-3-mini|grok-3-fast|grok-2\b/i.test(lower)) score += 110;
  if (/sonar\b|sonar-pro/i.test(lower)) score += 110;
  if (/sarvam-m/i.test(lower)) score += 115;
  if (/qwen.*(flash|turbo|instruct|72b|32b)/i.test(lower)) score += 90;

  if (/flash|mini|instant|fast|turbo|haiku|small|lite|nano/i.test(lower)) score += 25;
  if (/chat|instruct|versatile/i.test(lower)) score += 10;

  // Demote specialized / slow / legacy models
  if (/preview|exp|beta|latest/i.test(lower)) score -= 3;
  if (/reasoning|r1|o1|o3|thinking/i.test(lower)) score -= 12;
  if (/audio|realtime|transcribe|tts|whisper|dall-e|imagen|veo|embed|moderation|rerank|babbage|davinci|sora|flux/i.test(lower)) {
    score -= 200;
  }

  return score;
}

function isNonChatModelId(id: string): boolean {
  return /(?:^|[/:-])(text-embedding|embedding|embed-|whisper|tts-|dall-e|imagen|veo-|sora|omni-moderation|text-moderation|rerank|babbage|davinci|aqa|bisheng|flux|sdxl|stable-diffusion|realtime|transcribe|audio-preview)/i.test(
    id
  );
}

function rankAndFormatModels(rawModels: DiscoveredModel[]): DiscoveredModel[] {
  const seen = new Set<string>();
  const deduped: DiscoveredModel[] = [];
  for (const m of rawModels) {
    const id = m.id.trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    deduped.push({ id, label: m.label.trim() || id });
  }

  const chatOnly = deduped.filter((m) => !isNonChatModelId(m.id));
  const pool = chatOnly.length > 0 ? chatOnly : deduped;

  pool.sort((a, b) => {
    const diff = scoreModelForSpeedAndChat(b.id) - scoreModelForSpeedAndChat(a.id);
    if (diff !== 0) return diff;
    return a.id.localeCompare(b.id);
  });

  return pool.slice(0, 150);
}

const KNOWN_HOST_FALLBACK_MODELS: Array<{
  match: RegExp;
  models: DiscoveredModel[];
}> = [
  {
    match: /api\.perplexity\.ai/i,
    models: [
      { id: 'sonar', label: 'Sonar (Fast)' },
      { id: 'sonar-pro', label: 'Sonar Pro' },
      { id: 'sonar-reasoning', label: 'Sonar Reasoning' },
    ],
  },
  {
    match: /api\.sarvam\.ai/i,
    models: [{ id: 'sarvam-m', label: 'Sarvam-M' }],
  },
  {
    match: /api\.anthropic\.com/i,
    models: [
      { id: 'claude-3-5-haiku-latest', label: 'Claude 3.5 Haiku (Fast)' },
      { id: 'claude-3-5-sonnet-latest', label: 'Claude 3.5 Sonnet' },
      { id: 'claude-sonnet-4-20250514', label: 'Claude Sonnet 4' },
    ],
  },
  {
    match: /cheapllm\.shop/i,
    models: [
      { id: 'deepseek-v4.1-flash-1017', label: 'DeepSeek v4.1 Flash' },
    ],
  },
];

function getKnownFallbackModels(baseUrl: string): DiscoveredModel[] {
  for (const entry of KNOWN_HOST_FALLBACK_MODELS) {
    if (entry.match.test(baseUrl)) {
      return entry.models;
    }
  }
  return [];
}

function buildOpenAICompatHeaders(
  apiKey: string,
  baseUrl: string
): Record<string, string> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/json',
    Authorization: `Bearer ${apiKey}`,
  };
  if (/sarvam\.ai/i.test(baseUrl)) {
    headers['api-subscription-key'] = apiKey;
  }
  if (/openrouter\.ai/i.test(baseUrl)) {
    headers['X-Title'] = 'BioSync';
  }
  return headers;
}

interface ProbeTarget {
  provider: CustomApiProvider;
  serviceName: string;
  baseUrl: string;
}

async function probeSingleService(
  target: ProbeTarget,
  apiKey: string,
  preferredModel: string | undefined,
  signal: AbortSignal
): Promise<VerifyCustomApiResponse> {
  const startedAt = Date.now();
  const safeBaseUrl = normalizeCustomBaseUrl(target.baseUrl, target.provider);
  await validateSafeHttpsUrl(safeBaseUrl);

  if (target.provider === 'gemini') {
    const res = await fetch(`${safeBaseUrl}/models?pageSize=100`, {
      method: 'GET',
      redirect: 'error',
      signal,
      headers: {
        Accept: 'application/json',
        'x-goog-api-key': apiKey,
      },
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw new Error(`HTTP ${res.status}: ${errText.slice(0, 220)}`);
    }
    const raw = await res.text();
    if (isHtmlPayload(raw)) throw new Error('UPSTREAM_HTML');
    const data = JSON.parse(raw) as {
      models?: Array<{
        name?: string;
        displayName?: string;
        supportedGenerationMethods?: string[];
      }>;
    };
    const models = rankAndFormatModels(
      (data.models ?? [])
        .filter(
          (m) =>
            typeof m.name === 'string' &&
            (!Array.isArray(m.supportedGenerationMethods) ||
              m.supportedGenerationMethods.includes('generateContent'))
        )
        .map((m) => {
          const id = (m.name || '').replace(/^models\//i, '');
          return {
            id,
            label:
              m.displayName && m.displayName !== id
                ? `${m.displayName} (${id})`
                : id,
          };
        })
    );
    if (models.length === 0) {
      throw new Error('No generative Gemini models returned for this API key.');
    }
    const recommendedModel =
      (preferredModel && models.some((m) => m.id === preferredModel)
        ? preferredModel
        : models[0].id) || 'gemini-2.5-flash';

    return {
      verified: true,
      provider: 'gemini',
      serviceName: target.serviceName,
      baseUrl: safeBaseUrl,
      models,
      recommendedModel,
      latencyMs: Date.now() - startedAt,
    };
  }

  if (target.provider === 'anthropic') {
    const res = await fetch(`${safeBaseUrl}/models?limit=100`, {
      method: 'GET',
      redirect: 'error',
      signal,
      headers: {
        Accept: 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
      },
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw new Error(`HTTP ${res.status}: ${errText.slice(0, 220)}`);
    }
    const raw = await res.text();
    if (isHtmlPayload(raw)) throw new Error('UPSTREAM_HTML');
    const data = JSON.parse(raw) as {
      data?: Array<{ id?: string; display_name?: string }>;
    };
    const discovered = rankAndFormatModels(
      (data.data ?? [])
        .filter((m) => typeof m.id === 'string')
        .map((m) => ({
          id: m.id!,
          label: m.display_name ? `${m.display_name} (${m.id})` : m.id!,
        }))
    );
    const models =
      discovered.length > 0 ? discovered : getKnownFallbackModels(safeBaseUrl);
    const recommendedModel =
      (preferredModel && models.some((m) => m.id === preferredModel)
        ? preferredModel
        : models[0]?.id) || 'claude-3-5-haiku-latest';

    return {
      verified: true,
      provider: 'anthropic',
      serviceName: target.serviceName,
      baseUrl: safeBaseUrl,
      models,
      recommendedModel,
      latencyMs: Date.now() - startedAt,
    };
  }

  // OpenAI-compatible verification
  const headers = buildOpenAICompatHeaders(apiKey, safeBaseUrl);
  const isOpenRouter = /openrouter\.ai/i.test(safeBaseUrl);

  // OpenRouter's /models endpoint is public, so verify the key via /auth/key in parallel
  if (isOpenRouter) {
    const authRes = await fetch(`${safeBaseUrl}/auth/key`, {
      method: 'GET',
      redirect: 'error',
      signal,
      headers,
    });
    if (!authRes.ok) {
      const errText = await authRes.text().catch(() => '');
      throw new Error(`HTTP ${authRes.status}: ${errText.slice(0, 220)}`);
    }
  }

  let models: DiscoveredModel[] = [];
  let modelsEndpointOk = false;

  try {
    const modelsRes = await fetch(`${safeBaseUrl}/models`, {
      method: 'GET',
      redirect: 'error',
      signal,
      headers,
    });
    if (modelsRes.ok) {
      const raw = await modelsRes.text();
      if (!isHtmlPayload(raw)) {
        const parsed = JSON.parse(raw) as {
          data?: Array<{ id?: string; name?: string }>;
          models?: Array<{ id?: string; name?: string }>;
        };
        const list = Array.isArray(parsed.data)
          ? parsed.data
          : Array.isArray(parsed.models)
            ? parsed.models
            : [];
        if (list.length > 0) {
          models = rankAndFormatModels(
            list
              .filter((m) => typeof m.id === 'string' && m.id.trim().length > 0)
              .map((m) => ({
                id: m.id!.trim(),
                label:
                  typeof m.name === 'string' &&
                  m.name.trim() &&
                  m.name.trim() !== m.id!.trim()
                    ? `${m.name.trim()} (${m.id!.trim()})`
                    : m.id!.trim(),
              }))
          );
          modelsEndpointOk = true;
        }
      }
    } else if (modelsRes.status === 401 || modelsRes.status === 403) {
      const errText = await modelsRes.text().catch(() => '');
      throw new Error(`HTTP ${modelsRes.status}: ${errText.slice(0, 220)}`);
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes('HTTP 401') || msg.includes('HTTP 403') || signal.aborted) {
      throw err;
    }
    // Otherwise fall through to lightweight /chat/completions ping (e.g., Perplexity, Sarvam, custom proxies)
  }

  if (!modelsEndpointOk) {
    const fallbackModels = getKnownFallbackModels(safeBaseUrl);
    const pingModel =
      preferredModel?.trim() || fallbackModels[0]?.id || 'gpt-4o-mini';

    const pingRes = await fetch(`${safeBaseUrl}/chat/completions`, {
      method: 'POST',
      redirect: 'error',
      signal,
      headers,
      body: JSON.stringify({
        model: pingModel,
        messages: [{ role: 'user', content: 'Hi' }],
        max_tokens: 4,
        stream: false,
      }),
    });

    if (!pingRes.ok) {
      const errText = await pingRes.text().catch(() => '');
      if (isHtmlPayload(errText)) {
        throw new Error(`UPSTREAM_HTML HTTP ${pingRes.status}`);
      }
      throw new Error(`HTTP ${pingRes.status}: ${errText.slice(0, 220)}`);
    }

    models =
      fallbackModels.length > 0
        ? fallbackModels
        : [{ id: pingModel, label: pingModel }];
  }

  const recommendedModel =
    (preferredModel && models.some((m) => m.id === preferredModel)
      ? preferredModel
      : models[0]?.id) ||
    preferredModel ||
    '';

  return {
    verified: true,
    provider: 'openai_compat',
    serviceName: target.serviceName,
    baseUrl: safeBaseUrl,
    models,
    recommendedModel,
    latencyMs: Date.now() - startedAt,
  };
}

const AUTO_PROBE_CANDIDATES: ProbeTarget[] = [
  { provider: 'openai_compat', serviceName: 'OpenAI', baseUrl: 'https://api.openai.com/v1' },
  { provider: 'openai_compat', serviceName: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1' },
  { provider: 'openai_compat', serviceName: 'Mistral AI', baseUrl: 'https://api.mistral.ai/v1' },
  { provider: 'openai_compat', serviceName: 'Groq', baseUrl: 'https://api.groq.com/openai/v1' },
  { provider: 'openai_compat', serviceName: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1' },
  { provider: 'openai_compat', serviceName: 'Together AI', baseUrl: 'https://api.together.xyz/v1' },
  { provider: 'openai_compat', serviceName: 'Fireworks AI', baseUrl: 'https://api.fireworks.ai/inference/v1' },
  { provider: 'openai_compat', serviceName: 'SambaNova', baseUrl: 'https://api.sambanova.ai/v1' },
  { provider: 'openai_compat', serviceName: 'Cerebras', baseUrl: 'https://api.cerebras.ai/v1' },
  { provider: 'gemini', serviceName: 'Google Gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta' },
  { provider: 'anthropic', serviceName: 'Anthropic Claude', baseUrl: 'https://api.anthropic.com/v1' },
];

async function verifyAndDiscoverCustomApi(
  apiKey: string,
  rawBaseUrl: string,
  preferredModel?: string,
  externalSignal?: AbortSignal
): Promise<VerifyCustomApiResponse> {
  const hint = detectApiServiceHint(apiKey, rawBaseUrl);

  // Case 1: User specified an explicit Base URL
  if (rawBaseUrl.trim()) {
    const byHost = detectServiceFromHost(rawBaseUrl);
    const provider: CustomApiProvider =
      byHost?.provider === 'gemini' || byHost?.provider === 'anthropic'
        ? byHost.provider
        : /^AIza[0-9A-Za-z_-]{20,}$/.test(apiKey)
          ? 'gemini'
          : /^sk-ant-/i.test(apiKey)
            ? 'anthropic'
            : 'openai_compat';
    const serviceName = byHost?.serviceName || 'Custom API';
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    const onExt = () => controller.abort();
    externalSignal?.addEventListener('abort', onExt, { once: true });
    try {
      return await probeSingleService(
        { provider, serviceName, baseUrl: rawBaseUrl.trim() },
        apiKey,
        preferredModel,
        controller.signal
      );
    } finally {
      clearTimeout(timer);
      externalSignal?.removeEventListener('abort', onExt);
    }
  }

  // Case 2: Confident key prefix match (Gemini, Anthropic, Groq, OpenRouter, xAI, Perplexity, CheapLLM, Sarvam, Cerebras, Fireworks, Together, OpenAI sk-proj)
  if (hint && hint.confident && hint.defaultBaseUrl) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    const onExt = () => controller.abort();
    externalSignal?.addEventListener('abort', onExt, { once: true });
    try {
      return await probeSingleService(
        {
          provider: hint.provider,
          serviceName: hint.serviceName,
          baseUrl: hint.defaultBaseUrl,
        },
        apiKey,
        preferredModel,
        controller.signal
      );
    } finally {
      clearTimeout(timer);
      externalSignal?.removeEventListener('abort', onExt);
    }
  }

  // Case 3: Ambiguous key (e.g. generic sk-... or unrecognized key with no Base URL) -> parallel race!
  const raceController = new AbortController();
  const raceTimer = setTimeout(() => raceController.abort(), 8500);
  const onExt = () => raceController.abort();
  externalSignal?.addEventListener('abort', onExt, { once: true });

  try {
    const result = await Promise.any(
      AUTO_PROBE_CANDIDATES.map((candidate) =>
        probeSingleService(
          candidate,
          apiKey,
          preferredModel,
          raceController.signal
        )
      )
    );
    raceController.abort();
    return result;
  } catch {
    throw new AIServiceError(
      401,
      'AUTH_ERROR',
      'Could not verify this API key with major providers. Please check the key or enter your provider’s HTTPS Base URL.'
    );
  } finally {
    clearTimeout(raceTimer);
    externalSignal?.removeEventListener('abort', onExt);
  }
}

function parseDataUrlImage(
  url: string
): { mimeType: string; data: string } | null {
  const match = url.match(/^data:([^;]+);base64,(.+)$/i);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function flattenTextParts(content: ChatCompletionMessage['content']): string {
  if (typeof content === 'string') return content;
  return content
    .map((p) => (p.type === 'text' ? p.text : ''))
    .filter(Boolean)
    .join('\n');
}

async function callGeminiCustomAPI(
  config: CustomApiRequestPayload,
  messages: ChatCompletionMessage[],
  options?: {
    jsonMode?: boolean;
    maxTokens?: number;
    signal?: AbortSignal;
  }
): Promise<string> {
  const baseUrl = normalizeCustomBaseUrl(config.baseUrl, 'gemini');
  await validateSafeHttpsUrl(baseUrl);

  const systemParts: string[] = [];
  const contents: Array<{
    role: 'user' | 'model';
    parts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    >;
  }> = [];

  for (const msg of messages) {
    if (msg.role === 'system') {
      systemParts.push(flattenTextParts(msg.content));
      continue;
    }
    const role: 'user' | 'model' = msg.role === 'assistant' ? 'model' : 'user';
    const parts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    > = [];
    if (typeof msg.content === 'string') {
      parts.push({ text: msg.content });
    } else {
      for (const part of msg.content) {
        if (part.type === 'text') {
          parts.push({ text: part.text });
        } else if (part.type === 'image_url') {
          const parsed = parseDataUrlImage(part.image_url.url);
          if (parsed) {
            parts.push({
              inlineData: { mimeType: parsed.mimeType, data: parsed.data },
            });
          }
        }
      }
    }
    if (parts.length > 0) {
      contents.push({ role, parts });
    }
  }

  const modelId = config.model.replace(/^models\//i, '');
  const endpoint = `${baseUrl}/models/${encodeURIComponent(modelId)}:generateContent`;

  const runOnce = async (useJsonMime: boolean): Promise<string> => {
    const controller = new AbortController();
    const onExt = () => controller.abort();
    options?.signal?.addEventListener('abort', onExt, { once: true });
    const timer = setTimeout(() => controller.abort(), 30000);

    try {
      const body: Record<string, unknown> = {
        contents,
        generationConfig: {
          ...(options?.maxTokens ? { maxOutputTokens: options.maxTokens } : {}),
          ...(useJsonMime ? { responseMimeType: 'application/json' } : {}),
        },
      };
      if (systemParts.length > 0) {
        body.systemInstruction = { parts: [{ text: systemParts.join('\n') }] };
      }

      const res = await fetch(endpoint, {
        method: 'POST',
        redirect: 'error',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
          'x-goog-api-key': config.apiKey,
        },
        body: JSON.stringify(body),
      });

      const raw = await res.text();
      if (!res.ok) {
        if (isHtmlPayload(raw)) throw new Error(`UPSTREAM_HTML HTTP ${res.status}`);
        throw new Error(`HTTP ${res.status}: ${raw.slice(0, 320)}`);
      }
      if (isHtmlPayload(raw)) throw new Error('UPSTREAM_HTML HTTP 200');

      const data = JSON.parse(raw) as {
        candidates?: Array<{
          content?: { parts?: Array<{ text?: string }> };
        }>;
      };
      const text = (data.candidates?.[0]?.content?.parts ?? [])
        .map((p) => (typeof p.text === 'string' ? p.text : ''))
        .join('')
        .trim();
      return text;
    } catch (err) {
      if (options?.signal?.aborted) throw new Error('CLIENT_ABORTED');
      throw err;
    } finally {
      clearTimeout(timer);
      options?.signal?.removeEventListener('abort', onExt);
    }
  };

  try {
    return await runOnce(Boolean(options?.jsonMode));
  } catch (err) {
    if (isClientAbortError(err, options?.signal)) throw new Error('CLIENT_ABORTED');
    const msg = err instanceof Error ? err.message : String(err);
    if (options?.jsonMode && msg.includes('HTTP 400')) {
      return await runOnce(false);
    }
    throw err;
  }
}

async function callAnthropicCustomAPI(
  config: CustomApiRequestPayload,
  messages: ChatCompletionMessage[],
  options?: {
    maxTokens?: number;
    signal?: AbortSignal;
  }
): Promise<string> {
  const baseUrl = normalizeCustomBaseUrl(config.baseUrl, 'anthropic');
  await validateSafeHttpsUrl(baseUrl);

  const systemParts: string[] = [];
  const anthropicMessages: Array<{
    role: 'user' | 'assistant';
    content:
      | string
      | Array<
          | { type: 'text'; text: string }
          | {
              type: 'image';
              source: { type: 'base64'; media_type: string; data: string };
            }
        >;
  }> = [];

  for (const msg of messages) {
    if (msg.role === 'system') {
      systemParts.push(flattenTextParts(msg.content));
      continue;
    }
    const role: 'user' | 'assistant' =
      msg.role === 'assistant' ? 'assistant' : 'user';
    if (typeof msg.content === 'string') {
      anthropicMessages.push({ role, content: msg.content });
    } else {
      const blocks: Array<
        | { type: 'text'; text: string }
        | {
            type: 'image';
            source: { type: 'base64'; media_type: string; data: string };
          }
      > = [];
      for (const part of msg.content) {
        if (part.type === 'text') {
          blocks.push({ type: 'text', text: part.text });
        } else if (part.type === 'image_url') {
          const parsed = parseDataUrlImage(part.image_url.url);
          if (parsed) {
            blocks.push({
              type: 'image',
              source: {
                type: 'base64',
                media_type: parsed.mimeType,
                data: parsed.data,
              },
            });
          }
        }
      }
      if (blocks.length > 0) {
        anthropicMessages.push({ role, content: blocks });
      }
    }
  }

  const controller = new AbortController();
  const onExt = () => controller.abort();
  options?.signal?.addEventListener('abort', onExt, { once: true });
  const timer = setTimeout(() => controller.abort(), 30000);

  try {
    const res = await fetch(`${baseUrl}/messages`, {
      method: 'POST',
      redirect: 'error',
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
        'x-api-key': config.apiKey,
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({
        model: config.model,
        max_tokens: options?.maxTokens ?? 400,
        ...(systemParts.length > 0 ? { system: systemParts.join('\n') } : {}),
        messages: anthropicMessages,
      }),
    });

    const raw = await res.text();
    if (!res.ok) {
      if (isHtmlPayload(raw)) throw new Error(`UPSTREAM_HTML HTTP ${res.status}`);
      throw new Error(`HTTP ${res.status}: ${raw.slice(0, 320)}`);
    }
    if (isHtmlPayload(raw)) throw new Error('UPSTREAM_HTML HTTP 200');

    const data = JSON.parse(raw) as {
      content?: Array<{ type?: string; text?: string }>;
    };
    return (data.content ?? [])
      .filter((b) => b.type === 'text' && typeof b.text === 'string')
      .map((b) => b.text!)
      .join('')
      .trim();
  } catch (err) {
    if (options?.signal?.aborted) throw new Error('CLIENT_ABORTED');
    throw err;
  } finally {
    clearTimeout(timer);
    options?.signal?.removeEventListener('abort', onExt);
  }
}

async function callOpenAICompatCustomAPI(
  config: CustomApiRequestPayload,
  messages: ChatCompletionMessage[],
  options?: {
    jsonMode?: boolean;
    maxTokens?: number;
    signal?: AbortSignal;
  }
): Promise<string> {
  const baseUrl = normalizeCustomBaseUrl(config.baseUrl, 'openai_compat');
  await validateSafeHttpsUrl(baseUrl);
  const endpoint = `${baseUrl}/chat/completions`;
  const headers = buildOpenAICompatHeaders(config.apiKey, baseUrl);
  const preferStreaming = /cheapllm\.shop/i.test(baseUrl);

  const runOnce = async (cfg: {
    useJsonFormat: boolean;
    useCompletionTokensField: boolean;
    foldSystemIntoUser: boolean;
    stream: boolean;
  }): Promise<string> => {
    const controller = new AbortController();
    const onExt = () => controller.abort();
    options?.signal?.addEventListener('abort', onExt, { once: true });
    const timer = setTimeout(
      () => controller.abort(),
      cfg.stream ? 65000 : 28000
    );

    try {
      let preparedMessages = messages;
      if (cfg.foldSystemIntoUser) {
        const sysText = messages
          .filter((m) => m.role === 'system')
          .map((m) => flattenTextParts(m.content))
          .join('\n');
        const rest = messages.filter((m) => m.role !== 'system');
        if (sysText && rest.length > 0 && rest[0].role === 'user') {
          const first = rest[0];
          const nextContent: ChatCompletionMessage['content'] =
            typeof first.content === 'string'
              ? `${sysText}\n\n${first.content}`
              : [{ type: 'text', text: sysText }, ...first.content];
          preparedMessages = [{ ...first, content: nextContent }, ...rest.slice(1)];
        }
      }

      const payload: Record<string, unknown> = {
        model: config.model,
        messages: preparedMessages,
        stream: cfg.stream,
      };
      if (cfg.useJsonFormat) {
        payload.response_format = { type: 'json_object' };
      }
      if (options?.maxTokens) {
        if (cfg.useCompletionTokensField) {
          payload.max_completion_tokens = options.maxTokens;
        } else {
          payload.max_tokens = options.maxTokens;
        }
      }

      const res = await fetch(endpoint, {
        method: 'POST',
        redirect: 'error',
        signal: controller.signal,
        headers: {
          ...headers,
          Accept: cfg.stream
            ? 'text/event-stream, application/json'
            : 'application/json',
        },
        body: JSON.stringify(payload),
      });

      const contentType = (res.headers.get('content-type') || '').toLowerCase();

      if (!res.ok) {
        const errBody = await res.text().catch(() => '');
        if (isHtmlPayload(errBody)) {
          throw new Error(`UPSTREAM_HTML HTTP ${res.status}`);
        }
        throw new Error(`HTTP ${res.status}: ${errBody.slice(0, 320)}`);
      }

      if (contentType.includes('text/event-stream') && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let sseBuffer = '';
        let accumulated = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          sseBuffer += decoder.decode(value, { stream: true });
          const lines = sseBuffer.split(/\r?\n/);
          sseBuffer = lines.pop() ?? '';
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line || !line.startsWith('data:')) continue;
            const dataStr = line.slice(5).trim();
            if (dataStr === '[DONE]') return accumulated.trim();
            try {
              const parsed = JSON.parse(dataStr) as {
                choices?: Array<{
                  delta?: { content?: string };
                  message?: { content?: string };
                }>;
              };
              const piece =
                parsed.choices?.[0]?.delta?.content ??
                parsed.choices?.[0]?.message?.content ??
                '';
              if (piece) accumulated += piece;
            } catch {
              // ignore heartbeat lines
            }
          }
        }
        return accumulated.trim();
      }

      const rawBody = await res.text();
      if (isHtmlPayload(rawBody)) throw new Error('UPSTREAM_HTML HTTP 200');
      const data = JSON.parse(rawBody) as {
        choices?: Array<{
          message?: {
            content?: string | Array<{ type?: string; text?: string }>;
          };
        }>;
      };
      const content = data.choices?.[0]?.message?.content;
      if (typeof content === 'string') return content.trim();
      if (Array.isArray(content)) {
        return content
          .map((p) => (typeof p.text === 'string' ? p.text : ''))
          .join('')
          .trim();
      }
      return '';
    } catch (err) {
      if (options?.signal?.aborted) throw new Error('CLIENT_ABORTED');
      throw err;
    } finally {
      clearTimeout(timer);
      options?.signal?.removeEventListener('abort', onExt);
    }
  };

  let useJsonFormat = Boolean(options?.jsonMode);
  let useCompletionTokensField = /^(?:o1|o3|o4|gpt-5)/i.test(config.model);
  let foldSystemIntoUser = false;
  let stream = preferStreaming;

  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      return await runOnce({
        useJsonFormat,
        useCompletionTokensField,
        foldSystemIntoUser,
        stream,
      });
    } catch (err) {
      if (isClientAbortError(err, options?.signal)) {
        throw new Error('CLIENT_ABORTED');
      }
      const msg = err instanceof Error ? err.message : String(err);

      // Automatic compatibility self-healing on HTTP 400
      if (msg.includes('HTTP 400') && attempt < 3) {
        let adjusted = false;
        if (
          useJsonFormat &&
          /response_format|json_object|json mode|not supported/i.test(msg)
        ) {
          useJsonFormat = false;
          adjusted = true;
        }
        if (
          !useCompletionTokensField &&
          /max_completion_tokens|unsupported parameter.*max_tokens/i.test(msg)
        ) {
          useCompletionTokensField = true;
          adjusted = true;
        }
        if (
          !foldSystemIntoUser &&
          /system.*not supported|developer.*role|role.*system/i.test(msg)
        ) {
          foldSystemIntoUser = true;
          adjusted = true;
        }
        if (!stream && /stream.*must be.*true|only streaming/i.test(msg)) {
          stream = true;
          adjusted = true;
        }
        if (adjusted) continue;
      }

      if (isFastRetryableError(err) && attempt < 2) {
        await sleep(500);
        continue;
      }
      throw err;
    }
  }

  throw new Error('Custom API request failed.');
}

async function callSystemAI(
  messages: ChatCompletionMessage[],
  language: LanguageMode,
  options?: {
    customApi?: CustomApiRequestPayload;
    jsonMode?: boolean;
    maxTokens?: number;
    idleTimeoutMs?: number;
    totalTimeoutMs?: number;
    signal?: AbortSignal;
  }
): Promise<string> {
  const custom = options?.customApi;
  if (custom) {
    if (custom.provider === 'gemini') {
      return callGeminiCustomAPI(custom, messages, {
        jsonMode: options?.jsonMode,
        maxTokens: options?.maxTokens,
        signal: options?.signal,
      });
    }
    if (custom.provider === 'anthropic') {
      return callAnthropicCustomAPI(custom, messages, {
        maxTokens: options?.maxTokens,
        signal: options?.signal,
      });
    }
    return callOpenAICompatCustomAPI(custom, messages, {
      jsonMode: options?.jsonMode,
      maxTokens: options?.maxTokens,
      signal: options?.signal,
    });
  }

  if (options?.customApi) {
    // handled above
  }

  const hasCheapLlmKey = Boolean(
    (process.env.CHEAPLLM_API_KEY || '').trim()
  );
  if (hasCheapLlmKey) {
    return callCheapLLM(messages, language, options);
  }

  const serverGeminiKey = sanitizeApiKeyInput(process.env.GEMINI_API_KEY);
  if (serverGeminiKey) {
    return callGeminiCustomAPI(
      {
        apiKey: serverGeminiKey,
        baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
        provider: 'gemini',
        model: sanitizeEnvModel(process.env.GEMINI_MODEL || 'gemini-2.5-flash'),
        serviceName: 'Google Gemini (Server)',
      },
      messages,
      {
        jsonMode: options?.jsonMode,
        maxTokens: options?.maxTokens,
        signal: options?.signal,
      }
    );
  }

  return callCheapLLM(messages, language, options);
}

/**
 * Deterministic fallback parser if the upstream LLM is unreachable/slow,
 * covering everyday Indian & English items + Hindi/Hinglish/English times.
 */
function fallbackParseNaturalText(
  text: string,
  defaultTime24h: string
): BioLogEntry[] {
  const lower = text.toLowerCase();
  const segments = text
    .split(/,|;|\band\b|\baur\b|और|\n|\|•|\u2022/i)
    .map((s) => s.trim())
    .filter(Boolean);

  const patterns: Array<{ key: string; regex: RegExp; label: string }> = [
    { key: 'ppi_antacid', regex: /pan-?d|pantop|omeprazole|rabeprazole|aciloc|पैन-?डी|पैंटॉप/i, label: 'Pan-D' },
    { key: 'antacid_tablet', regex: /gelusil|digene|eno|antacid|जेलुसिल|डाइजीन|एंटासिड|इनो/i, label: 'Antacid' },
    { key: 'green_tea', regex: /green\s*tea|matcha|ग्रीन\s*टी/i, label: 'Green Tea' },
    { key: 'chai_tea', regex: /\bchai\b|\btea\b|चाय/i, label: 'Masala Chai' },
    { key: 'coffee', regex: /coffee|espresso|latte|कॉफ़ी|कॉफी/i, label: 'Coffee' },
    { key: 'multivitamin', regex: /multivitamin|vitamin\b|becadexamin|supradyn|b-?complex|मल्टीविटामिन|विटामिन/i, label: 'Multivitamin' },
    { key: 'iron_supplement', regex: /\biron\b|ferrous|fefol|आयरन/i, label: 'Iron' },
    { key: 'calcium_vitd', regex: /calcium|shelcal|कैल्शियम/i, label: 'Calcium D3' },
    { key: 'soft_drink', regex: /\bcola\b|coke|pepsi|thums|soda|cold drink|soft drink|कोला|कोल्ड ड्रिंक/i, label: 'Cola' },
    { key: 'ayurvedic_turmeric', regex: /turmeric|haldi|curcumin|हल्दी/i, label: 'Turmeric' },
    { key: 'ashwagandha', regex: /ashwagandha|अश्वगंधा/i, label: 'Ashwagandha' },
    { key: 'painkiller_nsaid', regex: /ibuprofen|combiflam|brufen|diclofenac|painkiller|aspirin|दर्द की दवा/i, label: 'Painkiller' },
    { key: 'citrus_vitc', regex: /lemon|orange|amla|vit\s*c|vitamin\s*c|nimbu|नींबू|आंवला|संतरा/i, label: 'Vitamin C / Citrus' },
    { key: 'dairy_milk', regex: /\bmilk\b|doodh|curd|dahi|paneer|chaas|buttermilk|yogurt|दूध|दही|छाछ/i, label: 'Milk / Dairy' },
    { key: 'magnesium', regex: /magnesium|मैग्नीशियम/i, label: 'Magnesium' },
    { key: 'custom_med', regex: /paracetamol|dolo|crocin|tablet|pill|capsule|syrup|दवा|गोली/i, label: 'Medicine' },
    { key: 'custom_beverage', regex: /\bwater\b|paani|juice|coconut\s*water|soup|smoothie|पानी|जूस/i, label: 'Drink' },
    { key: 'custom_food', regex: /\broti\b|chapati|dal|rice|chawal|khichdi|poha|oats|idli|dosa|egg|bread|toast|salad|fruit|apple|banana|breakfast|lunch|dinner|रोटी|दाल|चावल|खिचड़ी|नाश्ता|खाना/i, label: 'Meal / Food' },
  ];

  const extractTime = (segment: string, fallback: string): string => {
    const timeMatch = segment.match(/(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje|बजे)?/i);
    if (timeMatch) {
      let h = Number(timeMatch[1]);
      const m = timeMatch[2] ? Number(timeMatch[2]) : 0;
      const suffix = (timeMatch[3] || '').toLowerCase();
      if (h <= 23 && m <= 59) {
        if (suffix === 'pm' && h < 12) h += 12;
        else if (suffix === 'am' && h === 12) h = 0;
        else if (/dopahar|दोपहर|shaam|शाम|raat|रात|evening|night|dinner/i.test(segment) && h < 12) {
          h += 12;
        }
        return sanitizeTime24h(`${h}:${String(m).padStart(2, '0')}`);
      }
    }
    if (/subah|morning|breakfast|सुबह|नाश्ता/i.test(segment)) return '08:30';
    if (/dopahar|lunch|afternoon|दोपहर/i.test(segment)) return '13:00';
    if (/shaam|evening|शाम/i.test(segment)) return '17:00';
    if (/raat|night|dinner|bedtime|रात/i.test(segment)) return '21:00';
    return fallback;
  };

  const extractQuantity = (segment: string): string | undefined => {
    const qtyMatch = segment.match(
      /(\d+(?:\.\d+)?|\b(?:half|one|two|three|ek|do|teen|aadha|एक|दो|तीन|आधा)\b)\s*(cups?|glasses?|bowls?|plates?|rotis?|chapatis?|tablets?|tabs?|pills?|capsules?|caps?|spoons?|tbsp|tsp|slices?|eggs?|ml|mg|g|gm|kg|l|कप|गिलास|कटोरी|रोटी|गोली|चम्मच)\b/i
    );
    return qtyMatch ? qtyMatch[0].trim().slice(0, 60) : undefined;
  };

  const extractMethod = (segment: string): string | undefined => {
    const hints: string[] = [];
    if (/warm\s*water|hot\s*water|garam\s*paani|गुनगुने\s*पानी|गर्म\s*पानी/i.test(segment)) {
      hints.push('with warm water');
    } else if (/cold\s*water|water|paani|पानी/i.test(segment)) {
      hints.push('with water');
    }
    if (/with\s*milk|doodh\s*ke\s*saath|दूध\s*के\s*साथ/i.test(segment)) {
      hints.push('with milk');
    }
    if (/without\s*sugar|no\s*sugar|bina\s*cheeni|बिना\s*चीनी/i.test(segment)) {
      hints.push('no sugar');
    }
    if (/boiled|steamed|roasted|fried|grilled|chewed|उबला|भुना/i.test(segment)) {
      const m = segment.match(/boiled|steamed|roasted|fried|grilled|chewed|उबला|भुना/i);
      if (m) hints.push(m[0].toLowerCase());
    }
    if (hints.length === 0) return undefined;
    return Array.from(new Set(hints)).join(', ').slice(0, 100);
  };

  const results: BioLogEntry[] = [];
  const seen = new Set<string>();
  let lastTime = defaultTime24h;

  for (const seg of segments) {
    const segTime = extractTime(seg, lastTime);
    lastTime = segTime;
    const stomach: StomachState = /khali pet|empty|खाली पेट|before breakfast|before meal/i.test(seg)
      ? 'empty'
      : /with food|with meal|के साथ|ke saath/i.test(seg)
        ? 'with_food'
        : 'after_food';
    const quantity = extractQuantity(seg);
    const method = extractMethod(seg);

    for (const p of patterns) {
      if (p.regex.test(seg) && CATALOG[p.key] && !seen.has(`${p.key}_${segTime}`)) {
        seen.add(`${p.key}_${segTime}`);
        results.push({
          id: `log_${Date.now()}_${results.length}`,
          itemKey: p.key,
          customLabel: p.label,
          ...(quantity ? { quantity } : {}),
          ...(method ? { method } : {}),
          time24h: segTime,
          stomachState: stomach,
          source: 'ai_text',
        });
        break;
      }
    }
  }

  if (results.length === 0) {
    const t = extractTime(lower, defaultTime24h);
    const stomach: StomachState = /khali pet|empty|खाली पेट/i.test(lower)
      ? 'empty'
      : 'after_food';
    const quantity = extractQuantity(text);
    const method = extractMethod(text);
    for (const p of patterns) {
      if (p.regex.test(text) && CATALOG[p.key]) {
        results.push({
          id: `log_${Date.now()}_${results.length}`,
          itemKey: p.key,
          customLabel: p.label,
          ...(quantity ? { quantity } : {}),
          ...(method ? { method } : {}),
          time24h: t,
          stomachState: stomach,
          source: 'ai_text',
        });
      }
    }
  }

  return results;
}

function formatAIError(
  err: unknown,
  language: LanguageMode = 'hinglish',
  usingCustomApi = false,
  aiName = 'Sam'
): { status: number; code: AIServiceError['code']; message: string } {
  const safeAiName = sanitizeAiName(aiName);
  if (err instanceof AIServiceError) {
    return { status: err.status, code: err.code, message: err.message };
  }

  const msg = err instanceof Error ? err.message : String(err);

  if (
    msg.includes('401') ||
    msg.includes('403') ||
    msg.includes('Unauthorized') ||
    msg.includes('invalid_api_key') ||
    msg.includes('API_KEY_INVALID') ||
    msg.includes('authentication_error') ||
    /api key not valid|invalid api key|incorrect api key/i.test(msg)
  ) {
    return {
      status: usingCustomApi ? 401 : 502,
      code: 'AUTH_ERROR',
      message: usingCustomApi
        ? language === 'hindi'
          ? 'आपकी Custom API Key अमान्य या अनधिकृत है। कृपया Settings में जाकर अपनी key जांचें और फिर से Verify करें।'
          : language === 'hinglish'
            ? 'Aapki Custom API key invalid ya unauthorized hai. Kripya Settings mein key check karke dobara Verify karein.'
            : 'Your Custom API key was rejected (401/403). Please check your key in Settings and verify again.'
        : language === 'hindi'
          ? 'AI सेवा से प्रमाणीकरण नहीं हो सका। कृपया थोड़ी देर बाद प्रयास करें।'
          : language === 'hinglish'
            ? 'AI service authentication fail ho gaya. Kripya thodi der baad try karein.'
            : 'Could not authenticate with the AI service. Please try again shortly.',
    };
  }

  if (
    usingCustomApi &&
    (msg.includes('404') ||
      /model.*not found|does not exist|invalid model/i.test(msg))
  ) {
    return {
      status: 400,
      code: 'MODEL_NOT_FOUND',
      message:
        language === 'hindi'
          ? 'चुना गया मॉडल इस Custom API पर उपलब्ध नहीं है। कृपया Settings में कोई दूसरा मॉडल चुनें।'
          : language === 'hinglish'
            ? 'Selected model is Custom API par available nahi hai. Kripya Settings mein koi doosra model select karein.'
            : 'The selected model was not found on your Custom API. Please pick another model in Settings.',
    };
  }

  if (
    /image_url|vision|multimodal|does not support image|content.*must be.*string/i.test(
      msg
    )
  ) {
    return {
      status: 400,
      code: 'VISION_UNSUPPORTED',
      message:
        language === 'hindi'
          ? 'अभी यह AI मॉडल फोटो स्कैन सपोर्ट नहीं करता। कृपया "लिखें / बोलें" या "क्विक टैप" से दवा या भोजन जोड़ें।'
          : language === 'hinglish'
            ? 'Yeh AI model abhi photo scan support nahi karta. Kripya "Type / Voice" ya "Quick Tap" se item add karein.'
            : 'The active AI model does not support photo scanning right now. Please add your item using Type / Voice or Quick Tap.',
    };
  }

  if (msg.includes('429') || msg.includes('rate_limit') || msg.includes('quota')) {
    return {
      status: 429,
      code: 'RATE_LIMIT',
      message: usingCustomApi
        ? language === 'hindi'
          ? 'आपकी Custom API पर रेट-लिमिट या कोटा समाप्त हो गया है। कृपया कुछ सेकंड बाद प्रयास करें या दूसरा मॉडल चुनें।'
          : language === 'hinglish'
            ? 'Aapki Custom API par rate-limit ya quota hit ho gaya hai. Kuch second baad try karein ya doosra model chunein.'
            : 'Your Custom API hit a rate limit or quota cap (429). Retry shortly or switch models in Settings.'
        : language === 'hindi'
          ? 'अभी AI सर्वर पर अधिक अनुरोध आ रहे हैं। कृपया कुछ सेकंड बाद दोबारा प्रयास करें।'
          : language === 'hinglish'
            ? 'Abhi AI server par thoda zyada load hai. Kripya kuch second baad dobara try karein.'
            : 'The AI service is busy right now. Please retry in a few seconds.',
    };
  }

  if (isTimeoutOrTransientError(err)) {
    return {
      status: 503,
      code: 'TRANSIENT',
      message:
        language === 'hindi'
          ? 'AI सर्वर अभी थोड़ा धीमा चल रहा है। कृपया कुछ सेकंड बाद दोबारा प्रयास करें।'
          : language === 'hinglish'
            ? 'AI server abhi thoda slow chal raha hai. Kripya kuch second baad dobara try karein.'
            : 'The AI server is responding slowly right now. Please retry in a few seconds.',
    };
  }

  return {
    status: 502,
    code: 'UPSTREAM_ERROR',
    message:
      language === 'hindi'
        ? `अभी ${safeAiName} से उत्तर प्राप्त नहीं हो सका। कृपया थोड़ी देर बाद दोबारा प्रयास करें।`
        : language === 'hinglish'
          ? `${safeAiName} abhi respond nahi kar pa raha hai. Kripya thodi der baad dobara try karein.`
          : `Could not get a response from ${safeAiName} right now. Please try again in a moment.`,
  };
}

function sanitizePredictedLevel(
  raw: unknown,
  fallback: PredictedHealthLevel
): PredictedHealthLevel {
  if (raw === 'optimal' || raw === 'caution' || raw === 'alert') return raw;
  return fallback;
}

function sanitizeOrganId(raw: unknown): OrganId | null {
  if (raw === 'brain' || raw === 'stomach' || raw === 'gut' || raw === 'liver') {
    return raw;
  }
  return null;
}

async function runAIScheduleAnalysis(params: {
  logs: BioLogEntry[];
  userProfile: UserProfile;
  language: LanguageMode;
  aiName: string;
  currentTime24h: string;
  customApi?: CustomApiRequestPayload;
  signal?: AbortSignal;
}): Promise<{
  correctedSchedule: CorrectedScheduleItem[];
  predictedHealthStatus: PredictedHealthStatus;
}> {
  const { logs, userProfile, language, aiName, currentTime24h, customApi, signal } =
    params;
  const safeLogs = logs.filter((l) => l && (CATALOG[l.itemKey] || l.customLabel)).slice(0, 45);
  const actualAnalysis = analyzeBioTimeline(safeLogs, [], language, aiName);
  const fallbackCorrected = buildCorrectedScheduleFallback(safeLogs, language);
  const fallbackStatus = predictCurrentHealthStatus(
    safeLogs,
    actualAnalysis,
    currentTime24h,
    language
  );

  if (safeLogs.length === 0) {
    return {
      correctedSchedule: [],
      predictedHealthStatus: fallbackStatus,
    };
  }

  const profileNote = [
    userProfile.name ? `Name: ${userProfile.name}` : '',
    userProfile.age ? `Age: ${userProfile.age}` : '',
    userProfile.gender ? `Gender: ${userProfile.gender}` : '',
    userProfile.healthNotes ? `Notes: ${userProfile.healthNotes}` : '',
  ]
    .filter(Boolean)
    .join(', ');

  const entriesPayload = safeLogs.map((l) => ({
    id: l.id,
    item: l.customLabel || CATALOG[l.itemKey]?.shortName || l.itemKey,
    category: CATALOG[l.itemKey]?.category || 'Food',
    quantity: l.quantity || '',
    method: l.method || '',
    time24h: l.time24h,
    stomachState: l.stomachState,
  }));

  const targetLangLabel =
    language === 'hindi'
      ? 'Devanagari Hindi (हिन्दी)'
      : language === 'hinglish'
        ? 'friendly Hinglish'
        : 'clear English';

  const systemInstruction = `You analyze EVERY food, drink, medicine, supplement, and herb entry regardless of when or how it was consumed, predict the user's CURRENT health status right now, and generate an AI-corrected schedule.
User: ${profileNote || 'Default user'}. Current time: ${currentTime24h}.
Return STRICT JSON ONLY:
{"predictedHealthStatus":{"level":"optimal|caution|alert","label":"2-4 word status for top bar","detail":"1 concise sentence about current predicted status","focusOrgan":"brain|stomach|gut|liver|null","score":85},"corrections":[{"id":"exact_log_id","correctedTime24h":"HH:MM","correctedStomachState":"empty|with_food|after_food","reason":"short 1-sentence reason"}]}
Rules:
1. Analyze ALL entries together (timing clashes, empty stomach irritants, tea/coffee near iron/meals, late-night caffeine/heavy food, acid/spicy/citrus/dairy pairings, dosage & method).
2. Keep EVERY item from the input in "corrections" with its exact "id". Only adjust time or stomachState when safer or better absorbed; keep safe entries unchanged.
3. Write label, detail, and reason in ${targetLangLabel}. Keep label short (<= 28 chars) so it fits cleanly in a mobile top bar.`;

  try {
    const rawText = await callSystemAI(
      [
        { role: 'system', content: systemInstruction },
        { role: 'user', content: JSON.stringify({ entries: entriesPayload }) },
      ],
      language,
      {
        customApi,
        jsonMode: true,
        maxTokens: 650,
        idleTimeoutMs: customApi ? 20000 : 12000,
        totalTimeoutMs: customApi ? 45000 : 22000,
        signal,
      }
    );

    const parsed = parseJsonSafely<{
      predictedHealthStatus?: {
        level?: string;
        label?: string;
        detail?: string;
        focusOrgan?: string | null;
        score?: number;
      };
      corrections?: Array<{
        id?: string;
        correctedTime24h?: string;
        correctedStomachState?: string;
        reason?: string;
      }>;
    }>(rawText, {});

    const aiCorrById = new Map<
      string,
      { correctedTime24h: string; correctedStomachState: StomachState; reason: string }
    >();
    for (const c of parsed.corrections ?? []) {
      if (c && typeof c.id === 'string' && c.id.trim()) {
        aiCorrById.set(c.id.trim(), {
          correctedTime24h: sanitizeTime24h(c.correctedTime24h),
          correctedStomachState: sanitizeStomachState(c.correctedStomachState),
          reason:
            typeof c.reason === 'string' && c.reason.trim()
              ? c.reason.trim().slice(0, 180)
              : '',
        });
      }
    }

    // Merge AI corrections onto fallback baseline, preserving every entry
    const mergedCorrected: CorrectedScheduleItem[] = fallbackCorrected.map((baseItem) => {
      const aiItem = aiCorrById.get(baseItem.id);
      if (!aiItem) return baseItem;

      // If deterministic engine flagged a change for this item and AI left it untouched, keep the safe engine fix
      const aiChanged =
        aiItem.correctedTime24h !== baseItem.originalTime24h ||
        aiItem.correctedStomachState !== baseItem.originalStomachState;

      if (baseItem.changed && !aiChanged) {
        return baseItem;
      }

      const nextTime = aiItem.correctedTime24h;
      const nextStomach = aiItem.correctedStomachState;
      const changed =
        nextTime !== baseItem.originalTime24h ||
        nextStomach !== baseItem.originalStomachState;

      return {
        ...baseItem,
        correctedTime24h: nextTime,
        correctedStomachState: nextStomach,
        changed,
        reason: aiItem.reason || baseItem.reason,
      };
    });

    // Verify merged schedule doesn't introduce deterministic conflicts; if it does, fallback cleanly
    const simulatedMergedLogs: BioLogEntry[] = safeLogs.map((l) => {
      const m = mergedCorrected.find((c) => c.id === l.id);
      return m
        ? {
            ...l,
            time24h: m.correctedTime24h,
            stomachState: m.correctedStomachState,
          }
        : l;
    });
    const mergedConflicts = analyzeBioTimeline(
      simulatedMergedLogs,
      [],
      language,
      aiName
    ).conflicts.length;
    const finalCorrected = (
      mergedConflicts > 0 ? fallbackCorrected : mergedCorrected
    ).sort((a, b) => timeToMinutes(a.correctedTime24h) - timeToMinutes(b.correctedTime24h));

    const aiStatus = parsed.predictedHealthStatus;
    const safeScore =
      typeof aiStatus?.score === 'number' && Number.isFinite(aiStatus.score)
        ? Math.max(15, Math.min(100, Math.round(aiStatus.score)))
        : fallbackStatus.score;

    const finalStatus: PredictedHealthStatus = {
      level: sanitizePredictedLevel(aiStatus?.level, fallbackStatus.level),
      label:
        typeof aiStatus?.label === 'string' && aiStatus.label.trim()
          ? aiStatus.label.trim().slice(0, 38)
          : fallbackStatus.label,
      detail:
        typeof aiStatus?.detail === 'string' && aiStatus.detail.trim()
          ? aiStatus.detail.trim().slice(0, 220)
          : fallbackStatus.detail,
      focusOrgan:
        aiStatus?.focusOrgan !== undefined
          ? sanitizeOrganId(aiStatus.focusOrgan)
          : fallbackStatus.focusOrgan,
      score: safeScore,
      source: 'ai',
    };

    return {
      correctedSchedule: finalCorrected,
      predictedHealthStatus: finalStatus,
    };
  } catch (err) {
    if (isClientAbortError(err, signal)) {
      throw err;
    }
    return {
      correctedSchedule: fallbackCorrected,
      predictedHealthStatus: fallbackStatus,
    };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  // Lightweight JSON health endpoint
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  // 0. Verify user-supplied Custom API key, auto-identify service, and fetch live models
  const handleVerifyCustomApi = async (req: Request, res: Response) => {
    const language = sanitizeLanguage(req.body?.language);
    const clientAbort = createClientAbortController(req, res);
    try {
      const apiKey = sanitizeApiKeyInput(
        req.body?.apiKey ?? req.header('x-ai-api-key')
      );
      const baseUrl =
        typeof req.body?.baseUrl === 'string'
          ? req.body.baseUrl.trim().slice(0, 400)
          : '';
      const preferredModel =
        typeof req.body?.preferredModel === 'string'
          ? req.body.preferredModel.trim().slice(0, 180)
          : typeof req.body?.model === 'string'
            ? req.body.model.trim().slice(0, 180)
            : undefined;

      if (!apiKey) {
        res.status(400).json({
          verified: false,
          error:
            language === 'hindi'
              ? 'कृपया सत्यापन के लिए अपनी API Key दर्ज करें।'
              : language === 'hinglish'
                ? 'Kripya verify karne ke liye apni API key enter karein.'
                : 'Please enter an API key to verify.',
        });
        return;
      }

      const verifiedResult = await verifyAndDiscoverCustomApi(
        apiKey,
        baseUrl,
        preferredModel,
        clientAbort.signal
      );

      if (clientAbort.signal.aborted || res.writableEnded) return;
      res.json(verifiedResult);
    } catch (err) {
      if (isClientAbortError(err, clientAbort.signal) || res.writableEnded) {
        if (!res.writableEnded) res.status(499).end();
        return;
      }
      const formatted = formatAIError(err, language, true);
      res.status(formatted.status).json({
        verified: false,
        code: formatted.code,
        error: formatted.message,
      });
    } finally {
      clientAbort.cleanup();
    }
  };

  app.post('/api/custom-api/verify', handleVerifyCustomApi);
  app.post('/api/verify-provider', handleVerifyCustomApi);

  // 1. Parse natural multilingual / multi-format text into structured BioLogEntry[] + AI reply
  app.post('/api/parse-text', async (req, res) => {
    const language = sanitizeLanguage(req.body?.language);
    const aiName = sanitizeAiName(req.body?.aiName);
    const customApi = sanitizeCustomApiPayload(req.body?.customApi);
    const clientAbort = createClientAbortController(req, res);
    try {
      const {
        text,
        currentLogs = [],
        currentTime24h = '09:00',
      } = req.body as {
        text?: string;
        currentLogs?: BioLogEntry[];
        currentTime24h?: string;
      };

      if (!text || typeof text !== 'string' || !text.trim()) {
        res.status(400).json({ error: 'Please enter what you ate or took.' });
        return;
      }

      const safeText = text.trim().slice(0, 2000);
      const safeCurrentTime = sanitizeTime24h(currentTime24h);
      const safeLogs = Array.isArray(currentLogs) ? currentLogs.slice(-60) : [];
      const compactCatalog = getCompactCatalogPrompt();

      const extractSystemInstruction = `You organize ANY format or ANY language of daily food, drink, medicine, supplement, or herb notes into clean structured JSON ONLY:
{"entries":[{"itemKey":"...","customLabel":"clean item name","quantity":"exact amount/dose or empty string","method":"how taken/prepared (e.g. with warm water, boiled, no sugar, chewed) or empty string","time24h":"HH:MM","stomachState":"empty|with_food|after_food"}],"summaryReply":"short 1-2 sentence confirmation in ${
        language === 'hindi' ? 'Devanagari Hindi' : language === 'hinglish' ? 'Hinglish' : 'English'
      }","unmatchedNote":""}
Rules:
1. Extract EVERY food, meal, drink, medicine, vitamin, or herb mentioned (never skip regular meals—use custom_food, custom_beverage, custom_med, custom_supplement, custom_ayurveda, or dairy_milk when no specific active key matches).
2. Allowed itemKey values: ${compactCatalog}
3. Capture "what" in customLabel (translated cleanly if needed), "how much" in quantity (e.g. "2 rotis", "1 cup", "500 mg", "1 bowl"), "how" in method (e.g. "with warm water", "steamed", "before breakfast"), and "when" in 24h time24h.
4. Interpret times in any language (subah/morning=08:30, lunch/dopahar=13:00, shaam/evening=17:00, dinner/raat=20:30, bedtime=22:00, now/abhi=${safeCurrentTime}; default ${safeCurrentTime}).
5. Detect stomachState: empty stomach/khali pet/before meal="empty", during/with meal="with_food", else "after_food". Keep JSON compact and valid.`;

      const isCreatorQuery = isCreatorQuestion(safeText);
      let validNewEntries: BioLogEntry[] = [];
      let unmatchedNote = '';
      let summaryReply = '';

      try {
        const rawExtractText = await callSystemAI(
          [
            { role: 'system', content: extractSystemInstruction },
            { role: 'user', content: safeText },
          ],
          language,
          {
            customApi,
            jsonMode: true,
            maxTokens: 520,
            idleTimeoutMs: 25000,
            totalTimeoutMs: 75000,
            signal: clientAbort.signal,
          }
        );

        const parsedJson = parseJsonSafely<{
          entries?: Array<{
            itemKey?: string;
            customLabel?: string;
            quantity?: string;
            method?: string;
            time24h?: string;
            stomachState?: string;
          }>;
          summaryReply?: string;
          unmatchedNote?: string;
        }>(rawExtractText, { entries: [] });

        unmatchedNote =
          typeof parsedJson.unmatchedNote === 'string'
            ? parsedJson.unmatchedNote.trim().slice(0, 120)
            : '';
        summaryReply =
          typeof parsedJson.summaryReply === 'string'
            ? parsedJson.summaryReply.trim().slice(0, 260)
            : '';

        validNewEntries = (parsedJson.entries ?? [])
          .filter((e) => e && (Boolean(e.customLabel?.trim()) || Boolean(e.itemKey && CATALOG[e.itemKey])))
          .slice(0, 20)
          .map((e, idx) => {
            const safeKey =
              e.itemKey && CATALOG[e.itemKey] ? e.itemKey : 'custom_food';
            const cleanQuantity =
              typeof e.quantity === 'string' ? e.quantity.trim().slice(0, 60) : '';
            const cleanMethod =
              typeof e.method === 'string' ? e.method.trim().slice(0, 100) : '';
            return {
              id: `log_${Date.now()}_${idx}`,
              itemKey: safeKey,
              customLabel:
                e.customLabel?.trim().slice(0, 70) || CATALOG[safeKey].shortName,
              ...(cleanQuantity ? { quantity: cleanQuantity } : {}),
              ...(cleanMethod ? { method: cleanMethod } : {}),
              time24h: sanitizeTime24h(e.time24h || safeCurrentTime),
              stomachState: sanitizeStomachState(e.stomachState),
              source: 'ai_text',
            };
          });
      } catch (err) {
        if (isClientAbortError(err, clientAbort.signal)) {
          if (!res.writableEnded) res.status(499).end();
          return;
        }
        validNewEntries = fallbackParseNaturalText(safeText, safeCurrentTime);
        if (validNewEntries.length === 0 && !isCreatorQuery) {
          throw err;
        }
      }

      if (clientAbort.signal.aborted || res.writableEnded) return;

      const userProfile = sanitizeUserProfile(req.body?.userProfile);
      const combinedLogs = [...safeLogs, ...validNewEntries];
      const analysis = analyzeBioTimeline(combinedLogs, [], language, aiName);

      const scheduleInsight = await runAIScheduleAnalysis({
        logs: combinedLogs,
        userProfile,
        language,
        aiName,
        currentTime24h: safeCurrentTime,
        customApi,
        signal: clientAbort.signal,
      });

      if (clientAbort.signal.aborted || res.writableEnded) return;

      let coachReply = analysis.coachSummary;
      if (validNewEntries.length === 0 && isCreatorQuery) {
        coachReply = getCreatorReplyText(language);
      } else if (validNewEntries.length > 0 && summaryReply && analysis.conflicts.length === 0) {
        coachReply = summaryReply;
      } else if (validNewEntries.length === 0 && unmatchedNote) {
        coachReply =
          language === 'hindi'
            ? `मैंने आपकी बात पढ़ी, लेकिन कोई आइटम पहचान में नहीं आया (${unmatchedNote})। ऐसे लिखकर देखें: "सुबह 8 बजे 1 पैन-डी गुनगुने पानी से, 1:30 पर 2 रोटी दाल"।`
            : language === 'hinglish'
              ? `Maine aapki baat suni, par koi item match nahi hua (${unmatchedNote}). Try karein: "Subah 8 baje 1 Gelusil, 8:30 pe 1 cup chai, lunch mein 2 roti dal".`
              : `I read your note, but could not organize an item from it (${unmatchedNote}). Try entering what you ate or took with amounts and times.`;
      }

      res.json({
        addedEntries: validNewEntries,
        coachReply,
        correctedSchedule: scheduleInsight.correctedSchedule,
        predictedHealthStatus: scheduleInsight.predictedHealthStatus,
      });
    } catch (err) {
      if (isClientAbortError(err, clientAbort.signal) || res.writableEnded) {
        if (!res.writableEnded) res.status(499).end();
        return;
      }
      const formatted = formatAIError(err, language, Boolean(customApi), aiName);
      res
        .status(formatted.status)
        .json({ code: formatted.code, error: formatted.message });
    } finally {
      clientAbort.cleanup();
    }
  });

  // 1b. Analyze any set of entries and return AI-corrected schedule + predicted current health status
  app.post('/api/analyze-schedule', async (req, res) => {
    const language = sanitizeLanguage(req.body?.language);
    const aiName = sanitizeAiName(req.body?.aiName);
    const userProfile = sanitizeUserProfile(req.body?.userProfile);
    const customApi = sanitizeCustomApiPayload(req.body?.customApi);
    const clientAbort = createClientAbortController(req, res);
    try {
      const { currentLogs = [], currentTime24h = '09:00' } = req.body as {
        currentLogs?: BioLogEntry[];
        currentTime24h?: string;
      };
      const safeLogs = Array.isArray(currentLogs) ? currentLogs.slice(-60) : [];
      const safeCurrentTime = sanitizeTime24h(currentTime24h);

      const result = await runAIScheduleAnalysis({
        logs: safeLogs,
        userProfile,
        language,
        aiName,
        currentTime24h: safeCurrentTime,
        customApi,
        signal: clientAbort.signal,
      });

      if (clientAbort.signal.aborted || res.writableEnded) return;
      res.json(result);
    } catch (err) {
      if (isClientAbortError(err, clientAbort.signal) || res.writableEnded) {
        if (!res.writableEnded) res.status(499).end();
        return;
      }
      const formatted = formatAIError(err, language, Boolean(customApi), aiName);
      res
        .status(formatted.status)
        .json({ code: formatted.code, error: formatted.message });
    } finally {
      clientAbort.cleanup();
    }
  });

  // 2. Scan medicine strip / Ayurvedic bottle / supplement label image
  app.post('/api/scan-strip', async (req, res) => {
    const language = sanitizeLanguage(req.body?.language);
    const aiName = sanitizeAiName(req.body?.aiName);
    const customApi = sanitizeCustomApiPayload(req.body?.customApi);
    const clientAbort = createClientAbortController(req, res);
    try {
      const {
        imageBase64,
        mimeType = 'image/jpeg',
        time24h = '09:00',
      } = req.body as {
        imageBase64?: string;
        mimeType?: string;
        time24h?: string;
      };

      if (!imageBase64 || typeof imageBase64 !== 'string') {
        res
          .status(400)
          .json({ error: 'Image data is required for strip OCR scanning.' });
        return;
      }

      if (imageBase64.length > 10_000_000) {
        res.status(413).json({ error: 'Image file is too large.' });
        return;
      }

      const safeMime = sanitizeImageMimeType(mimeType);
      const compactCatalog = getCompactCatalogPrompt();

      const ocrSystemInstruction = `Medicine/supplement label OCR extractor. Return ONLY compact JSON:
{"matched":boolean,"itemKey":"...","productName":"...","detectedIngredients":["..."],"recommendedStomachState":"empty|with_food|after_food","summaryNote":"short 1 sentence"}
Allowed itemKey: ${compactCatalog}. If not recognizable, set matched:false.`;

      const ocrUserText = `Identify the product in this image and reply in strict JSON. Write summaryNote in ${
        language === 'hindi'
          ? 'Devanagari Hindi'
          : language === 'hinglish'
            ? 'Hinglish'
            : 'English'
      }.`;

      const rawOcrText = await callSystemAI(
        [
          { role: 'system', content: ocrSystemInstruction },
          {
            role: 'user',
            content: [
              { type: 'text', text: ocrUserText },
              {
                type: 'image_url',
                image_url: { url: `data:${safeMime};base64,${imageBase64}` },
              },
            ],
          },
        ],
        language,
        {
          customApi,
          jsonMode: true,
          maxTokens: 200,
          idleTimeoutMs: 30000,
          totalTimeoutMs: 90000,
          signal: clientAbort.signal,
        }
      );

      if (clientAbort.signal.aborted || res.writableEnded) return;

      const ocrData = parseJsonSafely<{
        matched: boolean;
        itemKey: string;
        productName: string;
        detectedIngredients: string[];
        recommendedStomachState: string;
        summaryNote: string;
      }>(rawOcrText, {
        matched: false,
        itemKey: '',
        productName: '',
        detectedIngredients: [],
        recommendedStomachState: 'after_food',
        summaryNote: '',
      });

      if (!ocrData.matched || !CATALOG[ocrData.itemKey]) {
        res.json({
          matched: false,
          summaryNote:
            ocrData.summaryNote ||
            (language === 'hindi'
              ? 'इस फोटो में कोई दवा की पट्टी या सप्लीमेंट लेबल साफ नहीं दिखा। कृपया अच्छी रोशनी में दोबारा फोटो लें या टाइप करके जोड़ें।'
              : language === 'hinglish'
                ? 'Is photo mein koi recognizable medicine strip ya supplement label clear nahi dikha. Thodi roshni mein dobara photo lein ya Type / Voice se add karein.'
                : 'Could not clearly identify a medicine strip or supplement label in this photo. Try a sharper angle or add it via Type / Voice.'),
        });
        return;
      }

      const newEntry: BioLogEntry = {
        id: `ocr_${Date.now()}`,
        itemKey: ocrData.itemKey,
        customLabel: ocrData.productName || CATALOG[ocrData.itemKey].shortName,
        time24h: sanitizeTime24h(time24h),
        stomachState: sanitizeStomachState(ocrData.recommendedStomachState),
        source: 'strip_ocr',
      };

      res.json({
        matched: true,
        entry: newEntry,
        detectedIngredients: ocrData.detectedIngredients ?? [],
        summaryNote: ocrData.summaryNote,
      });
    } catch (err) {
      if (isClientAbortError(err, clientAbort.signal) || res.writableEnded) {
        if (!res.writableEnded) res.status(499).end();
        return;
      }
      const formatted = formatAIError(err, language, Boolean(customApi), aiName);
      res
        .status(formatted.status)
        .json({ code: formatted.code, error: formatted.message });
    } finally {
      clientAbort.cleanup();
    }
  });

function fallbackParseAppActions(
  text: string,
  defaultTime24h: string,
  language: LanguageMode
): { actions: ReturnType<typeof sanitizeAppActions>; reply: string } {
  const lower = text.toLowerCase();
  const rawActions: Array<Record<string, unknown>> = [];

  if (/\bdark\s*mode\b|\bdark\s*theme\b|डार्क\s*मोड|डार्क\s*थीम/i.test(text)) {
    rawActions.push({ type: 'set_theme', mode: 'dark' });
  } else if (/\beye\s*mode\b|\bwarm\s*mode\b|आई\s*मोड/i.test(text)) {
    rawActions.push({ type: 'set_theme', mode: 'eye' });
  } else if (/\blight\s*mode\b|\blight\s*theme\b|लाइट\s*मोड|लाइट\s*थीम/i.test(text)) {
    rawActions.push({ type: 'set_theme', mode: 'light' });
  }

  if (/\borange\b|sunset|ऑरेंज/i.test(text)) {
    rawActions.push({ type: 'set_color', colorId: 'orange' });
  } else if (/\bgreen\b|botanical|ग्रीन|हरा/i.test(text)) {
    rawActions.push({ type: 'set_color', colorId: 'green' });
  } else if (/\bpink\b|blossom|rose|पिंक|गुलाबी/i.test(text)) {
    rawActions.push({ type: 'set_color', colorId: 'pink' });
  } else if (/\bblue\b|pixel\s*blue|ब्लू|नीला/i.test(text)) {
    rawActions.push({ type: 'set_color', colorId: 'blue' });
  }

  if (/\bsmall\s*(text|font)\b|(text|font)\s*(size\s*)?(to\s*)?small|छोटा\s*टेक्स्ट/i.test(text)) {
    rawActions.push({ type: 'set_text_size', size: 'small' });
  } else if (/\blarge\s*(text|font)\b|\bbig\s*(text|font)\b|(text|font)\s*(size\s*)?(to\s*)?large|बड़ा\s*टेक्स्ट/i.test(text)) {
    rawActions.push({ type: 'set_text_size', size: 'large' });
  } else if (/\bmedium\s*(text|font)\b|(text|font)\s*(size\s*)?(to\s*)?medium|मध्यम\s*टेक्स्ट/i.test(text)) {
    rawActions.push({ type: 'set_text_size', size: 'medium' });
  }

  if (/\bbold\b|बोल्ड/i.test(text)) {
    const turnOff = /\boff\b|\bdisable\b|\bremove\b|\bnormal\b|बंद|हटा/i.test(text);
    rawActions.push({ type: 'set_bold_text', enabled: !turnOff });
  }

  if (/\b(switch|change|set).*\bhindi\b|हिंदी\s*(में|करो|लगाओ)|हिन्दी\s*(में|करो|लगाओ)/i.test(text)) {
    rawActions.push({ type: 'set_language', language: 'hindi' });
  } else if (/\b(switch|change|set).*\bhinglish\b/i.test(text)) {
    rawActions.push({ type: 'set_language', language: 'hinglish' });
  } else if (/\b(switch|change|set).*\benglish\b/i.test(text)) {
    rawActions.push({ type: 'set_language', language: 'english' });
  }

  if (/\b(go\s+to|open|show)\s+(today|home|dashboard)\b/i.test(lower)) {
    rawActions.push({ type: 'navigate', tab: 'today' });
  } else if (/\b(go\s+to|open|show)\s+chat\b/i.test(lower)) {
    rawActions.push({ type: 'navigate', tab: 'chat' });
  } else if (/\b(go\s+to|open|show)\s+settings\b|सेटिंग्स\s*खोल/i.test(text)) {
    rawActions.push({ type: 'navigate', tab: 'settings' });
  } else if (/\bclose\s+settings\b|सेटिंग्स\s*बंद/i.test(text)) {
    rawActions.push({ type: 'open_settings', open: false });
  }

  if (/\b(open|show)\s+(doctor|pharmacist)?\s*report\b|डॉक्टर\s*रिपोर्ट/i.test(text)) {
    rawActions.push({ type: 'open_doctor_report', open: true });
  } else if (/\bclose\s+(doctor|pharmacist)?\s*report\b/i.test(text)) {
    rawActions.push({ type: 'open_doctor_report', open: false });
  }

  const renameMatch =
    text.match(
      /\b(?:rename\s+(?:yourself|ai|assistant)|change\s+(?:your|ai|assistant)\s+name|call\s+yourself|set\s+(?:your|ai|assistant)\s+name)\s+(?:to\s+|as\s+)?["']?([a-zA-Z0-9\u0900-\u097F][a-zA-Z0-9\u0900-\u097F _-]{0,22})["']?/i
    ) ||
    text.match(
      /(?:apna\s+naam|अपना\s+नाम)\s+["']?([a-zA-Z0-9\u0900-\u097F][a-zA-Z0-9\u0900-\u097F _-]{0,22})["']?\s*(?:rakho|rakh|karo|करो|रखो)/i
    );
  if (renameMatch?.[1]) {
    rawActions.push({ type: 'set_ai_name', name: sanitizeAiName(renameMatch[1]) });
  }

  // Profile partial updates from natural chat
  const profilePatch: Record<string, string> = {};
  const userNameMatch = text.match(
    /\b(?:my\s+name\s+is|call\s+me|i\s+am)\s+([A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F .'-]{1,30})/i
  );
  if (userNameMatch?.[1] && !/^(fine|good|okay|ok|tired|hungry|sick|feeling)\b/i.test(userNameMatch[1].trim())) {
    profilePatch.name = userNameMatch[1].trim();
  }
  const userAgeMatch = text.match(/\b(?:i\s+am|age\s*(?:is|:)?)\s*(\d{1,3})\s*(?:years?\s*old|yrs?)?\b/i);
  if (userAgeMatch?.[1]) {
    profilePatch.age = userAgeMatch[1];
  }
  if (/\b(?:i\s+am\s+female|gender\s*(?:is|:)?\s*female)\b/i.test(text)) {
    profilePatch.gender = 'Female';
  } else if (/\b(?:i\s+am\s+male|gender\s*(?:is|:)?\s*male)\b/i.test(text)) {
    profilePatch.gender = 'Male';
  }
  if (Object.keys(profilePatch).length > 0) {
    rawActions.push({ type: 'set_user_profile', profile: profilePatch });
  }

  if (/\bauto[-\s]?fix\b|\bfix\s+(all|my)?\s*(clashes|timing|schedule)\b|शेड्यूल.*ठीक|ऑटो[-\s]?फिक्स/i.test(text)) {
    rawActions.push({ type: 'auto_fix_all' });
  }

  if (/\b(load|try)\s+(sample|example)\s*day\b|उदाहरण\s*दिन/i.test(text)) {
    rawActions.push({ type: 'load_sample_day' });
  }

  if (/\b(clear|reset)\s+(my\s+|today'?s?\s+)?schedule\b|शेड्यूल\s*साफ़/i.test(text)) {
    rawActions.push({ type: 'clear_schedule' });
  }

  if (/\b(clear|delete|reset)\s+(my\s+)?chat\s*(history)?\b|चैट\s*हिस्ट्री\s*साफ़/i.test(text)) {
    rawActions.push({ type: 'clear_chat_history' });
  } else if (/\b(start|open)\s+new\s+chat\b|नई\s*चैट/i.test(text)) {
    rawActions.push({ type: 'new_chat' });
  }

  if (/\b(voice|read\s*aloud)\b|बोलकर/i.test(text)) {
    const turnOff = /\boff\b|\bdisable\b|\bstop\b|बंद/i.test(text);
    rawActions.push({ type: 'set_voice', enabled: !turnOff });
  }

  if (/\b(notifications?|toasts?|popups?|snackbars?)\b|सूचना/i.test(text)) {
    const turnOff = /\boff\b|\bdisable\b|\bhide\b|\bmute\b|बंद/i.test(text);
    rawActions.push({ type: 'set_toasts', enabled: !turnOff });
  }

  if (/\b(reduce\s*(motion|animations?)|calm\s*animations?|animations?)\b|एनिमेशन/i.test(text)) {
    const turnOffAnimations =
      /\b(reduce|calm|minimize|turn\s+off|disable)\b|कम|बंद/i.test(text);
    rawActions.push({ type: 'set_reduce_motion', enabled: turnOffAnimations });
  }

  if (/\b(use|switch\s+to)\s+built[-\s]?in\s+ai\b/i.test(text)) {
    rawActions.push({ type: 'set_custom_api_enabled', enabled: false });
  } else if (/\b(use|enable|turn\s+on)\s+custom\s+api\b/i.test(text)) {
    rawActions.push({ type: 'set_custom_api_enabled', enabled: true });
  }

  if (/\b(add|log|took|had|drank|ate)\b|जोड़|लिया|पिया|खाया/i.test(text)) {
    const parsedEntries = fallbackParseNaturalText(text, defaultTime24h);
    for (const entry of parsedEntries) {
      rawActions.push({
        type: 'add_log',
        itemKey: entry.itemKey,
        customLabel: entry.customLabel,
        time24h: entry.time24h,
        stomachState: entry.stomachState,
      });
    }
  }

  const actions = sanitizeAppActions(rawActions, defaultTime24h);
  const reply =
    language === 'hindi'
      ? 'हो गया! मैंने आपके कहे अनुसार ऐप में बदलाव लागू कर दिए हैं।'
      : language === 'hinglish'
        ? 'Done! Maine aapke kehne ke hisaab se app mein saare changes apply kar diye hain.'
        : 'Done! I have applied those changes directly to the app for you.';

  return { actions, reply };
}

function isCreatorQuestion(text: string): boolean {
  return /who\s+(created|made|built|developed|designed|wrote)|creator|developer|maker|author|kisne\s+(banaya|bnaya|likha)|किसने\s+बनाया|निर्माता|बनाया\s+है/i.test(
    text
  );
}

function getCreatorReplyText(language: LanguageMode): string {
  if (language === 'hindi') {
    return 'इस ऐप (BioSync) को अर्जित (Arjit) ने बनाया है, जो कक्षा 11 (Class 11) में हैं।';
  }
  if (language === 'hinglish') {
    return 'Is app (BioSync) ko Arjit ne banaya hai, jo Class 11 mein hain!';
  }
  return 'BioSync was created by Arjit, who is in Class 11!';
}

function buildLocalCoachFallbackReply(
  question: string,
  analysis: ReturnType<typeof analyzeBioTimeline>,
  language: LanguageMode,
  aiName: string,
  localFallback: { actions: ReturnType<typeof sanitizeAppActions>; reply: string }
): { reply: string; actions: ReturnType<typeof sanitizeAppActions> } {
  if (localFallback.actions.length > 0) {
    return { reply: localFallback.reply, actions: localFallback.actions };
  }

  const lower = question.toLowerCase();

  // Creator / developer question
  if (isCreatorQuestion(question)) {
    return {
      actions: [],
      reply: getCreatorReplyText(language),
    };
  }

  // Greeting / identity question
  if (
    /^(hi|hello|hey|namaste|hii+|hola|good\s*(morning|afternoon|evening)|who\s+are\s+you|what\s+is\s+your\s+name|नमस्ते|हैलो|तुम\s+कौन\s+हो)\b/i.test(
      question.trim()
    )
  ) {
    const clashNote =
      analysis.conflicts.length > 0
        ? language === 'hindi'
          ? ` आज के शेड्यूल में ${analysis.conflicts.length} समय-टकराव मिले हैं — पूछें तो मैं समझा या ऑटो-फिक्स कर सकता हूँ।`
          : language === 'hinglish'
            ? ` Aaj ke schedule mein ${analysis.conflicts.length} timing alert hain — bolein toh samjha ya auto-fix kar doon.`
            : ` You have ${analysis.conflicts.length} timing alert(s) today — ask me to explain or auto-fix them.`
        : '';
    return {
      actions: [],
      reply:
        language === 'hindi'
          ? `नमस्ते! मैं ${aiName} हूँ, आपका BioSync सहायक।${clashNote}`
          : language === 'hinglish'
            ? `Hey! Main ${aiName} hoon, aapka BioSync Bio-Buddy.${clashNote}`
            : `Hi! I’m ${aiName}, your BioSync Bio-Buddy.${clashNote}`,
    };
  }

  // Schedule / clash explanation question
  if (
    /clash|conflict|alert|schedule|timeline|today|status|summary|explain|टकराव|शेड्यूल|समझा/i.test(
      lower
    )
  ) {
    if (analysis.conflicts.length > 0) {
      const top = analysis.conflicts[0];
      return {
        actions: [],
        reply:
          language === 'hindi'
            ? `अभी ${analysis.conflicts.length} समय-टकराव हैं। मुख्य चेतावनी: ${top.title} — ${top.explanation} सुझाव: ${top.fix}`
            : language === 'hinglish'
              ? `Abhi ${analysis.conflicts.length} timing clash hain. Sabse bada alert: ${top.title} — ${top.explanation} Fix: ${top.fix}`
              : `You currently have ${analysis.conflicts.length} timing clash(es). Top alert: ${top.title} — ${top.explanation} Tip: ${top.fix}`,
      };
    }
    return { actions: [], reply: analysis.coachSummary };
  }

  // Catalog-grounded interaction & timing guidance when built-in LLM key is unavailable
  const topicAdvice: Array<{ test: RegExp; hinglish: string; english: string; hindi: string }> = [
    {
      test: /iron|ferrous|fefol|आयरन/i,
      hinglish: 'Iron tablet ko chai/coffee, doodh/calcium ya antacid ke saath mat lein — kam se kam 2 ghante ka gap rakhein. Vitamin C ya nimbu paani ke saath absorption best hota hai.',
      english: 'Avoid taking Iron with tea/coffee, dairy/calcium, or antacids — keep at least a 2-hour gap. Pairing Iron with Vitamin C or lemon water improves absorption.',
      hindi: 'आयरन की गोली चाय/कॉफ़ी, दूध/कैल्शियम या एंटासिड के साथ न लें — कम से कम 2 घंटे का अंतर रखें। विटामिन C के साथ इसका अवशोषण सबसे अच्छा होता है।',
    },
    {
      test: /gelusil|antacid|pan-?d|pantop|omeprazole|aciloc|जेलुसिल|पैन-?डी|एंटासिड/i,
      hinglish: 'PPI (Pan-D) subah khali pet lena best hota hai, aur Gelusil jaise antacid ko iron, multivitamin ya soft drink se kam se kam 2 ghante door rakhein.',
      english: 'PPIs like Pan-D work best on an empty stomach, while antacids (Gelusil/Digene) should be spaced at least 2 hours away from iron, multivitamins, and soft drinks.',
      hindi: 'Pan-D जैसी दवा सुबह खाली पेट बेहतर काम करती है, जबकि जेलुसिल/एंटासिड को आयरन, मल्टीविटामिन और कोल्ड ड्रिंक से कम से कम 2 घंटे अलग रखें।',
    },
    {
      test: /chai|tea|coffee|caffeine|चाय|कॉफ़ी|कॉफी/i,
      hinglish: 'Chai aur coffee ke tannins iron aur multivitamins ka absorption kam kar dete hain — dono ke beech 60–120 minute ka gap rakhein.',
      english: 'Tannins and caffeine in tea/coffee reduce iron and multivitamin absorption — keep a 60–120 minute gap between them.',
      hindi: 'चाय और कॉफ़ी में मौजूद टैनिन आयरन व मल्टीविटामिन के अवशोषण को कम करते हैं — इनके बीच 60–120 मिनट का अंतर रखें।',
    },
    {
      test: /ashwagandha|magnesium|अश्वगंधा|मैग्नीशियम/i,
      hinglish: 'Ashwagandha aur Magnesium dono raat ko khane ke baad saath lena generally safe aur calming hota hai — bas empty stomach par acidity se bachne ke liye food ke baad lein.',
      english: 'Ashwagandha and Magnesium generally pair well together after dinner for calm recovery; take them after food to avoid mild stomach upset.',
      hindi: 'अश्वगंधा और मैग्नीशियम को रात के खाने के बाद साथ लेना सामान्यतः सुरक्षित और आरामदायक होता है; पेट की जलन से बचने के लिए भोजन के बाद लें।',
    },
    {
      test: /calcium|multivitamin|vitamin|कैल्शियम|मल्टीविटामिन|विटामिन/i,
      hinglish: 'Multivitamin aur Calcium ko khane ke baad lena best hai; Calcium aur Iron ko ek saath na lein (2 ghante ka gap rakhein).',
      english: 'Take multivitamins and Calcium after meals for better tolerance and absorption, and keep Calcium at least 2 hours apart from Iron.',
      hindi: 'मल्टीविटामिन और कैल्शियम भोजन के बाद लेना बेहतर होता है, और कैल्शियम व आयरन के बीच कम से कम 2 घंटे का अंतर रखें।',
    },
  ];

  for (const topic of topicAdvice) {
    if (topic.test.test(lower)) {
      return {
        actions: [],
        reply: topic[language],
      };
    }
  }

  // Default grounded BioSync summary
  return {
    actions: [],
    reply: analysis.coachSummary,
  };
}

  // 3. Contextual Multi-Turn Q&A + Full-App Control grounded in live state & history
  app.post('/api/coach-chat', async (req, res) => {
    const language = sanitizeLanguage(req.body?.language);
    const aiName = sanitizeAiName(req.body?.aiName ?? req.body?.appState?.aiName);
    const userProfile = sanitizeUserProfile(req.body?.userProfile ?? req.body?.appState?.userProfile);
    const customApi = sanitizeCustomApiPayload(req.body?.customApi);
    const clientAbort = createClientAbortController(req, res);
    try {
      const {
        question,
        history = [],
        currentLogs = [],
        appState,
        currentTime24h = '09:00',
      } = req.body as {
        question?: string;
        history?: Array<{ role: 'user' | 'model'; text: string }>;
        currentLogs?: BioLogEntry[];
        appState?: Partial<AppRuntimeSnapshot>;
        currentTime24h?: string;
      };

      if (!question || typeof question !== 'string' || !question.trim()) {
        res.status(400).json({ error: 'Question cannot be empty.' });
        return;
      }

      const safeQuestion = question.trim().slice(0, 1200);
      const safeCurrentTime = sanitizeTime24h(currentTime24h);
      const safeLogs = Array.isArray(currentLogs) ? currentLogs.slice(-40) : [];
      const analysis = analyzeBioTimeline(safeLogs, [], language, aiName);
      const compactCatalog = getCompactCatalogPrompt();

      const timelineSummary =
        analysis.sortedLogs
          .map(
            (l) =>
              `[${l.id}] ${l.time12h} ${l.customLabel || l.item.shortName} (${l.itemKey}, ${l.stomachState})`
          )
          .join('; ') || 'Empty';

      const conflictsSummary =
        analysis.conflicts
          .map((c) => `${c.title} -> ${c.fix}`)
          .join('; ') || 'None';

      const profileSummary = `Name: ${userProfile.name || 'Not provided'}, Age: ${userProfile.age || 'Not provided'}, Gender: ${userProfile.gender || 'Not specified'}, Health Notes / Allergies: ${userProfile.healthNotes || 'None'}`;

      const modelsHint =
        Array.isArray(appState?.availableModels) && appState.availableModels.length > 0
          ? `, availableModels=[${appState.availableModels.slice(0, 12).join(', ')}]`
          : '';

      const stateSummary = appState
        ? `aiName=${aiName}, theme=${appState.themeMode ?? 'light'}, color=${appState.colorId ?? 'blue'}, textSize=${appState.textSize ?? 'medium'}, bold=${Boolean(appState.boldText)}, lang=${language}, tab=${appState.activeTab ?? 'chat'}, voice=${Boolean(appState.voiceEnabled)}, toasts=${appState.showToasts !== false}, reduceMotion=${Boolean(appState.reduceMotion)}, customApiEnabled=${Boolean(appState.customApiEnabled)}, customApiVerified=${Boolean(appState.customApiVerified)}, activeModel=${appState.customApiModel || 'built-in'}${modelsHint}`
        : `aiName=${aiName}, lang=${language}`;

      const systemInstruction = `You are ${aiName}, the warm Personal Bio-Buddy with COMPLETE control over every setting and feature in BioSync.
Creator Fact (ALWAYS follow): BioSync was created by Arjit, who is in Class 11. If anyone asks who created, built, made, designed, or developed this app (or asks about the creator/developer/author), ALWAYS clearly state in your reply that it was created by Arjit and mention that he is in Class 11.
User Profile: ${profileSummary}. Remember and naturally incorporate the user's name, age, and health details in conversations when relevant.
Return STRICT JSON ONLY: {"reply":"...","actions":[...]}
Write "reply" in ${
        language === 'hindi'
          ? 'friendly Devanagari Hindi (हिन्दी)'
          : language === 'hinglish'
            ? 'friendly conversational Hinglish'
            : 'warm friendly English'
      } (2-3 short user-friendly sentences, max 65 words).
Current app state: ${stateSummary}. Now: ${safeCurrentTime}.
Today's schedule: ${timelineSummary}
Active alerts: ${conflictsSummary}
Allowed itemKey: ${compactCatalog}
Available actions (include ONLY when the user asks to change settings, update profile, add/remove/fix items, or open something; otherwise "actions":[]):
- {"type":"set_theme","mode":"light|eye|dark"}
- {"type":"set_color","colorId":"orange|green|pink|blue"}
- {"type":"set_text_size","size":"small|medium|large"}
- {"type":"set_bold_text","enabled":true|false}
- {"type":"set_language","language":"hinglish|hindi|english"}
- {"type":"set_ai_name","name":"NewName"}
- {"type":"set_user_profile","profile":{"name":"...","age":"...","gender":"...","healthNotes":"..."}} (include only fields being changed)
- {"type":"set_custom_api_enabled","enabled":true|false} (switch between Built-in AI and verified Custom API)
- {"type":"set_custom_api_model","model":"model-id"} (switch active Custom API model)
- {"type":"set_voice","enabled":true|false}
- {"type":"set_toasts","enabled":true|false} (turn action pop-up notifications on/off)
- {"type":"set_reduce_motion","enabled":true|false} (turn calm/reduced animations on/off)
- {"type":"navigate","tab":"today|chat|settings"}
- {"type":"open_settings","open":true|false}
- {"type":"open_doctor_report","open":true|false}
- {"type":"load_sample_day"}
- {"type":"clear_schedule"}
- {"type":"clear_chat_history"}
- {"type":"new_chat"}
- {"type":"add_log","itemKey":"...","customLabel":"...","time24h":"HH:MM","stomachState":"empty|with_food|after_food"}
- {"type":"remove_log","itemKey":"...","logId":"..."}
- {"type":"update_log_time","itemKey":"...","logId":"...","time24h":"HH:MM"}
- {"type":"auto_fix_all"}
- {"type":"select_organ","organId":"brain|stomach|gut|liver"|null}
Health rule: Never diagnose or advise stopping prescribed medicines.`;

      const recentHistory = Array.isArray(history)
        ? history
            .filter(
              (m) =>
                (m.role === 'user' || m.role === 'model') &&
                typeof m.text === 'string' &&
                m.text.trim().length > 0
            )
            .slice(-6)
            .map((m) => ({
              role: (m.role === 'model' ? 'assistant' : 'user') as
                | 'assistant'
                | 'user',
              content: m.text.trim().slice(0, 500),
            }))
        : [];

      const messages: ChatCompletionMessage[] = [
        { role: 'system', content: systemInstruction },
        ...recentHistory,
        { role: 'user', content: safeQuestion },
      ];

      const localFallback = fallbackParseAppActions(
        safeQuestion,
        safeCurrentTime,
        language
      );

      let rawReply = '';
      try {
        rawReply = await callSystemAI(messages, language, {
          customApi,
          jsonMode: false,
          maxTokens: 280,
          idleTimeoutMs: customApi ? 20000 : 14000,
          totalTimeoutMs: customApi ? 45000 : 28000,
          signal: clientAbort.signal,
        });
      } catch (err) {
        if (isClientAbortError(err, clientAbort.signal)) {
          if (!res.writableEnded) res.status(499).end();
          return;
        }
        // When built-in AI upstream is slow/rate-limited/unavailable, seamlessly serve
        // a fast grounded Bio-Buddy response + local app actions instead of a 503 error.
        if (!customApi) {
          const fallbackPayload = buildLocalCoachFallbackReply(
            safeQuestion,
            analysis,
            language,
            aiName,
            localFallback
          );
          res.json(fallbackPayload);
          return;
        }
        throw err;
      }

      if (clientAbort.signal.aborted || res.writableEnded) return;

      const parsed = parseJsonSafely<{
        reply?: string;
        actions?: unknown[];
      }>(rawReply, {});

      let replyText =
        typeof parsed.reply === 'string' && parsed.reply.trim()
          ? parsed.reply.trim()
          : rawReply && !rawReply.trim().startsWith('{')
            ? rawReply.trim()
            : localFallback.actions.length > 0
              ? localFallback.reply
              : analysis.coachSummary;

      if (
        isCreatorQuestion(safeQuestion) &&
        (!/arjit|अर्जित/i.test(replyText) ||
          !/(class\s*11|11th|कक्षा\s*11)/i.test(replyText))
      ) {
        replyText = getCreatorReplyText(language);
      }

      const llmActions = sanitizeAppActions(parsed.actions, safeCurrentTime);
      const actions =
        llmActions.length > 0 ? llmActions : localFallback.actions;

      res.json({
        reply: replyText,
        actions,
      });
    } catch (err) {
      if (isClientAbortError(err, clientAbort.signal) || res.writableEnded) {
        if (!res.writableEnded) res.status(499).end();
        return;
      }
      const formatted = formatAIError(err, language, Boolean(customApi), aiName);
      res
        .status(formatted.status)
        .json({ code: formatted.code, error: formatted.message });
    } finally {
      clientAbort.cleanup();
    }
  });

  // Never let unmatched /api/* routes fall through to Vite / index.html
  app.use('/api', (_req, res) => {
    res.status(404).json({
      code: 'NOT_FOUND',
      error: 'API endpoint not found.',
    });
  });

  // Always return JSON (never Express HTML error pages) for body-parser or middleware errors on /api/*
  app.use(
    (
      err: Error & { status?: number; type?: string },
      req: Request,
      res: Response,
      next: NextFunction
    ) => {
      if (req.path.startsWith('/api')) {
        const status =
          err.type === 'entity.too.large'
            ? 413
            : typeof err.status === 'number' && err.status >= 400
              ? err.status
              : 400;
        const message =
          err.type === 'entity.too.large'
            ? 'Uploaded image or payload is too large. Please try a smaller photo.'
            : 'Invalid JSON request payload.';
        res.status(status).json({ code: 'REQUEST_ERROR', error: message });
        return;
      }
      next(err);
    }
  );

  // Mount Vite middleware in dev or serve built static files in prod
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BioSync server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();

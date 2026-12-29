"use client";

import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import dynamic from "next/dynamic";
import {
  ask,
  resumeAsk,
  type AskResult,
  type ConfirmField,
  type HistoryMessage,
  type MissingField,
  type PriceDriver,
  type Source,
  type TownTrend,
  type TrendResult,
} from "@/lib/api";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

// Leaflet reads `window` at import time, so it can only run in the browser - ssr: false
// keeps its module out of the server render rather than crashing it.
const FlatMap = dynamic(() => import("./FlatMap"), { ssr: false });

const EXAMPLES = [
  "How much is my Sembawang flat worth?",
  "When do I need an HFE letter before buying a resale flat?",
  "What's a 4 room flat in Tampines worth, and what grants could I claim?",
  "Which area is trending the most in price right now?",
];

const DISCLAIMER = "Estimates only — not official HDB advice.";

const currency = new Intl.NumberFormat("en-SG", {
  style: "currency",
  currency: "SGD",
  maximumFractionDigits: 0,
});

// Web search titles are scraped, not an API field, and occasionally come
// back as several titles run together - cap the display length so one bad
// result can't blow out the layout.
function truncate(s: string, max = 50) {
  return s.length > max ? s.slice(0, max - 1).trimEnd() + "…" : s;
}

function summarize(res: AskResult): string {
  const parts: string[] = [];
  if (res.price) {
    parts.push(
      res.price.error
        ? `Price estimate failed: ${res.price.error}`
        : `Estimated price: ${currency.format(res.price.estimated_price ?? 0)}`
    );
  }
  if (res.policy) {
    parts.push(res.policy.error ? `Policy answer failed: ${res.policy.error}` : res.policy.answer ?? "");
  }
  if (res.trends) {
    parts.push(
      res.trends.error
        ? `Trend lookup failed: ${res.trends.error}`
        : `Rising: ${res.trends.rising.map((t) => t.town).join(", ")}`
    );
  }
  return parts.join("\n\n");
}

type DisplayMsg =
  | { id: string; role: "user"; text: string }
  | {
      id: string;
      role: "assistant";
      kind: "result";
      price?: AskResult["price"];
      policy?: AskResult["policy"];
      trends?: AskResult["trends"];
    }
  | {
      id: string;
      role: "assistant";
      kind: "needs_input";
      sessionId: string;
      fields: MissingField[];
      resolved?: Record<string, string | number>;
    }
  | {
      id: string;
      role: "assistant";
      kind: "needs_confirmation";
      sessionId: string;
      fields: ConfirmField[];
      address?: string | null;
      warnings?: string[];
      resolved?: Record<string, string | number>;
    }
  | { id: string; role: "assistant"; kind: "error"; text: string };

function newId() {
  return Math.random().toString(36).slice(2);
}

export function Chat() {
  const [messages, setMessages] = useState<DisplayMsg[]>([]);
  const [apiHistory, setApiHistory] = useState<HistoryMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  // Only auto-scroll when the user hasn't deliberately scrolled up to re-read something -
  // otherwise a new message or a busy-state change would yank them back down mid-read.
  const stickToBottom = useRef(true);

  function scrollToBottom(behavior: ScrollBehavior = "smooth") {
    bottomRef.current?.scrollIntoView({ behavior, block: "end" });
    setShowJumpToLatest(false);
  }

  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickToBottom.current = atBottom;
    setShowJumpToLatest(!atBottom);
  }

  useEffect(() => {
    if (stickToBottom.current) scrollToBottom();
  }, [messages, busy]);

  function applyResult(res: AskResult) {
    if (res.status === "needs_input") {
      setMessages((m) => [
        ...m,
        {
          id: newId(),
          role: "assistant",
          kind: "needs_input",
          sessionId: res.session_id,
          fields: res.missing_fields ?? [],
        },
      ]);
    } else if (res.status === "needs_confirmation") {
      // The policy answer can already be in here (it runs in parallel with price
      // confirmation), but it's deliberately not shown yet - the final "done" response
      // below carries the same policy_result again, so showing it there instead lets the
      // price display first, with the policy answer right after it, rather than the policy
      // answer appearing out of order before the user has even confirmed their flat's details.
      setMessages((m) => [
        ...m,
        {
          id: newId(),
          role: "assistant",
          kind: "needs_confirmation",
          sessionId: res.session_id,
          fields: res.confirm_fields?.fields ?? [],
          address: res.confirm_fields?.address,
          warnings: res.confirm_fields?.warnings,
        },
      ]);
    } else {
      setMessages((m) => [
        ...m,
        { id: newId(), role: "assistant", kind: "result", price: res.price, policy: res.policy, trends: res.trends },
      ]);
      setApiHistory((h) => [...h, { role: "assistant", content: summarize(res) }]);
    }
  }

  function applyError(err: unknown) {
    setMessages((m) => [
      ...m,
      {
        id: newId(),
        role: "assistant",
        kind: "error",
        text: err instanceof Error ? err.message : "Couldn't get an answer.",
      },
    ]);
  }

  async function send(text: string) {
    if (!text.trim() || busy) return;
    const historySnapshot = apiHistory;
    setMessages((m) => [...m, { id: newId(), role: "user", text }]);
    setApiHistory((h) => [...h, { role: "user", content: text }]);
    setInput("");
    setBusy(true);
    try {
      applyResult(await ask(text, historySnapshot));
    } catch (err) {
      applyError(err);
    } finally {
      setBusy(false);
    }
  }

  async function continueNeedsInput(
    msg: Extract<DisplayMsg, { kind: "needs_input" }>,
    answers: Record<string, string | number>
  ) {
    setBusy(true);
    try {
      const result = await resumeAsk(msg.sessionId, answers);
      // Only lock the form in once the backend actually accepted the answers - locking
      // it in before the request succeeds would leave the user stuck on a failed submit
      // with no way to see or fix what they entered.
      const answeredText = msg.fields.map((f) => `${f.label}: ${answers[f.field]}`).join(", ");
      setMessages((m) => m.map((x) => (x.id === msg.id ? { ...x, resolved: answers } : x)));
      setApiHistory((h) => [...h, { role: "user", content: answeredText }]);
      applyResult(result);
    } catch (err) {
      applyError(err);
    } finally {
      setBusy(false);
    }
  }

  async function continueNeedsConfirmation(
    msg: Extract<DisplayMsg, { kind: "needs_confirmation" }>,
    answers: Record<string, string | number>
  ) {
    setBusy(true);
    try {
      const result = await resumeAsk(msg.sessionId, answers);
      const confirmedText = msg.fields.map((f) => `${f.label}: ${answers[f.field] ?? f.value}`).join(", ");
      setMessages((m) => m.map((x) => (x.id === msg.id ? { ...x, resolved: answers } : x)));
      setApiHistory((h) => [...h, { role: "user", content: `Confirmed: ${confirmedText}` }]);
      applyResult(result);
    } catch (err) {
      applyError(err);
    } finally {
      setBusy(false);
    }
  }

  function startOver() {
    setMessages([]);
    setApiHistory([]);
    setInput("");
  }

  const isEmpty = messages.length === 0;

  return isEmpty ? (
    <div className="scroll-hidden flex min-h-0 flex-1 flex-col items-center justify-center gap-7 overflow-y-auto px-6 py-10">
      <div className="max-w-xl text-center">
        <h1 className="font-[family-name:var(--font-display)] text-3xl font-black leading-[1.1] tracking-tight text-ink sm:text-4xl">
          What&apos;s your flat worth, and what can you claim for it?
        </h1>
      </div>

      <Composer
        value={input}
        onChange={setInput}
        onSubmit={() => send(input)}
        busy={busy}
        autoFocus
        placeholder="e.g. How much is my 4-room flat in Yishun worth?"
      />

      <div className="flex w-full max-w-xl flex-col gap-2">
        {EXAMPLES.map((q) => (
          <button
            key={q}
            onClick={() => send(q)}
            className="rounded-xl border border-rule/70 bg-panel px-4 py-3 text-left text-sm text-ink transition-[color,background-color,border-color,transform] duration-150 hover:border-teal/50 hover:bg-teal/5 active:scale-[0.98] active:bg-teal/10"
          >
            {q}
          </button>
        ))}
      </div>
    </div>
  ) : (
    <div className="animate-rise-in flex min-h-0 flex-1 flex-col">
      <div ref={scrollRef} onScroll={handleScroll} className="scroll-hidden min-h-0 flex-1 overflow-y-auto">
        <div className="sticky top-0 z-10 flex justify-end bg-concrete/85 px-6 py-2 backdrop-blur-sm">
          <button
            onClick={startOver}
            className="-m-2 rounded-full px-2 py-2 text-sm text-ink-soft underline decoration-rule decoration-1 underline-offset-4 transition-[color,background-color] duration-150 hover:text-ink hover:decoration-ink-soft active:bg-ink/5"
          >
            New chat
          </button>
        </div>
        <div className="flex flex-col gap-6 px-6 pb-6">
          {messages.map((msg) => (
            <MessageBubble
              key={msg.id}
              msg={msg}
              busy={busy}
              onSubmitFields={(answers) =>
                msg.role === "assistant" && msg.kind === "needs_input" && continueNeedsInput(msg, answers)
              }
              onSubmitConfirmation={(answers) =>
                msg.role === "assistant" && msg.kind === "needs_confirmation" && continueNeedsConfirmation(msg, answers)
              }
            />
          ))}
          {busy && <TypingIndicator />}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="relative shrink-0">
        <div className="pointer-events-none absolute inset-x-0 -top-6 h-6 bg-gradient-to-t from-concrete to-transparent" />
        {showJumpToLatest && (
          <button
            onClick={() => scrollToBottom()}
            className="absolute -top-12 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-rule/70 bg-panel px-3.5 py-2 text-xs font-medium text-ink-soft shadow-sm transition-[background-color,color,transform] duration-150 hover:text-ink active:scale-95"
          >
            <ArrowUpIcon className="rotate-180" width={11} height={11} />
            New messages
          </button>
        )}
        <div className="px-6 pb-5 pt-2">
          <Composer
            value={input}
            onChange={setInput}
            onSubmit={() => send(input)}
            busy={busy}
            placeholder="Ask a follow-up…"
          />
        </div>
      </div>
    </div>
  );
}

function Composer({
  value,
  onChange,
  onSubmit,
  busy,
  autoFocus,
  placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  busy: boolean;
  autoFocus?: boolean;
  placeholder: string;
}) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      onSubmit();
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    onSubmit();
  }

  return (
    <div className="mx-auto w-full max-w-xl">
      <form
        onSubmit={handleSubmit}
        className="flex items-end gap-2 rounded-3xl border border-rule/70 bg-panel px-4 py-2 shadow-sm transition-shadow focus-within:border-teal/60 focus-within:shadow-md"
      >
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          autoFocus={autoFocus}
          className="max-h-[200px] flex-1 resize-none bg-transparent py-2 text-[0.9375rem] leading-relaxed text-ink placeholder:text-ink-soft/70 focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || !value.trim()}
          aria-label="Send"
          className="mb-0.5 flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-teal text-white transition-[background-color,transform] duration-150 hover:bg-teal-ink active:scale-[0.92] disabled:bg-rule disabled:text-ink-soft disabled:active:scale-100"
        >
          <ArrowUpIcon />
        </button>
      </form>
      <p className="mt-2.5 text-center text-xs text-ink-soft">{DISCLAIMER}</p>
    </div>
  );
}

function ArrowUpIcon({ width = 17, height = 17, className }: { width?: number; height?: number; className?: string }) {
  return (
    <svg width={width} height={height} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className={className}>
      <path d="M12 19V5M5 12l7-7 7 7" />
    </svg>
  );
}

function AssistantAvatar() {
  return (
    <div className="mt-0.5 flex h-7 w-7 shrink-0 select-none items-center justify-center rounded-full bg-teal text-xs font-bold text-white">
      F
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex gap-3">
      <AssistantAvatar />
      <div className="flex items-center gap-1 pt-3">
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-soft [animation-delay:-0.3s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-soft [animation-delay:-0.15s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-soft" />
      </div>
    </div>
  );
}

function MessageBubble({
  msg,
  busy,
  onSubmitFields,
  onSubmitConfirmation,
}: {
  msg: DisplayMsg;
  busy: boolean;
  onSubmitFields: (answers: Record<string, string | number>) => void;
  onSubmitConfirmation: (answers: Record<string, string | number>) => void;
}) {
  if (msg.role === "user") {
    return (
      <div className="animate-rise-in flex justify-end">
        <div className="max-w-[75%] whitespace-pre-wrap rounded-3xl bg-panel px-4 py-2.5 text-[0.9375rem] leading-relaxed text-ink shadow-sm">
          {msg.text}
        </div>
      </div>
    );
  }

  return (
    <div className="animate-rise-in flex gap-3">
      <AssistantAvatar />
      <div className="min-w-0 flex-1 pt-0.5 text-[0.9375rem] leading-relaxed text-ink">
        {msg.kind === "error" && <p className="text-error">{msg.text}</p>}

        {msg.kind === "needs_input" &&
          (msg.resolved ? (
            <div className="inline-block rounded-xl border border-rule/70 bg-panel px-4 py-3">
              <dl className="grid grid-cols-[auto_auto] gap-x-6 gap-y-1.5">
                {msg.fields.map((f) => (
                  <Fragment key={f.field}>
                    <dt className="text-sm text-ink-soft">{f.label}</dt>
                    <dd className="text-sm font-medium text-ink">{msg.resolved![f.field]}</dd>
                  </Fragment>
                ))}
              </dl>
            </div>
          ) : (
            <NeedsInputForm fields={msg.fields} disabled={busy} onSubmit={onSubmitFields} />
          ))}

        {msg.kind === "needs_confirmation" &&
          (msg.resolved ? (
            <div className="inline-block rounded-xl border border-rule/70 bg-panel px-4 py-3">
              <dl className="grid grid-cols-[auto_auto] gap-x-6 gap-y-1.5">
                {msg.fields.map((f) => (
                  <Fragment key={f.field}>
                    <dt className="text-sm text-ink-soft">{f.label}</dt>
                    <dd className="text-sm font-medium text-ink">{msg.resolved![f.field] ?? f.value}</dd>
                  </Fragment>
                ))}
              </dl>
            </div>
          ) : (
            <ConfirmFieldsForm
              fields={msg.fields}
              address={msg.address}
              warnings={msg.warnings}
              disabled={busy}
              onSubmit={onSubmitConfirmation}
            />
          ))}

        {msg.kind === "result" && <ResultView price={msg.price} policy={msg.policy} trends={msg.trends} />}
      </div>
    </div>
  );
}

function NeedsInputForm({
  fields,
  disabled,
  onSubmit,
}: {
  fields: MissingField[];
  disabled: boolean;
  onSubmit: (answers: Record<string, string | number>) => void;
}) {
  const [answers, setAnswers] = useState<Record<string, string | number>>({});
  const allAnswered = fields.every((f) => {
    const v = answers[f.field];
    return v !== undefined && v !== "";
  });

  return (
    <div>
      <p className="mb-3 text-ink-soft">A few more details, and I can work out a price:</p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {fields.map((f) => (
          <label key={f.field} className="flex flex-col gap-1.5">
            <span className="text-sm text-ink-soft">{f.label}</span>
            {f.type === "select" ? (
              <select
                className="field"
                value={(answers[f.field] as string) ?? ""}
                onChange={(e) => setAnswers((a) => ({ ...a, [f.field]: e.target.value }))}
              >
                <option value="" disabled>
                  Choose…
                </option>
                {f.options?.map((o) => (
                  <option key={o} value={o}>
                    {o}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type={f.type === "number" ? "number" : "text"}
                className="field"
                placeholder={f.field === "floor_area_sqm" ? "e.g. 90 (20-400 sqm)" : undefined}
                value={answers[f.field] ?? ""}
                onChange={(e) => setAnswers((a) => ({ ...a, [f.field]: e.target.value }))}
              />
            )}
          </label>
        ))}
      </div>
      <button
        onClick={() => onSubmit(answers)}
        disabled={!allAnswered || disabled}
        className="mt-4 h-11 rounded-full bg-teal px-5 text-sm font-medium text-white transition-[background-color,transform,opacity] duration-150 hover:bg-teal-ink active:scale-[0.97] disabled:opacity-40 disabled:active:scale-100"
      >
        Continue
      </button>
    </div>
  );
}

function ConfirmFieldsForm({
  fields,
  address,
  warnings,
  disabled,
  onSubmit,
}: {
  fields: ConfirmField[];
  address?: string | null;
  warnings?: string[];
  disabled: boolean;
  onSubmit: (answers: Record<string, string | number>) => void;
}) {
  const [answers, setAnswers] = useState<Record<string, string | number>>(() =>
    Object.fromEntries(fields.map((f) => [f.field, f.value]))
  );
  const allFilled = fields.every((f) => {
    const v = answers[f.field];
    return v !== undefined && v !== "";
  });

  return (
    <div>
      <p className="mb-3 text-ink-soft">
        Here&apos;s what I&apos;ve worked out{address ? ` for ${address}` : ""} - check it over, fix anything
        that&apos;s off, then confirm:
      </p>
      {warnings && warnings.length > 0 && (
        <div className="mb-3 flex flex-col gap-1">
          {warnings.map((w) => (
            <p key={w} className="text-sm text-ochre-ink">
              {w}
            </p>
          ))}
        </div>
      )}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {fields.map((f) => (
          <label key={f.field} className="flex flex-col gap-1.5">
            <span className="text-sm text-ink-soft">{f.label}</span>
            {f.type === "select" ? (
              <select
                className="field"
                value={(answers[f.field] as string) ?? ""}
                onChange={(e) => setAnswers((a) => ({ ...a, [f.field]: e.target.value }))}
              >
                {f.options?.map((o) => (
                  <option key={o} value={o}>
                    {o}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type={f.type === "number" ? "number" : "text"}
                className="field"
                placeholder={f.field === "floor_area_sqm" ? "e.g. 90 (20-400 sqm)" : undefined}
                value={answers[f.field] ?? ""}
                onChange={(e) => setAnswers((a) => ({ ...a, [f.field]: e.target.value }))}
              />
            )}
          </label>
        ))}
      </div>
      <button
        onClick={() => onSubmit(answers)}
        disabled={!allFilled || disabled}
        className="mt-4 h-11 rounded-full bg-teal px-5 text-sm font-medium text-white transition-[background-color,transform,opacity] duration-150 hover:bg-teal-ink active:scale-[0.97] disabled:opacity-40 disabled:active:scale-100"
      >
        Confirm & get price
      </button>
    </div>
  );
}

const MARKDOWN_COMPONENTS: Components = {
  p: ({ children }) => <p className="leading-relaxed text-ink">{children}</p>,
  ul: ({ children }) => <ul className="list-disc space-y-1.5 pl-5 leading-relaxed text-ink">{children}</ul>,
  ol: ({ children }) => <ol className="list-decimal space-y-1.5 pl-5 leading-relaxed text-ink">{children}</ol>,
  li: ({ children }) => <li>{children}</li>,
  strong: ({ children }) => <strong className="font-semibold text-ink">{children}</strong>,
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-teal-ink underline decoration-rule decoration-1 underline-offset-2 hover:decoration-teal"
    >
      {children}
    </a>
  ),
};

// The backend's prompt asks for plain-text bullets ("\u2022 " per line, no other markdown) and
// strips markdown artifacts server-side, but wording can still drift - a line that doesn't start
// with "\u2022 ", a mix of bullets and a trailing sentence, etc. Converting "\u2022 " to a real
// markdown bullet and rendering it properly handles all of that instead of an all-or-nothing
// sniff, and it's already correct if the backend ever starts sending real markdown.
function PolicyAnswer({ text }: { text: string }) {
  const asMarkdown = text.replace(/^([ \t]*)\u2022[ \t]+/gm, "$1- ");
  return (
    <div className="flex flex-col gap-3 [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
        {asMarkdown}
      </ReactMarkdown>
    </div>
  );
}

const VISIBLE_SOURCES = 4;

function SourcesList({ sources, label }: { sources: Source[]; label: string }) {
  const [expanded, setExpanded] = useState(false);
  const shown = expanded ? sources : sources.slice(0, VISIBLE_SOURCES);
  const hiddenCount = sources.length - shown.length;

  return (
    <div className="mt-3 flex flex-wrap items-center gap-2">
      <span className="text-xs text-ink-soft">{label}</span>
      {shown.map((s) =>
        s.url ? (
          <a
            key={s.title}
            href={s.url}
            target="_blank"
            rel="noopener noreferrer"
            title={s.title}
            className="inline-flex max-w-[22ch] items-center gap-1 truncate rounded-full border border-rule px-2.5 py-0.5 text-xs text-teal-ink underline decoration-rule decoration-1 underline-offset-2 transition-colors duration-150 hover:border-teal/50 hover:decoration-teal"
          >
            <span className="truncate">{truncate(s.title)}</span>
            <ExternalLinkIcon />
          </a>
        ) : (
          <span
            key={s.title}
            title={s.title}
            className="max-w-[22ch] truncate rounded-full border border-rule px-2.5 py-0.5 text-xs text-ink-soft"
          >
            {truncate(s.title)}
          </span>
        )
      )}
      {hiddenCount > 0 && (
        <button
          onClick={() => setExpanded(true)}
          className="rounded-full border border-transparent px-2.5 py-0.5 text-xs text-ink-soft underline decoration-rule decoration-1 underline-offset-2 transition-colors duration-150 hover:text-ink hover:decoration-ink-soft"
        >
          +{hiddenCount} more
        </button>
      )}
    </div>
  );
}

function ExternalLinkIcon() {
  return (
    <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="shrink-0 opacity-70">
      <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
      <path d="M15 3h6v6M10 14 21 3" />
    </svg>
  );
}

// Plain string templating, not an LLM - the numbers are already final by the time this
// runs, so this only has to phrase them, never compute or guess one. "higher/lower than
// typical" (not "than average for the town") because the model's baseline isn't actually
// computed per-town - claiming that would be a more specific claim than the numbers support.
function joinWithAnd(parts: string[]): string {
  if (parts.length <= 1) return parts.join("");
  if (parts.length === 2) return `${parts[0]} and ${parts[1]}`;
  return `${parts.slice(0, -1).join(", ")}, and ${parts[parts.length - 1]}`;
}

function formatK(amount: number): string {
  return `$${Math.round(Math.abs(amount) / 1000)}k`;
}

function buildPriceExplanation(drivers: PriceDriver[], estimatedPrice: number): string {
  const positives = drivers.filter((d) => d.approx_impact > 0);
  const negatives = drivers.filter((d) => d.approx_impact < 0);
  if (positives.length === 0 && negatives.length === 0) return "";

  const sumOf = (ds: PriceDriver[]) => ds.reduce((s, d) => s + d.approx_impact, 0);
  const labelsOf = (ds: PriceDriver[]) => joinWithAnd(ds.map((d) => d.label));

  const clauses: string[] = [];
  if (positives.length > 0) {
    clauses.push(`+${formatK(sumOf(positives))} higher than typical due to ${labelsOf(positives)}`);
  }
  if (negatives.length > 0) {
    clauses.push(
      positives.length > 0
        ? `offset by -${formatK(sumOf(negatives))} for ${labelsOf(negatives)}`
        : `-${formatK(sumOf(negatives))} lower than typical due to ${labelsOf(negatives)}`
    );
  }

  return `Predicted at ${formatK(estimatedPrice)}. This is ${clauses.join(", ")} (approximate, not an exact breakdown).`;
}

function PriceDrivers({ drivers, estimatedPrice }: { drivers: PriceDriver[]; estimatedPrice: number }) {
  const explanation = buildPriceExplanation(drivers, estimatedPrice);
  if (!explanation) return null;
  return <p className="mt-1 text-sm text-ink-soft">{explanation}</p>;
}

function ResultView({
  price,
  policy,
  trends,
}: {
  price?: AskResult["price"];
  policy?: AskResult["policy"];
  trends?: AskResult["trends"];
}) {
  return (
    <div className="flex flex-col gap-5">
      {price &&
        (price.error ? (
          <p className="text-error">{price.error}</p>
        ) : (
          <div className="flex flex-col gap-1.5">
            <div className="flex items-baseline gap-3">
              <span className="font-[family-name:var(--font-display)] text-4xl font-black tracking-[-0.03em] text-ochre sm:text-5xl sm:tracking-[-0.035em]">
                {currency.format(price.estimated_price ?? 0)}
              </span>
              <span className="text-sm text-ink-soft">estimated resale price</span>
            </div>
            {price.price_low != null && price.price_high != null && (
              <p className="text-sm text-ink-soft">
                Likely range: {currency.format(price.price_low)} – {currency.format(price.price_high)}
              </p>
            )}
            {price.verdict && <p className="text-sm text-ink-soft">Verdict: {price.verdict}</p>}
            {price.warnings?.map((w) => (
              <p key={w} className="text-sm text-ochre-ink">
                {w}
              </p>
            ))}
            {price.price_drivers && price.price_drivers.length > 0 && (
              <PriceDrivers drivers={price.price_drivers} estimatedPrice={price.estimated_price ?? 0} />
            )}
            {price.latitude != null && price.longitude != null && (
              <div className="mt-2">
                <FlatMap
                  latitude={price.latitude}
                  longitude={price.longitude}
                  amenities={price.nearby_amenities ?? {}}
                />
              </div>
            )}
          </div>
        ))}

      {policy &&
        (policy.error ? (
          <p className="text-error">{policy.error}</p>
        ) : (
          <div>
            {policy.source === "web" && (
              <p className="mb-2 inline-block rounded-full border border-ochre/60 px-2.5 py-0.5 text-xs text-ochre-ink">
                Not from HDB directly — from a general web search
              </p>
            )}
            <PolicyAnswer text={policy.answer ?? ""} />
            {policy.sources && policy.sources.length > 0 && (
              <SourcesList sources={policy.sources} label={policy.source === "web" ? "Found on:" : "Source:"} />
            )}
          </div>
        ))}

      {trends && (trends.error ? <p className="text-error">{trends.error}</p> : <TrendsView trends={trends} />)}
    </div>
  );
}

function TrendsView({ trends }: { trends: TrendResult }) {
  return (
    <div className="flex flex-col gap-3">
      <p className="text-sm text-ink-soft">
        Price trend by town, last {trends.window_months} month{trends.window_months === 1 ? "" : "s"} vs. the{" "}
        {trends.window_months === 1 ? "month" : "same number of months"} before (as of {trends.latest_month})
      </p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <TrendList title="Rising" rows={trends.rising} />
        <TrendList title="Cooling" rows={trends.cooling} />
      </div>
    </div>
  );
}

function TrendList({ title, rows }: { title: string; rows: TownTrend[] }) {
  if (rows.length === 0) return null;
  return (
    <div className="flex flex-col gap-1.5">
      <p className="text-xs font-semibold uppercase tracking-wide text-ink-soft">{title}</p>
      {rows.map((row) => (
        <div key={row.town} className="flex items-baseline justify-between gap-2 text-sm">
          <span className="text-ink">{row.town}</span>
          <span className={row.pct_change >= 0 ? "font-semibold text-ochre-ink" : "text-ink-soft"}>
            {row.pct_change >= 0 ? "+" : ""}
            {row.pct_change.toFixed(1)}%
          </span>
        </div>
      ))}
    </div>
  );
}

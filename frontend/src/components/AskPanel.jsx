import { Fragment, useEffect, useState } from "react";
import { motion } from "framer-motion";
import { ChevronDown, History, Send } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorBanner } from "@/components/ErrorBanner";
import { MAX_QUESTION_LENGTH } from "@/hooks/useAsk";

const SUGGESTED = [
  { label: "Complaints", query: "What do customers complain about?" },
  { label: "Praise", query: "What do people like most?" },
  { label: "Shipping", query: "Any shipping or packaging problems?" },
  { label: "Fit & fabric", query: "How is the fit and fabric?" },
];

function sentimentVariant(sentiment) {
  const s = String(sentiment || "").toLowerCase();
  if (s === "positive") return "positive";
  if (s === "negative") return "negative";
  if (s === "neutral") return "neutral";
  return "secondary";
}

function SourceCard({ source, highlighted }) {
  const [expanded, setExpanded] = useState(false);
  const longText = (source.text || "").length > 150;

  return (
    <article
      id={`source-card-${source.number}`}
      className={`rounded-lg border p-3.5 text-sm transition-colors ${
        highlighted
          ? "border-[#C47B63] bg-[#C47B63]/8 ring-1 ring-[#C47B63]/40"
          : "border-border bg-[#FAF9F6]"
      }`}
    >
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        <span className="metric-num inline-flex h-5 min-w-5 items-center justify-center rounded-[5px] bg-[#647653] px-1.5 text-[11px] font-medium text-white">
          {source.number}
        </span>
        <Badge variant={sentimentVariant(source.meta?.sentiment)}>
          {source.meta?.sentiment || "unanalyzed"}
        </Badge>
        {source.meta?.product && (
          <Badge variant="outline">#{source.meta.product}</Badge>
        )}
        {source.meta?.year && <Badge variant="outline">{source.meta.year}</Badge>}
      </div>

      <p className={`text-[13px] leading-relaxed text-foreground ${expanded ? "" : "line-clamp-3"}`}>
        {source.text}
      </p>

      {longText && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="mt-1.5 text-xs font-medium text-[#647653] hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {expanded ? "Less" : "More"}
        </button>
      )}
    </article>
  );
}

function CitedAnswer({ text, sourceCount, onCiteClick }) {
  const parts = String(text || "").split(/(\[\d+\])/g);
  return (
    <p className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-foreground">
      {parts.map((part, idx) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (match) {
          const num = Number(match[1]);
          if (num >= 1 && num <= sourceCount) {
            return (
              <button
                key={idx}
                type="button"
                onClick={() => onCiteClick(num)}
                aria-label={`Source ${num}`}
                className="metric-num mx-0.5 inline-flex h-5 min-w-5 -translate-y-0.5 items-center justify-center rounded-[5px] border border-[#647653]/40 bg-[#647653]/12 px-1 text-[11px] font-semibold text-[#465339] transition-colors hover:bg-[#647653] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {num}
              </button>
            );
          }
        }
        return <Fragment key={idx}>{part}</Fragment>;
      })}
    </p>
  );
}

export function AskPanel({ askState, hasData, indexReady }) {
  const { result, loading, error, history, submit, selectHistoryItem, retry } = askState;
  const [question, setQuestion] = useState("");
  const [sourcesOpen, setSourcesOpen] = useState(true);
  const [highlightedNum, setHighlightedNum] = useState(null);
  const canAsk = hasData && indexReady;

  useEffect(() => {
    if (!hasData) setQuestion("");
  }, [hasData]);

  useEffect(() => {
    if (highlightedNum === null) return;
    const timer = window.setTimeout(() => setHighlightedNum(null), 1800);
    return () => window.clearTimeout(timer);
  }, [highlightedNum]);

  const handleSubmit = (raw = question) => {
    const trimmed = raw.trim();
    if (!trimmed || loading || !canAsk) return;
    setQuestion(trimmed);
    setSourcesOpen(true);
    void submit(trimmed);
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  const jumpToSource = (num) => {
    setSourcesOpen(true);
    setHighlightedNum(num);
    window.setTimeout(() => {
      document
        .getElementById(`source-card-${num}`)
        ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
  };

  return (
    <Card>
      <CardHeader className="border-b border-border pb-3">
        <CardTitle className="text-[16px]">Ask</CardTitle>
      </CardHeader>

      <CardContent className="space-y-4 p-5">
        <div className="flex flex-wrap gap-1.5" aria-label="Suggested questions">
          {SUGGESTED.map((chip) => (
            <button
              key={chip.label}
              type="button"
              disabled={loading || !canAsk}
              onClick={() => handleSubmit(chip.query)}
              className="rounded-lg border border-border bg-[#FAF9F6] px-2.5 py-1 text-xs text-foreground transition-colors hover:border-[#647653]/50 hover:bg-[#647653]/8 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
            >
              {chip.label}
            </button>
          ))}
        </div>

        <div className="rounded-lg border border-input bg-card p-3 focus-within:border-[#647653] focus-within:ring-2 focus-within:ring-[#647653]/15">
          <textarea
            rows={2}
            value={question}
            maxLength={MAX_QUESTION_LENGTH}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading || !canAsk}
            aria-label="Ask a question about the reviews"
            placeholder="Ask a question…"
            className="w-full resize-none bg-transparent text-[14.5px] text-foreground placeholder:text-muted-foreground focus:outline-none disabled:opacity-60"
          />
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="metric-num text-[11px] text-muted-foreground">
              {question.length}/{MAX_QUESTION_LENGTH}
            </span>
            <Button
              type="button"
              size="sm"
              disabled={loading || !canAsk || !question.trim()}
              onClick={() => handleSubmit()}
            >
              <Send className="h-3.5 w-3.5" />
              {loading ? "Thinking…" : "Ask"}
            </Button>
          </div>
        </div>

        {!hasData ? (
          <p className="text-xs text-muted-foreground">Import a CSV to enable questions.</p>
        ) : !indexReady ? (
          <p className="text-xs text-muted-foreground">Preparing search index…</p>
        ) : null}

        <ErrorBanner message={error} onRetry={retry} />

        {loading && (
          <div className="space-y-2.5 rounded-lg border border-border bg-[#FAF9F6] p-4" aria-live="polite">
            <Skeleton className="h-4 w-11/12" />
            <Skeleton className="h-4 w-3/4" />
          </div>
        )}

        {!loading && result && (
          <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-3 rounded-lg border border-border bg-card p-4"
          >
            {result.status !== "ok" && (
              <Badge
                variant={result.status === "generation_failed" ? "negative" : "neutral"}
              >
                {result.status}
              </Badge>
            )}

            {result.answer && (
              <CitedAnswer
                text={result.answer}
                sourceCount={result.sources?.length ?? 0}
                onCiteClick={jumpToSource}
              />
            )}

            {result.error && <p className="text-xs text-[#8E4731]">{result.error}</p>}
            {result.warnings?.map((warn, idx) => (
              <p key={idx} className="text-xs text-muted-foreground">
                {warn}
              </p>
            ))}

            {result.sources?.length > 0 && (
              <Collapsible open={sourcesOpen} onOpenChange={setSourcesOpen}>
                <CollapsibleTrigger className="flex w-full items-center justify-between rounded-lg border border-border bg-secondary/70 px-3 py-2 text-xs font-medium text-foreground transition-colors hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                  <span>Sources ({result.sources.length})</span>
                  <ChevronDown
                    className={`h-4 w-4 text-muted-foreground transition-transform ${
                      sourcesOpen ? "rotate-180" : ""
                    }`}
                  />
                </CollapsibleTrigger>
                <CollapsibleContent className="mt-2.5 grid grid-cols-1 gap-2.5 md:grid-cols-3">
                  {result.sources.map((src) => (
                    <SourceCard
                      key={src.id}
                      source={src}
                      highlighted={highlightedNum === src.number}
                    />
                  ))}
                </CollapsibleContent>
              </Collapsible>
            )}
          </motion.div>
        )}

        {history.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 border-t border-border pt-3">
            <History className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
            {history.map((item) => (
              <button
                key={item.timestamp}
                type="button"
                onClick={() => selectHistoryItem(item)}
                className="max-w-full truncate rounded-lg border border-border bg-[#FAF9F6] px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-[#647653]/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {item.question}
              </button>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

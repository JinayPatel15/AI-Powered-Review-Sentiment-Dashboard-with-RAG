import { useRef, useState } from "react";
import { Download, Loader2, Play, RotateCcw, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { importReviewsCsv } from "@/lib/api";

const SAMPLE_CSV = [
  "review_id,product_id,review_text,rating,review_date",
  'rev_sample_1,1077,"Great fit and very soft fabric. Held up well after washing.",5,2026-01-10',
  'rev_sample_2,1077,"True to size and comfortable for everyday wear.",4,2026-01-14',
  'rev_sample_3,1080,"Nice color, though the material feels slightly thin.",3,2026-01-18',
  'rev_sample_4,1095,"Stitching started coming loose after one wash and shipping was slow.",2,2026-01-22',
  'rev_sample_5,1095,"Runs much smaller than expected and arrived with a torn seam.",1,2026-01-25',
].join("\n");

function downloadSampleCsv() {
  const blob = new Blob([SAMPLE_CSV], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sample_reviews.csv";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function DataActionsBar({
  job,
  indexStatus,
  hasUploadedData,
  onStartAnalysis,
  buildingIndex,
  onImported,
  onReset,
}) {
  const fileRef = useRef(null);
  const [replace, setReplace] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const isRunning = job?.status === "running";
  const progressPct =
    job && job.total > 0 ? Math.min(100, Math.round((job.processed / job.total) * 100)) : 0;

  const handleFileChange = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError("");
    setMessage("");
    try {
      const report = await importReviewsCsv(file, replace);
      setMessage(
        report.accepted > 0
          ? `Uploaded successfully (${report.accepted} accepted, ${report.rejected} rejected)`
          : "No valid rows imported.",
      );
      onImported?.(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "CSV import failed.");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  };

  const handleReset = () => {
    setMessage("");
    setError("");
    setReplace(true);
    onReset?.();
  };

  return (
    <section
      aria-label="Data controls"
      className="surface-card flex flex-col gap-2.5 px-4 py-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={handleFileChange}
            aria-label="Import CSV file"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={uploading || isRunning || buildingIndex}
            onClick={() => fileRef.current?.click()}
          >
            {uploading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Upload className="h-3.5 w-3.5" />
            )}
            {uploading ? "Uploading…" : "Import CSV"}
          </Button>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={downloadSampleCsv}
            aria-label="Download Sample CSV"
          >
            <Download className="h-3.5 w-3.5" />
            Sample CSV
          </Button>

          <label className="flex cursor-pointer select-none items-center gap-1.5 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={replace}
              onChange={(e) => setReplace(e.target.checked)}
              className="h-3.5 w-3.5 rounded-[4px] border-input accent-[#647653]"
            />
            Replace
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant="default"
            size="sm"
            disabled={!hasUploadedData || isRunning || buildingIndex}
            onClick={onStartAnalysis}
          >
            {isRunning ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {isRunning
              ? `${job.processed}/${job.total}${
                  job.reviews_per_second > 0 ? ` · ${job.reviews_per_second.toFixed(1)}/s` : ""
                }`
              : "Analyze"}
          </Button>

          {buildingIndex ? (
            <Badge variant="neutral">
              <Loader2 className="h-3 w-3 animate-spin" />
              Indexing…
            </Badge>
          ) : indexStatus?.exists && !indexStatus?.is_stale ? (
            <Badge variant="positive">Ready</Badge>
          ) : null}

          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={uploading || isRunning || buildingIndex}
            onClick={handleReset}
            aria-label="Reset Dataset"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Dataset
          </Button>
        </div>
      </div>

      {isRunning && (
        <div className="h-1.5 w-full overflow-hidden rounded-[4px] bg-secondary">
          <div
            className="h-full bg-[#647653] transition-all duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      )}

      {message && <p className="text-xs text-[#465339]">{message}</p>}
      {error && <p className="text-xs text-[#8E4731]">{error}</p>}
      {job?.status === "failed" && job.error && (
        <p className="text-xs text-[#8E4731]">Analysis failed: {job.error}</p>
      )}
    </section>
  );
}

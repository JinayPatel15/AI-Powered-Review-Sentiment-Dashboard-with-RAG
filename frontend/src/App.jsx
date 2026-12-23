import { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import { TopBar } from "@/components/TopBar";
import { HeroStrip } from "@/components/HeroStrip";
import { DataActionsBar } from "@/components/DataActionsBar";
import { StatCards } from "@/components/StatCards";
import { TrendCard } from "@/components/TrendCard";
import { ProductsCard } from "@/components/ProductsCard";
import { SentimentSplitCard } from "@/components/SentimentSplitCard";
import { AskPanel } from "@/components/AskPanel";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Footer } from "@/components/Footer";
import { useTheme } from "@/hooks/useTheme";
import { useStats } from "@/hooks/useStats";
import { useTrends } from "@/hooks/useTrends";
import { useProducts } from "@/hooks/useProducts";
import { useAsk } from "@/hooks/useAsk";
import {
  buildSearchIndex,
  getAnalysisStatus,
  getIndexStatus,
  resetDatasetSession,
  startAnalysis,
} from "@/lib/api";

export default function App() {
  useTheme();
  const [selectedProduct, setSelectedProduct] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  // Track upload vs. completed analysis so metrics/charts appear together only after Analyze.
  const [hasUploadedData, setHasUploadedData] = useState(false);
  const [analysisReady, setAnalysisReady] = useState(false);

  const [job, setJob] = useState(null);
  const [indexStatus, setIndexStatus] = useState(null);
  const [buildingIndex, setBuildingIndex] = useState(false);
  const [actionError, setActionError] = useState("");

  const stats = useStats(selectedProduct, refreshKey);
  const trends = useTrends(selectedProduct, refreshKey);
  const products = useProducts(refreshKey);
  const askState = useAsk(selectedProduct);

  const refreshPipeline = useCallback(async () => {
    try {
      const [jobRes, idxRes] = await Promise.all([getAnalysisStatus(), getIndexStatus()]);
      setJob(jobRes);
      setIndexStatus(idxRes);
    } catch {
      // Primary cards display actionable errors.
    }
  }, []);

  useEffect(() => {
    void refreshPipeline();
  }, [refreshPipeline, refreshKey]);

  // Poll the background sentiment job; reveal all metrics/charts once completed.
  useEffect(() => {
    if (job?.status !== "running") return;
    const timer = window.setInterval(() => {
      void getAnalysisStatus()
        .then((next) => {
          setJob(next);
          if (next.status !== "running") {
            if (next.status === "completed") {
              setAnalysisReady(true);
            }
            setRefreshKey((k) => k + 1);
          }
        })
        .catch(() => {});
    }, 1000);
    return () => window.clearInterval(timer);
  }, [job?.status]);

  const handleImported = async (report) => {
    setSelectedProduct("");
    setActionError("");
    setJob(null);
    setAnalysisReady(false);
    setIndexStatus(null);
    askState.reset();

    const importedTotal = report?.total_in_db ?? 0;
    const validUpload = importedTotal > 0;
    setHasUploadedData(validUpload);

    if (!validUpload) {
      setRefreshKey((k) => k + 1);
      return;
    }

    // Automatically rebuild RAG index for the newly uploaded CSV.
    setBuildingIndex(true);
    try {
      const status = await buildSearchIndex();
      setIndexStatus(status);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to build search index.");
    } finally {
      setBuildingIndex(false);
    }
  };

  const handleStartAnalysis = async () => {
    setActionError("");
    try {
      const started = await startAnalysis();
      setJob(started);
      if (started.status === "completed") {
        setAnalysisReady(true);
        setRefreshKey((k) => k + 1);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to start analysis.");
    }
  };

  const handleResetDataset = () => {
    resetDatasetSession();
    setSelectedProduct("");
    setHasUploadedData(false);
    setAnalysisReady(false);
    setJob(null);
    setIndexStatus(null);
    setBuildingIndex(false);
    setActionError("");
    askState.reset();
    setRefreshKey((k) => k + 1);
  };

  const combinedError = stats.error || trends.error || products.error || actionError;
  const retryAll = () => {
    setActionError("");
    stats.retry();
    trends.retry();
    products.retry();
    void refreshPipeline();
  };

  const indexReady = Boolean(
    hasUploadedData && !buildingIndex && indexStatus?.exists && !indexStatus?.is_stale,
  );
  const productOptions = analysisReady
    ? stats.data?.productList?.length > 0
      ? stats.data.productList
      : products.data.map((p) => p.ProductId)
    : [];

  return (
    <div className="flex min-h-screen flex-col">
      <TopBar
        products={productOptions}
        selectedProduct={selectedProduct}
        onProductChange={setSelectedProduct}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <HeroStrip />

        <DataActionsBar
          job={job}
          indexStatus={indexStatus}
          hasUploadedData={hasUploadedData}
          onStartAnalysis={handleStartAnalysis}
          buildingIndex={buildingIndex}
          onImported={handleImported}
          onReset={handleResetDataset}
        />

        <ErrorBanner message={combinedError} onRetry={retryAll} />

        {/* Metrics and charts appear together only after clicking Analyze */}
        {analysisReady && (
          <>
            <StatCards stats={stats.data} loading={stats.loading} />

            <motion.section
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
              className="grid grid-cols-1 gap-4 lg:grid-cols-12"
            >
              <div className="lg:col-span-8">
                <TrendCard data={trends.data} loading={trends.loading} />
              </div>
              <div className="lg:col-span-4">
                <SentimentSplitCard stats={stats.data} loading={stats.loading} />
              </div>
            </motion.section>
          </>
        )}

        <motion.section
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25 }}
          className="grid grid-cols-1 gap-4 lg:grid-cols-12"
        >
          <div className={analysisReady ? "lg:col-span-8" : "lg:col-span-12"}>
            <AskPanel
              askState={askState}
              hasData={hasUploadedData}
              indexReady={indexReady}
            />
          </div>
          {analysisReady && (
            <div className="lg:col-span-4">
              <ProductsCard
                data={products.data}
                loading={products.loading}
                selectedProduct={selectedProduct}
                onSelectProduct={setSelectedProduct}
              />
            </div>
          )}
        </motion.section>
      </main>

      <Footer />
    </div>
  );
}

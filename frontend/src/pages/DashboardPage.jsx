import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, RefreshCw } from "lucide-react";
import { Link } from "react-router-dom";
import {
  getAnalyticsSummary,
  getLatestPredictions,
  getMachineAnalytics,
  getPredictionTrends,
} from "../api/dashboard";
import {
  KpiCards,
  LatestActivityCard,
  MachineAnalyticsTable,
  PredictionTrendsChart,
} from "../components/dashboard";
import {
  Button,
  ErrorState,
  LoadingState,
  PageContainer,
  PageHeader,
  StatusBadge,
} from "../components/ui";

export function DashboardPage() {
  const [days, setDays] = useState(14);
  const [summary, setSummary] = useState(null);
  const [trends, setTrends] = useState(null);
  const [machineAnalytics, setMachineAnalytics] = useState(null);
  const [latestPredictions, setLatestPredictions] = useState(null);

  const [initialLoading, setInitialLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);

  const [trendsLoading, setTrendsLoading] = useState(false);
  const [trendsError, setTrendsError] = useState(null);

  const mainAbortRef = useRef(null);
  const trendsAbortRef = useRef(null);

  const loadDashboard = useCallback(
    async (targetDays, { isManualRefresh = false } = {}) => {
      mainAbortRef.current?.abort();
      trendsAbortRef.current?.abort();

      const controller = new AbortController();
      mainAbortRef.current = controller;

      if (isManualRefresh) {
        setRefreshing(true);
      } else {
        setInitialLoading(true);
      }
      setError(null);
      setTrendsError(null);

      try {
        const [summaryData, trendsData, machinesData, latestData] = await Promise.all([
          getAnalyticsSummary({ signal: controller.signal }),
          getPredictionTrends(targetDays, { signal: controller.signal }),
          getMachineAnalytics({ signal: controller.signal }),
          getLatestPredictions(5, { signal: controller.signal }),
        ]);
        setSummary(summaryData);
        setTrends(trendsData);
        setMachineAnalytics(machinesData);
        setLatestPredictions(latestData);
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load dashboard analytics.");
      } finally {
        if (!controller.signal.aborted) {
          setInitialLoading(false);
          setRefreshing(false);
        }
      }
    },
    []
  );

  const loadTrendsOnly = useCallback(async (targetDays) => {
    trendsAbortRef.current?.abort();
    const controller = new AbortController();
    trendsAbortRef.current = controller;

    setTrendsLoading(true);
    setTrendsError(null);
    try {
      const trendsData = await getPredictionTrends(targetDays, { signal: controller.signal });
      setTrends(trendsData);
    } catch (err) {
      if (err.name === "AbortError") return;
      setTrendsError(err.message || "Failed to load prediction trends.");
    } finally {
      if (!controller.signal.aborted) {
        setTrendsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    loadDashboard(14);
    return () => {
      mainAbortRef.current?.abort();
      trendsAbortRef.current?.abort();
    };
  }, [loadDashboard]);

  const handleChangeDays = (nextDays) => {
    if (nextDays === days) return;
    setDays(nextDays);
    loadTrendsOnly(nextDays);
  };

  return (
    <PageContainer>
      <PageHeader
        title="Dashboard"
        description="Real-time predictive maintenance analytics derived from persisted machine and inference records."
        badge={
          error ? (
            <StatusBadge variant="failure">API Unavailable</StatusBadge>
          ) : initialLoading ? (
            <StatusBadge variant="neutral">Loading</StatusBadge>
          ) : (
            <StatusBadge variant="healthy">Live Analytics</StatusBadge>
          )
        }
        actions={
          <>
            <Button
              variant="outline"
              size="md"
              onClick={() => loadDashboard(days, { isManualRefresh: true })}
              disabled={initialLoading || refreshing}
            >
              <RefreshCw
                className={`w-4 h-4 ${refreshing ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              {refreshing ? "Refreshing..." : "Refresh"}
            </Button>
            <Link to="/predict">
              <Button variant="primary" size="md">
                <Activity className="w-4 h-4" aria-hidden="true" />
                New Prediction
              </Button>
            </Link>
          </>
        }
      />

      {initialLoading ? (
        <LoadingState message="Loading fleet analytics and prediction trends..." />
      ) : error ? (
        <ErrorState
          title="Could not load dashboard analytics"
          message={error}
          onRetry={() => loadDashboard(days)}
        />
      ) : (
        <>
          <KpiCards summary={summary} />

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-8 min-w-0">
              <PredictionTrendsChart
                trends={trends}
                days={days}
                onChangeDays={handleChangeDays}
                loading={trendsLoading}
                error={trendsError}
                onRetry={() => loadTrendsOnly(days)}
              />
            </div>
            <div className="lg:col-span-4 min-w-0">
              <LatestActivityCard
                latestPredictions={latestPredictions}
                latestTimestamp={summary?.latest_prediction_at}
              />
            </div>
          </div>

          <MachineAnalyticsTable machineAnalytics={machineAnalytics} />
        </>
      )}
    </PageContainer>
  );
}

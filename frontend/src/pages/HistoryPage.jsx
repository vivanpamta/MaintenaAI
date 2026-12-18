import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, AlertCircle, RefreshCw } from "lucide-react";
import { Link } from "react-router-dom";
import { getMachinesList } from "../api/machines";
import { getPredictionDetail, getPredictionsList } from "../api/predictions";
import { HistoryTableSection, PredictionDetailView } from "../components/history";
import {
  Button,
  PageContainer,
  PageHeader,
  StatusBadge,
} from "../components/ui";

export function HistoryPage() {
  const [machines, setMachines] = useState([]);
  const [machinesNotice, setMachinesNotice] = useState(null);

  const [machineFilter, setMachineFilter] = useState("");
  const [labelFilter, setLabelFilter] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const [historyData, setHistoryData] = useState(null);
  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState(null);

  const [selectedId, setSelectedId] = useState(null);
  const [detailRecord, setDetailRecord] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState(null);

  const [refreshing, setRefreshing] = useState(false);

  const listAbortRef = useRef(null);
  const detailAbortRef = useRef(null);

  const loadHistory = useCallback(
    async ({ machineId, predictedLabel, targetPage, targetPageSize }) => {
      listAbortRef.current?.abort();
      const controller = new AbortController();
      listAbortRef.current = controller;

      setListLoading(true);
      setListError(null);
      try {
        const data = await getPredictionsList({
          machineId,
          predictedLabel,
          page: targetPage,
          pageSize: targetPageSize,
          signal: controller.signal,
        });
        setHistoryData(data);
      } catch (err) {
        if (err.name === "AbortError") return;
        setListError(err.message || "Failed to load prediction history.");
      } finally {
        if (!controller.signal.aborted) {
          setListLoading(false);
        }
      }
    },
    []
  );

  const loadDetail = useCallback(async (predictionId) => {
    detailAbortRef.current?.abort();
    const controller = new AbortController();
    detailAbortRef.current = controller;

    setDetailLoading(true);
    setDetailError(null);
    try {
      const record = await getPredictionDetail(predictionId, { signal: controller.signal });
      setDetailRecord(record);
    } catch (err) {
      if (err.name === "AbortError") return;
      setDetailError(err.message || "Failed to load prediction record.");
    } finally {
      if (!controller.signal.aborted) {
        setDetailLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const machinesController = new AbortController();

    async function loadMachinesForFilter() {
      try {
        const data = await getMachinesList({ signal: machinesController.signal });
        setMachines(data?.items || []);
      } catch (err) {
        if (err.name === "AbortError") return;
        setMachinesNotice("Could not load registered machines for filtering.");
      }
    }

    loadMachinesForFilter();
    loadHistory({
      machineId: "",
      predictedLabel: "",
      targetPage: 1,
      targetPageSize: 20,
    });

    return () => {
      machinesController.abort();
      listAbortRef.current?.abort();
      detailAbortRef.current?.abort();
    };
  }, [loadHistory]);

  const handleMachineFilterChange = (nextMachine) => {
    if (nextMachine === machineFilter) return;
    setMachineFilter(nextMachine);
    setPage(1);
    loadHistory({
      machineId: nextMachine,
      predictedLabel: labelFilter,
      targetPage: 1,
      targetPageSize: pageSize,
    });
  };

  const handleLabelFilterChange = (nextLabel) => {
    if (nextLabel === labelFilter) return;
    setLabelFilter(nextLabel);
    setPage(1);
    loadHistory({
      machineId: machineFilter,
      predictedLabel: nextLabel,
      targetPage: 1,
      targetPageSize: pageSize,
    });
  };

  const handlePageSizeChange = (nextSize) => {
    if (nextSize === pageSize) return;
    setPageSize(nextSize);
    setPage(1);
    loadHistory({
      machineId: machineFilter,
      predictedLabel: labelFilter,
      targetPage: 1,
      targetPageSize: nextSize,
    });
  };

  const handleClearFilters = () => {
    if (machineFilter === "" && labelFilter === "") return;
    setMachineFilter("");
    setLabelFilter("");
    setPage(1);
    loadHistory({
      machineId: "",
      predictedLabel: "",
      targetPage: 1,
      targetPageSize: pageSize,
    });
  };

  const handlePageChange = (nextPage) => {
    if (nextPage === page || nextPage < 1) return;
    setPage(nextPage);
    loadHistory({
      machineId: machineFilter,
      predictedLabel: labelFilter,
      targetPage: nextPage,
      targetPageSize: pageSize,
    });
  };

  const handleSelectPrediction = (predictionId) => {
    setSelectedId(predictionId);
    setDetailRecord(null);
    loadDetail(predictionId);
  };

  const handleBackToList = () => {
    detailAbortRef.current?.abort();
    setSelectedId(null);
    setDetailRecord(null);
    setDetailError(null);
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      if (selectedId !== null) {
        await loadDetail(selectedId);
      } else {
        await loadHistory({
          machineId: machineFilter,
          predictedLabel: labelFilter,
          targetPage: page,
          targetPageSize: pageSize,
        });
      }
    } finally {
      setRefreshing(false);
    }
  };

  const isDetailView = selectedId !== null;
  const totalCount = historyData?.total ?? null;

  return (
    <PageContainer>
      <PageHeader
        title="Prediction History"
        description="Chronological audit log of persisted machine failure predictions."
        badge={
          isDetailView ? (
            <StatusBadge variant="info">Record Detail</StatusBadge>
          ) : totalCount !== null ? (
            <StatusBadge variant="healthy">{totalCount.toLocaleString()} Records</StatusBadge>
          ) : (
            <StatusBadge variant="neutral">Audit Log</StatusBadge>
          )
        }
        actions={
          <>
            <Button
              variant="outline"
              size="md"
              onClick={handleRefresh}
              disabled={refreshing || listLoading || detailLoading}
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

      {machinesNotice && !isDetailView && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs sm:text-sm text-amber-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-amber-600" aria-hidden="true" />
          <span>{machinesNotice}</span>
        </div>
      )}

      {isDetailView ? (
        <PredictionDetailView
          record={detailRecord}
          loading={detailLoading}
          error={detailError}
          onBack={handleBackToList}
          onRetry={() => loadDetail(selectedId)}
        />
      ) : (
        <HistoryTableSection
          historyData={historyData}
          machines={machines}
          machineFilter={machineFilter}
          labelFilter={labelFilter}
          pageSize={pageSize}
          loading={listLoading}
          error={listError}
          onMachineFilterChange={handleMachineFilterChange}
          onLabelFilterChange={handleLabelFilterChange}
          onPageSizeChange={handlePageSizeChange}
          onClearFilters={handleClearFilters}
          onPageChange={handlePageChange}
          onRetry={() =>
            loadHistory({
              machineId: machineFilter,
              predictedLabel: labelFilter,
              targetPage: page,
              targetPageSize: pageSize,
            })
          }
          onSelectPrediction={handleSelectPrediction}
        />
      )}
    </PageContainer>
  );
}

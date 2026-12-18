import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw } from "lucide-react";
import { getMachineAnalytics } from "../api/dashboard";
import { getMachineDetail, getMachinesList } from "../api/machines";
import {
  MachineAnalyticsSection,
  MachineDetailView,
  MachineOverviewSection,
} from "../components/machines";
import {
  Button,
  PageContainer,
  PageHeader,
  StatusBadge,
} from "../components/ui";

export function MachinesPage() {
  const [typeFilter, setTypeFilter] = useState("");
  const [machinesData, setMachinesData] = useState(null);
  const [machinesLoading, setMachinesLoading] = useState(true);
  const [machinesError, setMachinesError] = useState(null);

  const [analyticsData, setAnalyticsData] = useState(null);
  const [analyticsLoading, setAnalyticsLoading] = useState(true);
  const [analyticsError, setAnalyticsError] = useState(null);

  const [selectedMachineId, setSelectedMachineId] = useState(null);
  const [detailMachine, setDetailMachine] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState(null);

  const [refreshing, setRefreshing] = useState(false);

  const listAbortRef = useRef(null);
  const analyticsAbortRef = useRef(null);
  const detailAbortRef = useRef(null);

  const loadMachines = useCallback(async (machineType) => {
    listAbortRef.current?.abort();
    const controller = new AbortController();
    listAbortRef.current = controller;

    setMachinesLoading(true);
    setMachinesError(null);
    try {
      const data = await getMachinesList({
        machineType: machineType || null,
        signal: controller.signal,
      });
      setMachinesData(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      setMachinesError(err.message || "Failed to load machines.");
    } finally {
      if (!controller.signal.aborted) {
        setMachinesLoading(false);
      }
    }
  }, []);

  const loadAnalytics = useCallback(async () => {
    analyticsAbortRef.current?.abort();
    const controller = new AbortController();
    analyticsAbortRef.current = controller;

    setAnalyticsLoading(true);
    setAnalyticsError(null);
    try {
      const data = await getMachineAnalytics({ signal: controller.signal });
      setAnalyticsData(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      setAnalyticsError(err.message || "Failed to load machine analytics.");
    } finally {
      if (!controller.signal.aborted) {
        setAnalyticsLoading(false);
      }
    }
  }, []);

  const loadDetail = useCallback(async (machineId) => {
    detailAbortRef.current?.abort();
    const controller = new AbortController();
    detailAbortRef.current = controller;

    setDetailLoading(true);
    setDetailError(null);
    try {
      const data = await getMachineDetail(machineId, { signal: controller.signal });
      setDetailMachine(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      setDetailError(err.message || "Failed to load machine details.");
    } finally {
      if (!controller.signal.aborted) {
        setDetailLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    loadMachines("");
    loadAnalytics();
    return () => {
      listAbortRef.current?.abort();
      analyticsAbortRef.current?.abort();
      detailAbortRef.current?.abort();
    };
  }, [loadMachines, loadAnalytics]);

  const handleFilterChange = (nextType) => {
    if (nextType === typeFilter) return;
    setTypeFilter(nextType);
    loadMachines(nextType);
  };

  const handleSelectMachine = (machineId) => {
    setSelectedMachineId(machineId);
    setDetailMachine(null);
    loadDetail(machineId);
  };

  const handleBackToList = () => {
    detailAbortRef.current?.abort();
    setSelectedMachineId(null);
    setDetailMachine(null);
    setDetailError(null);
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      if (selectedMachineId !== null) {
        await loadDetail(selectedMachineId);
      } else {
        await Promise.all([loadMachines(typeFilter), loadAnalytics()]);
      }
    } finally {
      setRefreshing(false);
    }
  };

  const isDetailView = selectedMachineId !== null;
  const totalMachinesCount = machinesData?.total ?? analyticsData?.total_machines ?? null;

  return (
    <PageContainer>
      <PageHeader
        title="Machines"
        description="Registered industrial equipment inventory and per-machine predicted reliability."
        badge={
          isDetailView ? (
            <StatusBadge variant="info">Asset Detail</StatusBadge>
          ) : totalMachinesCount !== null ? (
            <StatusBadge variant="healthy">{totalMachinesCount} Registered</StatusBadge>
          ) : (
            <StatusBadge variant="neutral">Inventory</StatusBadge>
          )
        }
        actions={
          <Button
            variant="outline"
            size="md"
            onClick={handleRefresh}
            disabled={refreshing || machinesLoading || detailLoading}
          >
            <RefreshCw
              className={`w-4 h-4 ${refreshing ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            {refreshing ? "Refreshing..." : "Refresh"}
          </Button>
        }
      />

      {isDetailView ? (
        <MachineDetailView
          machine={detailMachine}
          loading={detailLoading}
          error={detailError}
          onBack={handleBackToList}
          onRetry={() => loadDetail(selectedMachineId)}
        />
      ) : (
        <div className="space-y-6">
          <MachineOverviewSection
            machinesData={machinesData}
            machineTypeFilter={typeFilter}
            onFilterChange={handleFilterChange}
            loading={machinesLoading}
            error={machinesError}
            onRetry={() => loadMachines(typeFilter)}
            onSelectMachine={handleSelectMachine}
          />

          <MachineAnalyticsSection
            analyticsData={analyticsData}
            machineTypeFilter={typeFilter}
            loading={analyticsLoading}
            error={analyticsError}
            onRetry={loadAnalytics}
            onSelectMachine={handleSelectMachine}
          />
        </div>
      )}
    </PageContainer>
  );
}
